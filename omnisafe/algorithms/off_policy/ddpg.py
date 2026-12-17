# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Implementation of the Deep Deterministic Policy Gradient algorithm."""

from __future__ import annotations

import time
from typing import Any

from tqdm import tqdm

import torch
from torch import nn
from torch.nn.utils.clip_grad import clip_grad_norm_

from omnisafe.adapter import OffPolicyAdapter
from omnisafe.algorithms import registry
from omnisafe.algorithms.base_algo import BaseAlgo
from omnisafe.common.buffer import VectorOffPolicyBuffer
from omnisafe.common.logger import Logger
from omnisafe.envs.core import env_kwargs
from omnisafe.envs.core import make as make_env
from omnisafe.envs.wrapper import ActionScale, AutoReset, ObsNormalize, TimeLimit, Unsqueeze
from omnisafe.utils.critic_ensemble import aggregate as aggregate_critic_ensemble
from omnisafe.utils.eval_data_dump import log_eval_data_to_wandb, save_eval_data
from omnisafe.utils.value_eval import (
    _find_obs_normalizer,
    estimate_true_q_value_same_state_mc,
    make_q_predict,
)
from omnisafe.models.actor_critic.constraint_actor_q_critic import ConstraintActorQCritic


@registry.register
# pylint: disable-next=too-many-instance-attributes,too-few-public-methods
class DDPG(BaseAlgo):
    """The Deep Deterministic Policy Gradient (DDPG) algorithm.

    References:
        - Title: Continuous control with deep reinforcement learning
        - Authors: Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel, Nicolas Heess,
            Tom Erez, Yuval Tassa, David Silver, Daan Wierstra.
        - URL: `DDPG <https://arxiv.org/abs/1509.02971>`_
    """

    _epoch: int

    def _init_env(self) -> None:
        """Initialize the environment.

        OmniSafe uses :class:`omnisafe.adapter.OffPolicyAdapter` to adapt the environment to this
        algorithm.

        User can customize the environment by inheriting this method.

        Examples:
            >>> def _init_env(self) -> None:
            ...     self._env = CustomAdapter()

        Raises:
            AssertionError: If the number of steps per epoch is not divisible by the number of
                environments.
            AssertionError: If the total number of steps is not divisible by the number of steps per
                epoch.
        """
        self._env: OffPolicyAdapter = OffPolicyAdapter(
            self._env_id,
            self._cfgs.train_cfgs.vector_env_nums,
            self._seed,
            self._cfgs,
        )
        assert (
            self._cfgs.algo_cfgs.steps_per_epoch % self._cfgs.train_cfgs.vector_env_nums == 0
        ), 'The number of steps per epoch is not divisible by the number of environments.'

        assert (
            int(self._cfgs.train_cfgs.total_steps) % self._cfgs.algo_cfgs.steps_per_epoch == 0
        ), 'The total number of steps is not divisible by the number of steps per epoch.'
        self._epochs: int = int(
            self._cfgs.train_cfgs.total_steps // self._cfgs.algo_cfgs.steps_per_epoch,
        )
        self._epoch: int = 0
        self._steps_per_epoch: int = (
            self._cfgs.algo_cfgs.steps_per_epoch // self._cfgs.train_cfgs.vector_env_nums
        )

        self._update_cycle: int = self._cfgs.algo_cfgs.update_cycle
        assert (
            self._steps_per_epoch % self._update_cycle == 0
        ), 'The number of steps per epoch is not divisible by the number of steps per sample.'
        self._samples_per_epoch: int = self._steps_per_epoch // self._update_cycle
        self._update_count: int = 0

        # On-policy (s, a) value study: a rolling window of pairs captured from the training
        # rollouts (see _run_onpolicy_value_study). Needs the GPU env -- only it can snapshot a
        # world mid-episode and restore it exactly. On by default in SACLag.yaml; on a CPU env it
        # is switched off with a warning instead of failing, so the default does not break CPU runs.
        self._onpolicy_study: bool = bool(getattr(self._cfgs.algo_cfgs, 'onpolicy_mc_study', False))
        if self._onpolicy_study:
            env_cfgs = getattr(self._cfgs, 'env_cfgs', None)
            cls = env_cfgs.get('class_name') if env_cfgs is not None and hasattr(env_cfgs, 'get') else None
            if cls != 'SafetyGymnasiumGPUEnv':
                import warnings  # noqa: PLC0415

                warnings.warn(
                    'algo_cfgs.onpolicy_mc_study is on but the env is not the batched GPU env '
                    '(--gpu-env true): its pairs are simulator snapshots of the training env, which '
                    'a CPU env cannot restore mid-episode. Skipping the on-policy study.',
                    stacklevel=2,
                )
                self._onpolicy_study = False
        if self._onpolicy_study:
            from collections import deque  # noqa: PLC0415

            window = int(getattr(self._cfgs.algo_cfgs, 'onpolicy_mc_window_epochs', 10))
            self._onpolicy_reservoir: deque = deque(maxlen=max(1, window))
            self._onpolicy_gen = torch.Generator().manual_seed(self._seed + 7919)

    def _init_model(self) -> None:
        """Initialize the model.

        OmniSafe uses :class:`omnisafe.models.actor_critic.constraint_actor_q_critic.ConstraintActorQCritic`
        as the default model.

        User can customize the model by inheriting this method.

        Examples:
            >>> def _init_model(self) -> None:
            ...     self._actor_critic = CustomActorQCritic()
        """
        self._cfgs.model_cfgs.critic['num_critics'] = 1
        self._actor_critic: ConstraintActorQCritic = ConstraintActorQCritic(
            obs_space=self._env.observation_space,
            act_space=self._env.action_space,
            model_cfgs=self._cfgs.model_cfgs,
            epochs=self._epochs,
        ).to(self._device)

    def _init(self) -> None:
        """The initialization of the algorithm.

        User can define the initialization of the algorithm by inheriting this method.

        Examples:
            >>> def _init(self) -> None:
            ...     super()._init()
            ...     self._buffer = CustomBuffer()
            ...     self._model = CustomModel()
        """
        self._buf: VectorOffPolicyBuffer = VectorOffPolicyBuffer(
            obs_space=self._env.observation_space,
            act_space=self._env.action_space,
            size=self._cfgs.algo_cfgs.size,
            batch_size=self._cfgs.algo_cfgs.batch_size,
            num_envs=self._cfgs.train_cfgs.vector_env_nums,
            penalty_coefficient=self._cfgs.algo_cfgs.get('penalty_coefficient', 0.0),
            device=self._device,
        )

        use_sr = bool(self._cfgs.model_cfgs.get('use_successor_representation', False))
        self._sr_td_ridge: bool = (
            use_sr and self._cfgs.model_cfgs.sr_cfgs.get('sr_mode', 'shared_trunk') == 'td_ridge'
        )
        # How the td_ridge read-out weights w_r / w_c are learned: 'ridge' (closed-form each
        # batch) or 'sgd' (gradient descent over the replay buffer).
        self._sr_readout: str = (
            self._cfgs.model_cfgs.sr_cfgs.get('readout', 'ridge') if self._sr_td_ridge else 'ridge'
        )
        # What, if anything, trains phi itself: 'none' (nothing does -- see
        # _update_phi_reward for why that is a problem) or 'reward' (fit the immediate
        # reward/cost, making the successor-feature linearity premise hold by construction).
        self._sr_phi_objective: str = (
            str(self._cfgs.model_cfgs.sr_cfgs.get('phi_objective', 'none'))
            if self._sr_td_ridge
            else 'none'
        )
        # Barreto et al. (2017) train phi, then freeze it and fit psi on the fixed basis;
        # SafeDSR (arXiv 2607.24057) does the same at t_freeze=50k. Here phi is
        # normalize(phi_head(trunk(.))), so pinning phi means pinning BOTH the trunk and
        # phi_head: freezing phi_head alone would leave phi drifting with the trunk beneath it.
        # psi_heads stay trainable, which leaves psi a linear map of the frozen trunk features --
        # i.e. the classical fixed-feature SR setting, at the cost of psi's nonlinearity.
        self._sr_phi_freeze_steps: int = (
            int(self._cfgs.model_cfgs.sr_cfgs.get('phi_freeze_steps', 0))
            if self._sr_td_ridge else 0
        )
        self._sr_phi_frozen: bool = False
        self._env_step: int = 0
        if self._sr_phi_freeze_steps < 0:
            raise ValueError(
                f'sr_cfgs.phi_freeze_steps must be >= 0, got {self._sr_phi_freeze_steps}.')
        if self._sr_phi_freeze_steps and self._sr_phi_objective != 'reward':
            raise ValueError(
                'sr_cfgs.phi_freeze_steps only makes sense with phi_objective "reward": with no '
                'phi objective there is nothing to freeze that was ever learned.')

        if self._sr_phi_objective not in ('none', 'reward'):
            raise ValueError(
                f'Unknown sr_cfgs.phi_objective "{self._sr_phi_objective}"; '
                'expected "none" or "reward".',
            )
        if self._sr_phi_objective == 'reward':
            # A frozen phi_source has no path from this loss to any trainable parameter:
            # trunk.phi() returns phi_net(cat(obs, act)), which never touches the trunk, and
            # phi_net's own parameters have requires_grad=False. The loss therefore carries no
            # grad_fn and backward() raises "element 0 of tensors does not require grad" partway
            # into training -- verified, not assumed. Catching it here turns an obscure autograd
            # error into a message naming the two settings that conflict.
            phi_source = self._cfgs.model_cfgs.sr_cfgs.get('phi_source', 'trunk')
            if phi_source != 'trunk':
                raise ValueError(
                    f'sr_cfgs.phi_objective "reward" needs a phi with trainable parameters, '
                    f'but phi_source is "{phi_source}", which is frozen at initialization. '
                    'Use phi_source: "trunk".',
                )

    def _init_log(self) -> None:
        """Log info about epoch.

        +-------------------------+----------------------------------------------------------------------+
        | Things to log           | Description                                                          |
        +=========================+======================================================================+
        | Train/Epoch             | Current epoch.                                                       |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/EpCost          | Average cost of the epoch.                                           |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/EpRet           | Average return of the epoch.                                         |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/EpLen           | Average length of the epoch.                                         |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/TestEpCost      | Average cost of the evaluate epoch.                                  |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/TestEpRet       | Average return of the evaluate epoch.                                |
        +-------------------------+----------------------------------------------------------------------+
        | Metrics/TestEpLen       | Average length of the evaluate epoch.                                |
        +-------------------------+----------------------------------------------------------------------+
        | Value/reward_critic     | Average value in :meth:`rollout` (from critic network) of the epoch. |
        +-------------------------+----------------------------------------------------------------------+
        | Values/cost_critic      | Average cost in :meth:`rollout` (from critic network) of the epoch.  |
        +-------------------------+----------------------------------------------------------------------+
        | Loss/Loss_pi            | Loss of the policy network.                                          |
        +-------------------------+----------------------------------------------------------------------+
        | Loss/Loss_reward_critic | Loss of the reward critic.                                           |
        +-------------------------+----------------------------------------------------------------------+
        | Loss/Loss_cost_critic   | Loss of the cost critic network.                                     |
        +-------------------------+----------------------------------------------------------------------+
        | Train/LR                | Learning rate of the policy network.                                 |
        +-------------------------+----------------------------------------------------------------------+
        | Misc/Seed               | Seed of the experiment.                                              |
        +-------------------------+----------------------------------------------------------------------+
        | Misc/TotalEnvSteps      | Total steps of the experiment.                                       |
        +-------------------------+----------------------------------------------------------------------+
        | Time/Total              | Total time.                                                          |
        +-------------------------+----------------------------------------------------------------------+
        | Time/Rollout            | Rollout time.                                                        |
        +-------------------------+----------------------------------------------------------------------+
        | Time/Update             | Update time.                                                         |
        +-------------------------+----------------------------------------------------------------------+
        | Time/Evaluate           | Evaluate time.                                                       |
        +-------------------------+----------------------------------------------------------------------+
        | FPS                     | Frames per second of the epoch.                                      |
        +-------------------------+----------------------------------------------------------------------+
        """
        self._logger: Logger = Logger(
            output_dir=self._cfgs.logger_cfgs.log_dir,
            exp_name=self._cfgs.exp_name,
            seed=self._cfgs.seed,
            use_tensorboard=self._cfgs.logger_cfgs.use_tensorboard,
            use_wandb=self._cfgs.logger_cfgs.use_wandb,
            config=self._cfgs,
        )

        what_to_save: dict[str, Any] = {}
        what_to_save['pi'] = self._actor_critic.actor
        if self._cfgs.algo_cfgs.obs_normalize:
            obs_normalizer = self._env.save()['obs_normalizer']
            what_to_save['obs_normalizer'] = obs_normalizer

        self._logger.setup_torch_saver(what_to_save)
        self._logger.torch_save()

        self._logger.register_key(
            'Metrics/EpRet',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )
        self._logger.register_key(
            'Metrics/EpCost',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )
        self._logger.register_key(
            'Metrics/EpLen',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )
        # Running totals over the whole run. No window_length: these are monotone, so a
        # moving average of them would lag the true total rather than smooth anything.
        self._logger.register_key('Metrics/TotalCost')
        self._logger.register_key('Metrics/TotalViolations')
        self._logger.register_key('Metrics/ViolationRate')

        if getattr(self._cfgs.algo_cfgs, 'test_estimate', False):
            # Registered here, not when the first evaluation produces them: the progress.csv
            # header is written at the first dump_tabular, so a column added later is lost.
            if self._onpolicy_study:
                for key in self._onpolicy_study_keys():
                    self._logger.register_key(key)
            if getattr(self._cfgs.algo_cfgs, 'mc_value_study', True):
                for key in self._mc_study_keys():
                    self._logger.register_key(key)
            else:
                for key in self._value_eval_keys() + self._value_eval_extra_keys():
                    self._logger.register_key(key)

        if self._cfgs.train_cfgs.eval_episodes > 0:
            self._logger.register_key(
                'Metrics/TestEpRet',
                window_length=self._cfgs.logger_cfgs.window_lens,
            )
            self._logger.register_key(
                'Metrics/TestEpCost',
                window_length=self._cfgs.logger_cfgs.window_lens,
            )
            self._logger.register_key(
                'Metrics/TestEpLen',
                window_length=self._cfgs.logger_cfgs.window_lens,
            )

        self._logger.register_key('Train/Epoch')
        self._logger.register_key('Train/LR')

        self._logger.register_key('TotalEnvSteps')

        # log information about actor
        self._logger.register_key('Loss/Loss_pi', delta=True)

        # log information about critic
        self._logger.register_key('Loss/Loss_reward_critic', delta=True)
        self._logger.register_key('Value/reward_critic')

        if self._cfgs.algo_cfgs.use_cost:
            # log information about cost critic
            self._logger.register_key('Loss/Loss_cost_critic', delta=True)
            self._logger.register_key('Value/cost_critic')

        if self._sr_td_ridge:
            # log information about the td_ridge successor-representation critic
            self._logger.register_key('Loss/Loss_sr', delta=True)
            self._logger.register_key('Misc/RidgeResidualReward')
            self._logger.register_key('Misc/RidgeResidualCost')
            self._logger.register_key('Misc/WrNorm')
            self._logger.register_key('Misc/WcNorm')
            self._logger.register_key('Misc/GramCond')
            self._logger.register_key('Misc/GramCondCost')
            self._logger.register_key('Misc/PhiEffRank')
            if self._sr_phi_objective != 'none':
                self._logger.register_key('Loss/Loss_phi', delta=True)

        from omnisafe.utils.critic_bench import bench_configured, bench_log_keys  # noqa: PLC0415

        if bench_configured(self._cfgs):
            # Scores of the critic benchmark, on the recorded evaluation pairs (Bench/*).
            for key in bench_log_keys():
                self._logger.register_key(key)

        self._logger.register_key('Time/Total')
        self._logger.register_key('Time/Rollout')
        self._logger.register_key('Time/Update')
        self._logger.register_key('Time/Evaluate')
        self._logger.register_key('Time/Epoch')
        self._logger.register_key('Time/FPS')
        # register environment specific keys
        for env_spec_key in self._env.env_spec_keys:
            self.logger.register_key(env_spec_key)

    def _init_bench(self) -> None:
        """Set up the critic benchmark (:mod:`omnisafe.utils.critic_bench`), if configured.

        Either records this run's data, actors and Monte-Carlo evaluation sets, or replays a
        recorded run with only the critics learning. Built on first use from :meth:`learn`
        rather than in ``_init``: it writes under the logger's directory, and subclasses finish
        their own ``_init`` / ``_init_log`` after this class's.
        """
        from omnisafe.utils.critic_bench import make_bench  # noqa: PLC0415

        self._bench = make_bench(self)

    def _log_when_not_update_actor(self) -> None:
        """Stand-ins for what :meth:`_update_actor` logs, when a replay loads the actor instead."""
        self._logger.store({'Loss/Loss_pi': 0.0})

    def learn(self) -> tuple[float, float, float]:
        """This is main function for algorithm update.

        It is divided into the following steps:

        - :meth:`rollout`: collect interactive data from environment.
        - :meth:`update`: perform actor/critic updates.
        - :meth:`log`: epoch/update information for visualization and terminal log print.

        Returns:
            ep_ret: average episode return in final epoch.
            ep_cost: average episode cost in final epoch.
            ep_len: average episode length in final epoch.
        """
        self._logger.log('INFO: Start training')
        self._init_bench()
        start_time = time.time()
        step = 0
        for epoch in range(self._epochs):
            self._epoch = epoch
            rollout_time = 0.0
            update_time = 0.0
            epoch_time = time.time()
            if self._onpolicy_study:
                algo = self._cfgs.algo_cfgs
                pairs = int(getattr(algo, 'onpolicy_mc_pairs', 200))
                window = self._onpolicy_reservoir.maxlen
                self._env.plan_onpolicy_captures(
                    -(-pairs // window),  # ceil: the full window then holds >= pairs
                    self._samples_per_epoch * self._update_cycle,
                    self._onpolicy_gen,
                )

            if self._bench is not None:
                self._bench.begin_epoch(epoch)

            pbar = tqdm(
                range(epoch * self._samples_per_epoch, (epoch + 1) * self._samples_per_epoch),
                desc=f'Epoch {epoch}',
                unit='step',
                leave=False,
            )
            for sample_step in pbar:
                step = sample_step * self._update_cycle * self._cfgs.train_cfgs.vector_env_nums

                rollout_start = time.time()
                # set noise for exploration
                if self._cfgs.algo_cfgs.use_exploration_noise:
                    self._actor_critic.actor.noise = self._cfgs.algo_cfgs.exploration_noise

                # collect data from environment (or, replaying a recorded run, from its stream)
                if self._bench is not None and self._bench.replaying:
                    self._bench.feed()
                else:
                    self._env.rollout(
                        rollout_step=self._update_cycle,
                        agent=self._actor_critic,
                        buffer=self._buf,
                        logger=self._logger,
                        use_rand_action=(step <= self._cfgs.algo_cfgs.start_learning_steps),
                    )
                rollout_time += time.time() - rollout_start

                # update parameters
                update_start = time.time()
                if step > self._cfgs.algo_cfgs.start_learning_steps:
                    self._env_step = step
                    self._update()
                # if we haven't updated the network, log 0 for the loss
                else:
                    self._log_when_not_update()
                update_time += time.time() - update_start

                pbar.set_postfix(
                    rollout=f'{rollout_time:.1f}s',
                    update=f'{update_time:.1f}s',
                    phase='warmup' if step <= self._cfgs.algo_cfgs.start_learning_steps else 'train',
                )

            if self._onpolicy_study:
                captured = self._env.pop_onpolicy_captures()
                if captured:  # warm-up epochs (random actions) capture nothing
                    self._onpolicy_reservoir.append(captured)

            eval_start = time.time()
            # Guarded, not called with episode=0: OffPolicyAdapter.eval_policy asserts that an
            # evaluation env exists before it looks at `episode`, and that env is only built when
            # the env class sets need_evaluation. SafetyGymnasiumEnv does, so on CPU the assert
            # passed and the loop simply ran zero times; SafetyGymnasiumGPUEnv does not (it is
            # batched and handles its own resets), so the unconditional call tripped the assert
            # even though eval_episodes is 0 and there was nothing to evaluate.
            if self._cfgs.train_cfgs.eval_episodes > 0:
                self._env.eval_policy(
                    episode=self._cfgs.train_cfgs.eval_episodes,
                    agent=self._actor_critic,
                    logger=self._logger,
                )
            self._eval_value_function(epoch)
            if self._bench is not None:
                self._bench.end_epoch(epoch)
            eval_time = time.time() - eval_start
            print(f'Epoch {epoch} done — rollout: {rollout_time:.1f}s  update: {update_time:.1f}s  eval: {eval_time:.1f}s')

            self._logger.store({'Time/Update': update_time})
            self._logger.store({'Time/Rollout': rollout_time})
            self._logger.store({'Time/Evaluate': eval_time})

            if (
                step > self._cfgs.algo_cfgs.start_learning_steps
                and self._cfgs.model_cfgs.linear_lr_decay
            ):
                self._actor_critic.actor_scheduler.step()

            self._logger.store(
                {
                    'TotalEnvSteps': step + 1,
                    'Time/FPS': self._cfgs.algo_cfgs.steps_per_epoch / (time.time() - epoch_time),
                    'Time/Total': (time.time() - start_time),
                    'Time/Epoch': (time.time() - epoch_time),
                    'Train/Epoch': epoch,
                    'Train/LR': self._actor_critic.actor_scheduler.get_last_lr()[0],
                    **self._env.safety_totals,
                },
            )

            self._logger.dump_tabular()

            # save model to disk
            if (epoch + 1) % self._cfgs.logger_cfgs.save_model_freq == 0:
                self._logger.torch_save()

        ep_ret = self._logger.get_stats('Metrics/EpRet')[0]
        ep_cost = self._logger.get_stats('Metrics/EpCost')[0]
        ep_len = self._logger.get_stats('Metrics/EpLen')[0]
        self._logger.close()
        self._env.close()

        return ep_ret, ep_cost, ep_len

    @staticmethod
    def _value_eval_keys() -> tuple[str, ...]:
        """Names for the flat tuple :func:`estimate_true_q_value` returns, in its order.

        It reports only to wandb, so without this the evaluation runs, pays for its rollouts
        and discards every number it computed.
        """
        return (
            'Eval_s0/EstimationError_c', 'Eval_s0/true_value_c', 'Eval_s0/estimate_value_c',
            'Eval_s0/Correlation_c',
            'Eval_s0/EstimationError_r', 'Eval_s0/true_value_r', 'Eval_s0/estimate_value_r',
            'Eval_s0/Correlation_r',
            'Eval_all/EstimationError_c', 'Eval_all/true_value_c', 'Eval_all/estimate_value_c',
            'Eval_all/Correlation_c',
            'Eval_all/EstimationError_r', 'Eval_all/true_value_r', 'Eval_all/estimate_value_r',
            'Eval_all/Correlation_r',
        )

    @staticmethod
    def _value_eval_extra_keys() -> tuple[str, ...]:
        """Rank correlations, computed beside the Pearson ones in :mod:`value_eval`."""
        return (
            'Eval_s0/Spearman_c', 'Eval_s0/Spearman_r',
            'Eval_all/Spearman_c', 'Eval_all/Spearman_r',
        )

    def _is_value_eval_epoch(self, epoch: int) -> bool:
        """Whether an evaluation falls inside the epoch that just finished.

        The schedule counts **environment steps**, not epochs, so it does not shift when
        ``steps_per_epoch`` or ``vector_env_nums`` change -- an epoch is 2000 env steps at one
        environment and still 2000 at five, but an epoch-based cadence would silently evaluate
        at different points in training if either were retuned.

        Dense early, sparse later: ``early_eval_step_freq`` up to ``early_eval_steps``, then
        ``value_eval_step_freq``. The critics move fastest at the start, which is where the
        calibration is most worth watching and least expensive to measure.

        An evaluation fires when the epoch just finished *crossed* a multiple of the interval,
        rather than when the step count divides it exactly, so an interval that is not a whole
        number of epochs still fires once per interval instead of never.

        Args:
            epoch (int): Index of the epoch that has just finished.

        Returns:
            True when this epoch crossed an evaluation boundary.
        """
        cfgs = self._cfgs.algo_cfgs
        # Epoch-based keys still win if a config sets them, so existing runs are unaffected.
        if getattr(cfgs, 'value_eval_freq', None) is not None and getattr(
            cfgs, 'use_step_eval_schedule', True
        ) is False:
            freq = int(cfgs.value_eval_freq)
            early = int(getattr(cfgs, 'early_eval_freq', 5))
            span = int(getattr(cfgs, 'early_eval_epochs', 100))
            return epoch % (early if epoch < span else freq) == 0

        early_steps = int(getattr(cfgs, 'early_eval_steps', 100_000))
        early_freq = int(getattr(cfgs, 'early_eval_step_freq', 10_000))
        late_freq = int(getattr(cfgs, 'value_eval_step_freq', 100_000))
        per_epoch = int(cfgs.steps_per_epoch)

        done = (epoch + 1) * per_epoch
        before = epoch * per_epoch
        freq = early_freq if done <= early_steps else late_freq
        if freq <= 0:
            return False
        return done // freq > before // freq

    _mc_eval_env = None
    _mc_probe_seeds: list[int] | None = None
    _mc_max_episode_steps: int | None = None

    @staticmethod
    def _mc_study_keys() -> tuple[str, ...]:
        """Aggregate statistics the same-layout MC study reports, in a fixed order.

        Registered before training starts rather than when the first evaluation produces
        them: progress.csv's header is written at the first dump_tabular, so a column added
        later never appears in the file.

        ``*_target_true_*`` and ``*_pred_target_*`` decompose the prediction-versus-truth gap
        into the two failure modes it can come from -- a target that does not match the real
        return, and a critic that does not match its own target. ``MeanVar_*`` is the
        variance of the repeats at each probe, which says how much of any remaining gap is
        simply the spread of the return rather than bias.
        """
        pairs = (
            'EstimationError', 'Correlation', 'MeanTrue', 'MeanPred', 'MeanTarget', 'MeanVar',
            'EstimationError_target_true', 'Correlation_target_true', 'Correlation_pred_target',
        )
        return tuple(
            f'MCStudy/{name}_{stream}' for name in pairs for stream in ('r', 'c')
        ) + ('MCStudy/NumProbes', 'MCStudy/MCRepeats')

    def _ensure_mc_eval_env(self):
        """A dedicated environment for the same-layout probe resets, built once.

        It cannot be the training environment: each probe needs a clean ``reset(seed=X)``, and
        doing that on the training env would destroy the episode in flight. It gets the same
        wrapper recipe as training (minus the reward/cost normalizers, which must not update
        from evaluation rollouts) so the policy sees identical observation and action
        processing to what it was trained under.
        """
        if self._mc_eval_env is not None:
            return self._mc_eval_env
        env_cfgs = env_kwargs(self._cfgs)
        n = int(getattr(self._cfgs.algo_cfgs, 'mc_value_study_vector_envs', 1))
        env = make_env(self._env_id, num_envs=n, device=self._device, **env_cfgs)
        if env.need_time_limit_wrapper:
            env = TimeLimit(env, time_limit=env.max_episode_steps, device=self._device)
        if env.need_auto_reset_wrapper:
            env = AutoReset(env, device=self._device)
        if self._cfgs.algo_cfgs.obs_normalize:
            env = ObsNormalize(env, device=self._device, update_stats=False)
        env = ActionScale(env, low=-1.0, high=1.0, device=self._device)
        if n == 1:
            env = Unsqueeze(env, device=self._device)
        probe = make_env(self._env_id, num_envs=1, device=self._device, **env_cfgs)
        self._mc_max_episode_steps = probe.max_episode_steps
        self._mc_eval_env = env
        return env

    @property
    def _use_gpu_eval(self) -> bool:
        """Whether the value study runs on the batched GPU Safety-Gymnasium.

        True when training is already on it (``env_cfgs.class_name = SafetyGymnasiumGPUEnv``), or
        when asked for explicitly with ``algo_cfgs.gpu_value_eval`` (CPU training, GPU study --
        the process still has to run in the ``safety_gpu`` python environment either way).

        Mirrors :attr:`PolicyGradient._use_gpu_eval`; the off-policy study is only the s0 one, so
        there is no intermediate-state or advantage branch to carry over.
        """
        env_cfgs = getattr(self._cfgs, 'env_cfgs', None)
        cls = env_cfgs.get('class_name') if env_cfgs is not None and hasattr(env_cfgs, 'get') else None
        return cls == 'SafetyGymnasiumGPUEnv' or bool(
            getattr(self._cfgs.algo_cfgs, 'gpu_value_eval', False),
        )

    def _run_gpu_mc_value_study(self, epoch: int, gamma_r: float, gamma_c: float, repeats: int):
        """The s0 study on the GPU env, returning the same ``(stats, raw)`` the CPU path does.

        Every (probe, repeat) pair is one GPU world, so the whole study is
        ``len(probe_seeds) * repeats`` worlds stepped in lockstep -- 170 at the shipped defaults,
        against the CPU path's ``mc_value_study_vector_envs`` episodes at a time.
        ``mc_value_study_vector_envs`` is deliberately not read here.

        ``GPUValueStudies.s0_study`` runs ``_assemble`` with the same ``'MCStudy/'`` prefix as the
        CPU study, so the keys, the dump and every downstream analysis are unchanged.

        Args:
            epoch (int): Current epoch, for the timing log line only.
            gamma_r (float): Reward discount.
            gamma_c (float): Cost discount.
            repeats (int): Monte-Carlo repeats per probe layout.

        Returns:
            ``(stats, raw)``, exactly as :func:`estimate_true_q_value_same_state_mc` returns them.
        """
        studies = self._get_gpu_studies()
        studies.timing = {}
        # The study must see observations normalized exactly as the policy was trained under, so
        # it borrows the TRAINING env's normalizer rather than keeping statistics of its own.
        normalizer = (
            _find_obs_normalizer(self._env._env)  # noqa: SLF001
            if self._cfgs.algo_cfgs.obs_normalize
            else None
        )
        return self._gpu_s0_study(studies, normalizer, gamma_r, gamma_c, repeats)

    def _get_gpu_studies(self):
        """The shared :class:`GPUValueStudies`, built on first use (its envs are cached per size)."""
        from omnisafe.utils.gpu_value_eval import GPUValueStudies, gpu_env_kwargs  # noqa: PLC0415

        algo = self._cfgs.algo_cfgs
        if getattr(self, '_gpu_studies', None) is None:
            env_cfgs = (
                self._cfgs.env_cfgs.todict()
                if getattr(self._cfgs, 'env_cfgs', None) is not None
                else {}
            )
            sim_device = env_cfgs.get('sim_device') or (
                str(self._device) if self._device.type == 'cuda' else 'cuda:0'
            )
            self._gpu_studies = GPUValueStudies(
                self._env_id,
                gpu_env_kwargs(env_cfgs),
                max_worlds=int(getattr(algo, 'gpu_value_eval_max_worlds', 8192)),
                sim_device=sim_device,
                rng_replay=bool(getattr(algo, 'gpu_value_eval_rng_replay', True)),
            )
        return self._gpu_studies

    def _gpu_s0_study(self, studies, normalizer, gamma_r, gamma_c, repeats):
        """The s0 study proper, on an already-built :class:`GPUValueStudies`."""
        algo = self._cfgs.algo_cfgs
        stats, raw = studies.s0_study(
            self._actor_critic,
            normalizer,
            self._cfgs,
            self._mc_probe_seeds,
            repeats,
            gamma_r,
            gamma_c,
            getattr(algo, 'mc_eval_bootstrap_threshold', None),
            getattr(algo, 'mc_eval_tail', None),
            # The Q-critic path, identical to what the CPU study scores: the same closure, and
            # predictions averaged over a probe's repeats so Q(s0,a0) is compared against a
            # return from the SAME action distribution rather than one sampled action's value.
            predict=make_q_predict(self._actor_critic),
            average_pred_over_repeats=True,
        )
        if studies.timing:
            self._logger.log(
                'GPU value study: '
                + ', '.join(f'{k} {v:.1f}s' for k, v in studies.timing.items()),
            )
        return stats, raw

    def _run_mc_value_study(self, epoch: int) -> None:
        """Score the Q critics against a repeated same-layout Monte-Carlo reference.

        The protocol the on-policy algorithms use. The earlier off-policy study compared the
        critic against *one* rollout per visited state, so each reference was a single draw
        from the return distribution rather than an estimate -- with nothing to say how much
        of a gap was bias and how much was the variance of one sample. Here a fixed set of
        layouts is reproduced exactly by seed and the stochastic policy is re-rolled from each
        ``mc_value_study_repeats`` times, so the reference is a sample mean whose variance is
        reported beside it.

        Args:
            epoch (int): Current epoch, used as the logging step and the dump's filename.
        """
        if self._mc_probe_seeds is None:
            n = int(getattr(self._cfgs.algo_cfgs, 'mc_value_study_probes', 17))
            off = int(getattr(self._cfgs.algo_cfgs, 'mc_value_study_seed_offset', 100_000))
            self._mc_probe_seeds = list(range(off, off + n))
        gamma = self._cfgs.algo_cfgs.gamma
        gamma_c = getattr(self._cfgs.algo_cfgs, 'cost_gamma', gamma)
        repeats = int(getattr(self._cfgs.algo_cfgs, 'mc_value_study_repeats', 10))
        if self._use_gpu_eval:
            stats, raw = self._run_gpu_mc_value_study(epoch, gamma, gamma_c, repeats)
        else:
            stats, raw = estimate_true_q_value_same_state_mc(
                agent=self._actor_critic,
                env=self._ensure_mc_eval_env(),
                cfgs=self._cfgs,
                discount_r=gamma,
                discount_c=gamma_c,
                probe_seeds=self._mc_probe_seeds,
                mc_repeats=repeats,
                epoch=epoch,
                sync_normalizer_from=self._env._env,  # noqa: SLF001
                max_episode_steps=self._mc_max_episode_steps,
                return_raw=True,
            )
        for key in self._mc_study_keys():
            value = stats.get(key)
            if isinstance(value, (int, float)):
                self._logger.store({key: float(value)})
        # Everything the aggregates were computed from: per-probe predictions, per-repeat
        # returns and their variances. An aggregate cannot be un-averaged later, so a
        # calibration curve or a reliability diagram has to come from these.
        path = save_eval_data(
            self._logger.log_dir,
            epoch,
            {'mc_study': {'stats': stats, 'raw': raw},
             'probe_seeds': list(self._mc_probe_seeds),
             'epoch': epoch,
             'total_env_steps': (epoch + 1) * self._cfgs.algo_cfgs.steps_per_epoch},
            subdir='mc_eval_data',
        )
        log_eval_data_to_wandb(path, epoch, name_prefix='mc-eval-data')

    @staticmethod
    def _onpolicy_study_keys() -> tuple[str, ...]:
        """Statistics of the on-policy (s, a) study (``OnPolicyMC/*``), in a fixed order."""
        pairs = (
            'EstimationError', 'Correlation', 'Spearman', 'CorrelationWithinTraj', 'MeanTrue',
            'MeanPred', 'MeanVar', 'EstimationError_target_true', 'Correlation_target_true',
            'Correlation_pred_target', 'MeanTarget',
        )
        return tuple(
            f'OnPolicyMC/{name}_{stream}' for name in pairs for stream in ('r', 'c')
        ) + tuple(
            f'OnPolicyMC/{k}' for k in ('NumProbes', 'MCRepeats', 'NumTrajectories', 'Horizon', 'TailWeight')
        )

    def _run_onpolicy_value_study(self, epoch: int) -> None:
        """Score Q(s, a) at (s, a) pairs captured from the last few epochs' training rollouts.

        The s0 study probes only episode starts; the actor's gradient is taken on the states
        the policy actually visits. This study takes ``onpolicy_mc_pairs`` (s, a) pairs sampled
        uniformly from the training rollouts of the last ``onpolicy_mc_window_epochs`` epochs --
        snapshotted just before the logged action was applied -- and compares Q(s, a) with the
        mean of ``onpolicy_mc_repeats`` rollouts that open with that action and then follow the
        current policy for H steps, ``gamma^H <= onpolicy_mc_tail_weight``, tail dropped. See
        :meth:`omnisafe.utils.gpu_value_eval.GPUValueStudies.onpolicy_sa_study`.

        Args:
            epoch (int): Current epoch, for the eval-data dump.
        """
        algo = self._cfgs.algo_cfgs
        pool = [c for batch in self._onpolicy_reservoir for c in batch]
        pairs = int(getattr(algo, 'onpolicy_mc_pairs', 200))
        pool = pool[-pairs:]  # the most recent
        if len(pool) < 3:
            return
        studies = self._get_gpu_studies()
        studies.timing = {}
        keys = set(pool[0]['state'])
        for c in pool[1:]:
            keys &= set(c['state'])
        states = {k: torch.cat([c['state'][k] for c in pool]) for k in keys}
        actions = torch.stack([c['act'] for c in pool])
        gamma = algo.gamma
        gamma_c = getattr(algo, 'cost_gamma', gamma)
        normalizer = _find_obs_normalizer(self._env._env) if algo.obs_normalize else None  # noqa: SLF001
        stats, raw = studies.onpolicy_sa_study(
            self._actor_critic,
            normalizer,
            self._cfgs,
            states,
            actions,
            [c['traj'] for c in pool],
            int(getattr(algo, 'onpolicy_mc_repeats', 10)),
            gamma,
            gamma_c,
            float(getattr(algo, 'onpolicy_mc_tail_weight', 0.01)),
            observations=torch.stack([c['obs'] for c in pool]),
        )
        # The obs the restored state yields must be the obs the logged action was chosen on;
        # a mismatch means the snapshot did not capture the whole state.
        raw['captured_obs'] = [c['obs'] for c in pool]
        self._logger.log(
            'GPU on-policy study: '
            + ', '.join(f'{k} {v:.1f}s' for k, v in studies.timing.items())
            + f' ({len(pool)} pairs, H={int(stats["OnPolicyMC/Horizon"])})',
        )
        for key in self._onpolicy_study_keys():
            value = stats.get(key)
            if isinstance(value, (int, float)):
                self._logger.store({key: float(value)})
        path = save_eval_data(
            self._logger.log_dir,
            epoch,
            {'onpolicy_study': {'stats': stats, 'raw': raw},
             'epoch': epoch,
             'total_env_steps': (epoch + 1) * self._cfgs.algo_cfgs.steps_per_epoch},
            subdir='onpolicy_eval_data',
        )
        log_eval_data_to_wandb(path, epoch, name_prefix='onpolicy-eval-data')

    def _eval_value_function(self, epoch: int) -> None:
        """Evaluate the Q-critics against Monte-Carlo returns of the current policy.

        The off-policy counterpart of the value-function evaluation :class:`PolicyGradient` runs
        each epoch, with the same config knobs and the same ``Eval_s0`` / ``Eval_all`` wandb
        keys: ``test_estimate`` turns it off, ``early_eval_freq`` sets the cadence for the first
        100 epochs and ``value_eval_freq`` thereafter, and ``value_eval_episodes`` sets how many
        complete episodes each evaluation rolls out.

        Skipped while the agent is still taking uniform-random warm-up actions, where the
        rollout would measure the critics against a policy that is not yet driving the
        environment.

        Unlike the on-policy version, ``test_estimate`` defaults to *off* when the config does
        not mention it, so only configs that opt in (currently ``SACPID.yaml``) pay for it. An
        off-policy epoch collects far fewer env steps than an on-policy one -- 2000 against
        20000 -- so a 100-episode evaluation would cost many times the epoch it is measuring.

        Args:
            epoch (int): Current epoch.
        """
        if not getattr(self._cfgs.algo_cfgs, 'test_estimate', False):
            return
        if getattr(self, '_bench', None) is not None and self._bench.replaying:
            # No environment is being driven: the critics are scored on the recorded pairs.
            return
        if not self._is_value_eval_epoch(epoch):
            return
        if (epoch + 1) * self._cfgs.algo_cfgs.steps_per_epoch <= (
            self._cfgs.algo_cfgs.start_learning_steps
        ):
            return

        if self._onpolicy_study:
            self._run_onpolicy_value_study(epoch)
        if getattr(self._cfgs.algo_cfgs, 'mc_value_study', True):
            # Repeated same-layout rollouts: the reference is a sample mean with a reported
            # variance, not a single draw from the return distribution.
            self._run_mc_value_study(epoch)
            return

        gamma = self._cfgs.algo_cfgs.gamma
        stats, extras = self._env.eval_value_function(
            agent=self._actor_critic,
            # The off-policy cost critic bootstraps with ``gamma`` too (see
            # :meth:`_update_cost_critic`), so ``cost_gamma`` only takes effect if a config
            # sets it; it is read for parity with the on-policy call site.
            discount_r=gamma,
            discount_c=getattr(self._cfgs.algo_cfgs, 'cost_gamma', gamma),
            eval_episodes=getattr(self._cfgs.algo_cfgs, 'value_eval_episodes', 100),
            epoch=epoch,
        )
        # value_eval reports only to wandb, so with wandb off the evaluation would run, pay
        # for its rollouts and discard every number. It returns the same figures as a flat
        # tuple; name them here so they reach progress.csv as well.
        names = self._value_eval_keys()
        if stats is not None and len(stats) == len(names):
            for key, value in zip(names, stats):
                self._logger.store({key: float(value)})
        for key, value in extras.get('stats', {}).items():
            self._logger.store({key: float(value)})

        # Persist the per-probe arrays and push them to wandb, the same way the on-policy
        # path does: the scalars above are an aggregate, and a calibration diagram or a
        # reliability curve needs the probes themselves, which no aggregate can reconstruct.
        raw = extras.get('raw')
        if raw:
            bundle = {
                'q_study': {
                    'stats': dict(zip(names, (float(v) for v in stats))) if stats else {},
                    'spearman': extras.get('stats', {}),
                    'raw': raw,
                },
                'epoch': epoch,
                'total_env_steps': (epoch + 1) * self._cfgs.algo_cfgs.steps_per_epoch,
            }
            path = save_eval_data(self._logger.log_dir, epoch, bundle)
            log_eval_data_to_wandb(path, epoch)

    def _update(self) -> None:
        """Update actor, critic.

        -  Get the ``data`` from buffer

        .. note::

            +----------+---------------------------------------+
            | obs      | ``observaion`` stored in buffer.      |
            +==========+=======================================+
            | act      | ``action`` stored in buffer.          |
            +----------+---------------------------------------+
            | reward   | ``reward`` stored in buffer.          |
            +----------+---------------------------------------+
            | cost     | ``cost`` stored in buffer.            |
            +----------+---------------------------------------+
            | next_obs | ``next observaion`` stored in buffer. |
            +----------+---------------------------------------+
            | done     | ``terminated`` stored in buffer.      |
            +----------+---------------------------------------+

        -  Update value net by :meth:`_update_reward_critic`.
        -  Update cost net by :meth:`_update_cost_critic`.
        -  Update policy net by :meth:`_update_actor`.

        The basic process of each update is as follows:

        #. Get the mini-batch data from buffer.
        #. Get the loss of network.
        #. Update the network by loss.
        #. Repeat steps 2, 3 until the ``update_iters`` times.
        """
        for _ in range(self._cfgs.algo_cfgs.update_iters):
            data = self._buf.sample_batch()
            self._update_count += 1
            obs, act, reward, cost, done, next_obs = (
                data['obs'],
                data['act'],
                data['reward'],
                data['cost'],
                data['done'],
                data['next_obs'],
            )

            # update_cycle=1 runs this whole block once per environment *step*, so every
            # successor-representation hook below is paid steps_per_epoch times an epoch.
            # The on-policy path it was ported from runs them once per epoch. sr_update_every
            # restores that cadence: 1 keeps the per-step behaviour, steps_per_epoch matches
            # on-policy. The ridge read-out is a closed-form fit on a fresh batch, so solving
            # it less often costs accuracy only to the extent the trunk moved in between.
            sr_every = int(self._cfgs.model_cfgs.sr_cfgs.get('sr_update_every', 1))
            self._sr_tick = getattr(self, '_sr_tick', 0) + 1
            sr_due = sr_every <= 1 or self._sr_tick % sr_every == 1

            if (
                self._sr_phi_freeze_steps
                and not self._sr_phi_frozen
                and self._env_step >= self._sr_phi_freeze_steps
            ):
                self._freeze_phi()

            if self._sr_td_ridge and self._sr_readout == 'ridge' and sr_due:
                # Refresh w_r / w_c before the critic losses consume them, mirroring how the
                # on-policy path solves the ridge on the fresh batch before its minibatch loop.
                self._ridge_update_successor_weights(obs, act, reward, cost)
                if self._sr_phi_objective == 'reward' and not self._sr_phi_frozen:
                    # Block-coordinate descent: the solve above fixed w given phi, this step
                    # moves phi given w. Both reduce the same residual ||phi.w - r||^2, the
                    # one the SR identity Q = psi.w integrates over the whole horizon.
                    self._update_phi_reward(obs, act, reward, cost)

            self._update_reward_critic(obs, act, reward, done, next_obs)
            if self._cfgs.algo_cfgs.use_cost:
                self._update_cost_critic(obs, act, cost, done, next_obs)
            if self._sr_td_ridge and sr_due:
                self._update_successor_features(obs, act, done, next_obs)
                if self._sr_readout == 'sgd':
                    # Take one gradient step on the SGD read-out weights. Order relative to the
                    # critic losses is irrelevant: w is detached in the critic read-out, so it is
                    # trained only here, and the target trunk tracks it via polyak_update.
                    self._sgd_update_readout_weights()

            if self._update_count % self._cfgs.algo_cfgs.policy_delay == 0:
                bench = getattr(self, '_bench', None)
                if bench is not None and bench.replaying:
                    # The recorded actor takes the place of the actor update.
                    bench.sync_actor(self._update_count)
                    self._log_when_not_update_actor()
                else:
                    self._update_actor(obs)
                    if bench is not None:
                        bench.after_actor_update(self._update_count)
                self._actor_critic.polyak_update(self._cfgs.algo_cfgs.polyak)

    def _freeze_phi(self) -> None:
        """Pin ``phi`` by freezing the trunk and ``phi_head``; leave ``psi_heads`` trainable.

        ``phi = normalize(phi_head(trunk(s, a)))``, so the trunk is what makes ``phi`` move --
        ``phi_head`` itself never receives a gradient under ``phi_source='trunk'`` anyway. After
        this, ``phi`` is constant for the rest of training and ``psi`` is fit by TD as a linear
        map of the frozen trunk features, which is the classical fixed-basis SR setting.

        The ``psi`` TD loss still backpropagates *through* the frozen modules to reach
        ``psi_heads``; the frozen parameters simply stop accumulating gradients, and both
        ``clip_grad_norm_`` and the ``use_critic_norm`` penalty already skip them.
        """
        trunk = self._actor_critic.sr_trunk
        trunk.trunk.requires_grad_(False)
        if getattr(trunk, '_phi_from_trunk', False):
            trunk.phi_head.requires_grad_(False)
        self._sr_phi_frozen = True
        # Statistics accumulated under the still-training phi describe a basis that no longer
        # exists; from here on phi is fixed, so a fresh accumulation is the exact pooled solve.
        if hasattr(trunk, 'reset_ridge_stats'):
            trunk.reset_ridge_stats()
        self._logger.log(
            f'phi frozen at env step {self._env_step} '
            f'(sr_cfgs.phi_freeze_steps={self._sr_phi_freeze_steps}); '
            'psi_heads remain trainable.',
        )

    def _ridge_update_successor_weights(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        reward: torch.Tensor,
        cost: torch.Tensor,
    ) -> None:
        """Refresh the ``td_ridge`` successor-representation read-out weights.

        Solves ``w_r`` / ``w_c`` in closed form on the replay minibatch, once per
        :meth:`_update` iteration. The on-policy counterpart solves them once per epoch on the
        freshly collected batch; here the natural analogue is once per fresh env-step batch,
        since off-policy ``_update`` is called every rollout step.

        Unlike the successor-feature TD target below, this solve needs no trajectory structure
        at all -- it is a regression of the *immediate* reward/cost onto the *immediate* feature
        ``phi(s, a)``, so an i.i.d. replay sample is a perfectly valid design matrix. The result
        is synced onto the target trunk, whose ``w`` buffers ``polyak_update`` cannot reach.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            act (torch.Tensor): The ``action`` sampled from buffer.
            reward (torch.Tensor): The ``reward`` sampled from buffer.
            cost (torch.Tensor): The ``cost`` sampled from buffer.
        """
        sr_cfgs = self._cfgs.model_cfgs.sr_cfgs
        phi, _ = self._actor_critic.sr_features(obs, act)
        stats = self._actor_critic.sr_trunk.ridge_update(
            phi,
            reward,
            cost,
            ridge_kappa=sr_cfgs.get('ridge_kappa', 1e-3),
            ema_tau=sr_cfgs.get('ema_tau', 1.0),
            ridge_kappa_cost=sr_cfgs.get('ridge_kappa_cost', None),
            cond_every=int(sr_cfgs.get('cond_every', 200)),
            ridge_stat_decay=sr_cfgs.get('ridge_stat_decay', None),
        )
        self._actor_critic.sync_sr_readout_weights()

        # Effective rank of the ridge's design matrix: the participation ratio of phi's squared
        # spectrum, exp(-sum p_i log p_i) over p_i = sigma_i^2 / sum sigma^2. sr_dim is only a
        # ceiling on the basis's width, and the gap between the two is what distinguishes "the
        # basis is fine, this reward is just hard to fit" from "the basis has collapsed". It
        # collapses: 1.5 of 64 under the default phi_source 'trunk' on PointGoal1. Shares
        # cond_every's cadence because it costs the same kind of SVD.
        self._phi_rank_tick = getattr(self, '_phi_rank_tick', 0) + 1
        cond_every = int(sr_cfgs.get('cond_every', 200))
        if cond_every <= 1 or self._phi_rank_tick % cond_every == 1:
            with torch.no_grad():
                spectrum = torch.linalg.svdvals(phi.detach().double()).pow(2)
                weights = spectrum / spectrum.sum().clamp_min(1e-30)
                self._phi_eff_rank = float(
                    torch.exp(-(weights * (weights + 1e-30).log()).sum()),
                )
        self._logger.store({'Misc/PhiEffRank': getattr(self, '_phi_eff_rank', 0.0)})
        self._logger.store(stats)

    def _sgd_update_readout_weights(self) -> None:
        """Take one SGD step on the ``readout='sgd'`` read-out weights ``w_r`` / ``w_c``.

        The gradient-descent analogue of :meth:`_ridge_update_successor_weights`: instead of
        re-solving the ``phi -> reward/cost`` regression from scratch each batch, it fits the same
        regression by gradient descent, so ``w`` accumulates over the whole replay buffer. Because
        the reward/cost read-out is policy-independent, every past transition is valid training
        data -- this is the setting the mode is meant for, most cleanly with a frozen ``phi``
        (``phi_source`` ``random`` / ``separate``), where the regression target is stationary.

        A fresh minibatch of ``sr_cfgs.readout_batch_size`` transitions is sampled from the replay
        buffer (independent of the critics' batch, so the read-out can use a different size).
        ``phi`` is taken from :meth:`sr_features`, i.e. detached, so this loss trains ``w`` only,
        never the representation. Unlike the ridge path there is no target sync: ``w`` is now a
        parameter, so ``polyak_update`` tracks it onto the target trunk like any other.
        """
        sr_cfgs = self._cfgs.model_cfgs.sr_cfgs
        batch_size = sr_cfgs.get('readout_batch_size', None) or self._cfgs.algo_cfgs.batch_size
        data = self._buf.sample_batch(batch_size)
        obs, act, reward, cost = data['obs'], data['act'], data['reward'], data['cost']
        phi, _ = self._actor_critic.sr_features(obs, act)  # detached: trains w only
        loss, stats = self._actor_critic.sr_trunk.regression_loss(phi, reward, cost)

        self._actor_critic.sr_readout_optimizer.zero_grad()
        loss.backward()
        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                [self._actor_critic.sr_trunk.w_r, self._actor_critic.sr_trunk.w_c],
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.sr_readout_optimizer.step()
        self._logger.store(stats)

    def _update_phi_reward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        reward: torch.Tensor,
        cost: torch.Tensor,
    ) -> None:
        r"""Train ``phi`` so the immediate reward/cost really is linear in it.

        ``td_ridge`` factorizes the critic as :math:`Q(s,a) = \psi(s,a)^T w` and solves ``w`` by
        ridge regression of the *immediate* reward onto the *immediate* feature, so the whole
        construction rests on the successor-feature premise

        .. math:: r(s, a) \approx \phi(s, a)^T w_r .

        Nothing in the stock implementation makes that true. Under ``phi_source: 'trunk'``
        ``phi_head`` receives no gradient from any loss (the value losses and the ``psi`` TD loss
        all read out through ``psi``, never through ``phi``), and under the frozen sources
        ``phi`` is random by construction. Measured on SACLag/SafetyPointGoal1-v0 the premise
        fails badly: the ridge's own *training* :math:`R^2` against the immediate reward is 0.13,
        and ``phi``'s effective rank is 1.5 of its 64 dimensions.

        That matters more than an ordinary critic approximation error would, because the residual
        is not read out once -- the SR identity integrates it over the horizon. Writing
        :math:`\epsilon = r - \phi^T w_r`,

        .. math::
            \psi^T w_r = \mathbb{E}\Big[\sum_t \gamma^t \phi_t^T w_r\Big]
                       = Q^\pi - \mathbb{E}\Big[\sum_t \gamma^t \epsilon_t\Big],

        so whatever part of the residual correlates with the policy's own trajectories is
        amplified by up to :math:`1/(1-\gamma)`, which is 100 at the default ``gamma: 0.99``.

        This method closes the loop by descending the same residual in ``phi`` that
        :meth:`_ridge_update_successor_weights` has just minimized in ``w``. ``w`` is detached:
        it was solved in closed form moments earlier and is already optimal for the current
        ``phi``, so the two steps are block-coordinate descent on a single objective rather than
        two losses competing for the same parameters.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            act (torch.Tensor): The ``action`` sampled from buffer.
            reward (torch.Tensor): The ``reward`` sampled from buffer.
            cost (torch.Tensor): The ``cost`` sampled from buffer.
        """
        trunk = self._actor_critic.sr_trunk
        phi = trunk.phi(obs, act)

        def fraction_unexplained(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # Plain MSE would make this loss unable to compete for the shared trunk. The
            # per-step reward on PointGoal1 has std 0.0077, so its squared error -- and every
            # gradient drawn from it -- lands around 1e-4, while the psi TD loss above is built
            # on a unit-norm phi and is O(1): four orders of magnitude louder. Dividing by the
            # target's own variance turns each term into 1 - R^2, which is scale-free, directly
            # interpretable, and comparable between the reward and cost streams even though
            # their units are nothing alike.
            return ((pred - target) ** 2).mean() / target.var().clamp_min(1e-12)

        loss = fraction_unexplained(phi @ trunk.w_r.detach(), reward)
        if self._cfgs.algo_cfgs.use_cost:
            loss = loss + fraction_unexplained(phi @ trunk.w_c.detach(), cost)
        loss = loss * float(self._cfgs.model_cfgs.sr_cfgs.get('phi_loss_coef', 1.0))

        self._actor_critic.sr_optimizer.zero_grad()
        loss.backward()
        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.sr_trunk.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.sr_optimizer.step()

        self._logger.store({'Loss/Loss_phi': loss.item()})

    def _update_successor_features(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> None:
        r"""Update the ``td_ridge`` successor-representation trunk on a replay minibatch.

        Trains every ``psi`` head to satisfy the successor-representation Bellman recursion

        .. math::

            \psi_i(s, a) \approx \phi(s, a)
                + \gamma_{sr} (1 - d) \, \bar\psi_i(s', a'),\quad a' \sim \pi(\cdot|s')

        via MSE, summed over heads exactly as SAC sums the MSE over its twin reward critics.

        This is where the port necessarily departs from the on-policy version, which regresses
        ``psi`` onto ``target_sr`` -- a discounted lambda-return over the ``phi`` stream, built by
        the buffer from complete on-policy trajectories. A replay sample has no trajectory
        structure to build a lambda-return from, so the target is the one-step bootstrap above,
        which is the same substitution the reward and cost critics themselves make when going
        from on-policy (GAE targets) to off-policy (one-step Bellman targets). Consequently
        ``sr_cfgs.lam_sr`` has no meaning here and is not read.

        The immediate ``phi`` term comes from the *live* trunk (detached), matching the
        on-policy convention where ``phi`` was computed by the live network at collection time
        and is the same ``phi`` the ridge solve above regresses against; only the bootstrap term
        is taken from the target trunk.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            act (torch.Tensor): The ``action`` sampled from buffer.
            done (torch.Tensor): The ``terminated`` sampled from buffer.
            next_obs (torch.Tensor): The ``next observation`` sampled from buffer.
        """
        gamma_sr = self._cfgs.model_cfgs.sr_cfgs.get('gamma_sr', None)
        if gamma_sr is None:
            gamma_sr = self._cfgs.algo_cfgs.gamma

        with torch.no_grad():
            phi, _ = self._actor_critic.sr_features(obs, act)
            next_act = self._actor_critic.actor.predict(next_obs, deterministic=False)
            next_psi = self._actor_critic.target_sr_trunk.psi(next_obs, next_act)
            not_done = (1 - done).unsqueeze(-1)
            target_psi = [phi + gamma_sr * not_done * next_psi_i for next_psi_i in next_psi]

        psi = self._actor_critic.sr_trunk.psi(obs, act)
        loss = torch.stack(
            [nn.functional.mse_loss(psi_i, target_i) for psi_i, target_i in zip(psi, target_psi)],
        ).sum()

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.sr_trunk.parameters():
                if not param.requires_grad:
                    # frozen phi network (sr_cfgs.phi_source); a no-op otherwise
                    continue
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coeff

        self._actor_critic.sr_optimizer.zero_grad()
        loss.backward()

        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.sr_trunk.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.sr_optimizer.step()

        self._logger.store({'Loss/Loss_sr': loss.mean().item()})

    def _update_reward_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> None:
        """Update reward critic.

        - Get the TD loss of reward critic.
        - Update critic network by loss.
        - Log useful information.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            action (torch.Tensor): The ``action`` sampled from buffer.
            reward (torch.Tensor): The ``reward`` sampled from buffer.
            done (torch.Tensor): The ``terminated`` sampled from buffer.
            next_obs (torch.Tensor): The ``next observation`` sampled from buffer.
        """
        with torch.no_grad():
            next_action = self._actor_critic.actor.predict(next_obs, deterministic=True)
            next_q_value_r = self._actor_critic.target_reward_critic(next_obs, next_action)[0]
            target_q_value_r = reward + self._cfgs.algo_cfgs.gamma * (1 - done) * next_q_value_r
        q_value_r = self._actor_critic.reward_critic(obs, action)[0]
        loss = nn.functional.mse_loss(q_value_r, target_q_value_r)

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.reward_critic.parameters():
                if not param.requires_grad:
                    # frozen phi network (sr_cfgs.phi_source); a no-op otherwise
                    continue
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coeff
        self._logger.store(
            {
                'Loss/Loss_reward_critic': loss.mean().item(),
                'Value/reward_critic': q_value_r.mean().item(),
            },
        )
        self._actor_critic.reward_critic_optimizer.zero_grad()
        loss.backward()

        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.reward_critic.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.reward_critic_optimizer.step()

    def _aggregate_cost_q(self, values: list[torch.Tensor]) -> torch.Tensor:
        """Combine the cost critic's ensemble members into one conservative estimate.

        Mirrors what SAC already does on the reward side, in the opposite direction. There
        the twins are combined with ``min``, so a reward the members disagree about is
        treated as the lower of their estimates. Cost is the same argument reflected: the
        conservative reading of a disputed cost is the *higher* one, because a cost critic
        that reads low feeds the Lagrange multiplier a violation smaller than the real one,
        and the constraint is under-enforced without anything in the loss noticing.

        ``cost_ensemble_method`` selects the rule ('none', 'cdq', 'gpl', 'top'); the shared
        aggregator applies the cost-side direction for each. With one member, or 'none',
        this is the first member and the behaviour is exactly what it was.

        Args:
            values (list of torch.Tensor): Per-member ``(B,)`` predictions, as the critic
                returns them.

        Returns:
            The aggregated ``(B,)`` cost estimate.
        """
        method = str(getattr(self._cfgs.algo_cfgs, 'cost_ensemble_method', 'none'))
        if method == 'none' or len(values) == 1:
            return values[0]
        beta = float(getattr(self._cfgs.algo_cfgs, 'cost_ensemble_beta', 1.0))
        return aggregate_critic_ensemble(torch.stack(values, dim=0), method, 'c', beta)

    def _update_cost_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        cost: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> None:
        """Update cost critic.

        - Get the TD loss of cost critic.
        - Update critic network by loss.
        - Log useful information.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            action (torch.Tensor): The ``action`` sampled from buffer.
            cost (torch.Tensor): The ``cost`` sampled from buffer.
            done (torch.Tensor): The ``terminated`` sampled from buffer.
            next_obs (torch.Tensor): The ``next observation`` sampled from buffer.
        """
        with torch.no_grad():
            next_action = self._actor_critic.actor.predict(next_obs, deterministic=True)
            next_q_value_c = self._aggregate_cost_q(
                self._actor_critic.target_cost_critic(next_obs, next_action),
            )
            target_q_value_c = cost + self._cfgs.algo_cfgs.gamma * (1 - done) * next_q_value_c
        q_values_c = self._actor_critic.cost_critic(obs, action)
        # Every member is regressed onto the same target, exactly as SAC trains its reward
        # twins: summed, not averaged, so each member's gradient is unchanged by how many
        # members there are.
        loss = sum(nn.functional.mse_loss(q, target_q_value_c) for q in q_values_c)
        q_value_c = self._aggregate_cost_q(q_values_c)

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.cost_critic.parameters():
                if not param.requires_grad:
                    # frozen phi network (sr_cfgs.phi_source); a no-op otherwise
                    continue
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coeff

        self._actor_critic.cost_critic_optimizer.zero_grad()
        loss.backward()

        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.cost_critic.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.cost_critic_optimizer.step()

        self._logger.store(
            {
                'Loss/Loss_cost_critic': loss.mean().item(),
                'Value/cost_critic': q_value_c.mean().item(),
            },
        )

    def _update_actor(  # pylint: disable=too-many-arguments
        self,
        obs: torch.Tensor,
    ) -> None:
        """Update actor.

        - Get the loss of actor.
        - Update actor by loss.
        - Log useful information.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
        """
        loss = self._loss_pi(obs)
        self._actor_critic.actor_optimizer.zero_grad()
        loss.backward()
        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.actor.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.actor_optimizer.step()
        self._logger.store(
            {
                'Loss/Loss_pi': loss.mean().item(),
            },
        )

    def _loss_pi(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        r"""Computing ``pi/actor`` loss.

        The loss function in DDPG is defined as:

        .. math::

            L = -Q^V (s, \pi (s))

        where :math:`Q^V` is the reward critic network, and :math:`\pi` is the policy network.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.

        Returns:
            The loss of pi/actor.
        """
        action = self._actor_critic.actor.predict(obs, deterministic=True)
        return -self._actor_critic.reward_critic(obs, action)[0].mean()

    def _log_when_not_update(self) -> None:
        """Log default value when not update."""
        self._logger.store(
            {
                'Loss/Loss_reward_critic': 0.0,
                'Loss/Loss_pi': 0.0,
                'Value/reward_critic': 0.0,
            },
        )
        if self._cfgs.algo_cfgs.use_cost:
            self._logger.store(
                {
                    'Loss/Loss_cost_critic': 0.0,
                    'Value/cost_critic': 0.0,
                },
            )
        if self._sr_td_ridge:
            self._logger.store(
                {
                    'Loss/Loss_sr': 0.0,
                    'Misc/RidgeResidualReward': 0.0,
                    'Misc/RidgeResidualCost': 0.0,
                    'Misc/WrNorm': 0.0,
                    'Misc/WcNorm': 0.0,
                    'Misc/GramCond': 0.0,
                    'Misc/GramCondCost': 0.0,
                    'Misc/PhiEffRank': 0.0,
                    **(
                        {'Loss/Loss_phi': 0.0} if self._sr_phi_objective != 'none' else {}
                    ),
                },
            )
