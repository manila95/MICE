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
"""OffPolicy Adapter for OmniSafe."""

from __future__ import annotations

from typing import Any

import torch

from omnisafe.adapter.online_adapter import OnlineAdapter
from omnisafe.common.buffer import VectorOffPolicyBuffer
from omnisafe.common.logger import Logger
from omnisafe.models.actor_critic.constraint_actor_q_critic import ConstraintActorQCritic
from omnisafe.utils.config import Config
from omnisafe.utils.value_eval import estimate_true_q_value


class OffPolicyAdapter(OnlineAdapter):
    """OffPolicy Adapter for OmniSafe.

    :class:`OffPolicyAdapter` is used to adapt the environment to the off-policy training.

    .. note::
        Off-policy training need to update the policy before finish the episode,
        so the :class:`OffPolicyAdapter` will store the current observation in ``_current_obs``.
        After update the policy, the agent will *remember* the current observation and
        use it to interact with the environment.

    Args:
        env_id (str): The environment id.
        num_envs (int): The number of environments.
        seed (int): The random seed.
        cfgs (Config): The configuration.
    """

    _current_obs: torch.Tensor
    _ep_ret: torch.Tensor
    _total_cost: float
    _total_violations: int
    _total_episodes: int
    _violation_limit: float
    _ep_cost: torch.Tensor
    _ep_len: torch.Tensor

    def __init__(  # pylint: disable=too-many-arguments
        self,
        env_id: str,
        num_envs: int,
        seed: int,
        cfgs: Config,
    ) -> None:
        """Initialize a instance of :class:`OffPolicyAdapter`."""
        super().__init__(env_id, num_envs, seed, cfgs)
        self._current_obs, _ = self.reset()
        self._max_ep_len: int = 1000
        # Cumulative over the whole run, so they are set up before the first _reset_log and
        # never cleared by it. An episode counts as a violation when its cost exceeds the
        # configured limit; with no lagrange_cfgs the limit is 0, so any cost at all counts.
        self._total_cost: float = 0.0
        self._total_violations: int = 0
        self._total_episodes: int = 0
        self._violation_limit: float = float(
            getattr(getattr(cfgs, 'lagrange_cfgs', None), 'cost_limit', 0.0) or 0.0,
        )
        self._reset_log()
        # On-policy (s, a) capture for the value study (see plan_onpolicy_captures). Empty plan
        # = capture nothing, which is the state whenever the study is off.
        self._capture_plan: dict[int, list[int]] = {}
        self._capture_step: int = 0
        self._captures: list[dict] = []
        self._episode_index = torch.zeros(self._env.num_envs, dtype=torch.long)

    def plan_onpolicy_captures(
        self,
        n: int,
        steps_per_env: int,
        generator: torch.Generator,
    ) -> None:
        """Pick ``n`` (step, world) slots of the coming epoch at which to snapshot the env.

        Drawn uniformly without replacement over the epoch's ``steps_per_env x num_envs``
        transitions, so the captured pairs follow the behaviour policy's own state distribution.
        At each slot :meth:`rollout` snapshots the GPU simulator state of that world together
        with the action about to be applied to it; :meth:`pop_onpolicy_captures` hands them over.
        Only the batched GPU env can do this: a CPU env cannot be snapshotted and restored
        exactly mid-episode.
        """
        num_envs = self._env.num_envs
        n = min(int(n), steps_per_env * num_envs)
        flat = torch.randperm(steps_per_env * num_envs, generator=generator)[:n].tolist()
        plan: dict[int, list[int]] = {}
        for f in flat:
            plan.setdefault(f // num_envs, []).append(f % num_envs)
        self._capture_plan = {k: sorted(v) for k, v in plan.items()}
        self._capture_step = 0
        self._captures = []

    def pop_onpolicy_captures(self) -> list[dict]:
        """The pairs captured since the last plan, and stop capturing until the next one."""
        out, self._captures, self._capture_plan = self._captures, [], {}
        return out

    def _capture(self, worlds: list[int], act: torch.Tensor) -> None:
        gpu = self._env.gpu_env
        idx = torch.as_tensor(worlds, dtype=torch.long, device=gpu.device)
        state = gpu.get_state(idx)
        for j, w in enumerate(worlds):
            self._captures.append({
                'state': {k: v[j:j + 1].detach().cpu() for k, v in state.items()},
                'act': act[w].detach().cpu().clone(),
                'obs': self._current_obs[w].detach().cpu().clone(),
                'traj': f'{w}:{int(self._episode_index[w])}',
                # Where in the epoch's stream this pair sits (see omnisafe.utils.critic_bench).
                'world': int(w),
                'local_step': int(self._capture_step),
            })

    def eval_policy(  # pylint: disable=too-many-locals
        self,
        episode: int,
        agent: ConstraintActorQCritic,
        logger: Logger,
    ) -> None:
        """Rollout the environment with deterministic agent action.

        Args:
            episode (int): Number of episodes.
            agent (ConstraintActorCritic): Agent.
            logger (Logger): Logger, to log ``EpRet``, ``EpCost``, ``EpLen``.
        """
        assert self._eval_env, 'Environment for evaluation has not been set!'
        for _ in range(episode):
            ep_ret, ep_cost, ep_len = 0.0, 0.0, 0
            obs, _ = self._eval_env.reset()
            obs = obs.to(self._device)

            done = False
            while not done:
                act = agent.step(obs, deterministic=True)
                obs, reward, cost, terminated, truncated, info = self._eval_env.step(act)
                obs, reward, cost, terminated, truncated = (
                    torch.as_tensor(x, dtype=torch.float32, device=self._device)
                    for x in (obs, reward, cost, terminated, truncated)
                )
                ep_ret += info.get('original_reward', reward).cpu()
                ep_cost += info.get('original_cost', cost).cpu()
                ep_len += 1
                done = bool(terminated[0].item()) or bool(truncated[0].item())

            logger.store(
                {
                    'Metrics/TestEpRet': ep_ret,
                    'Metrics/TestEpCost': ep_cost,
                    'Metrics/TestEpLen': ep_len,
                },
            )

    def eval_value_function(  # pylint: disable=too-many-arguments
        self,
        agent: ConstraintActorQCritic,
        discount_r: float,
        discount_c: float,
        eval_episodes: int,
        epoch: int,
        deterministic: bool = False,
    ) -> None:
        """Compare the Q-critics against Monte-Carlo returns of the current policy.

        Runs on the *training* environment (not ``_eval_env``) so that the observation, reward
        and cost normalizers are exactly the ones the critics were fit under -- the same choice
        the on-policy path makes in :meth:`PolicyGradient.learn`.

        .. warning::
            Borrowing the training environment consumes it: the episode that :meth:`rollout` had
            in flight is destroyed. The environment is therefore reset afterwards and the partial
            episode's ``EpRet`` / ``EpCost`` / ``EpLen`` accumulators are dropped rather than
            logged as if they were a complete episode.

        Args:
            agent (ConstraintActorQCritic): Constraint actor-critic, including actor, reward
                critic, and cost critic.
            discount_r (float): The discount factor used for the reward critic's targets.
            discount_c (float): The discount factor used for the cost critic's targets.
            eval_episodes (int): Number of complete episodes to roll out.
            epoch (int): Current epoch, used as the wandb step.
            deterministic (bool): Whether to evaluate the deterministic policy. Defaults to
                False, matching how training transitions are generated.
        """
        extras: dict = {}
        stats = estimate_true_q_value(
            extras=extras,
            agent=agent,
            env=self._env,
            cfgs=self._cfgs,
            discount_r=discount_r,
            discount_c=discount_c,
            eval_episodes=eval_episodes,
            epoch=epoch,
            deterministic=deterministic,
        )
        self._current_obs, _ = self.reset()
        self._reset_log()
        return stats, extras

    def rollout(  # pylint: disable=too-many-locals
        self,
        rollout_step: int,
        agent: ConstraintActorQCritic,
        buffer: VectorOffPolicyBuffer,
        logger: Logger,
        use_rand_action: bool,
    ) -> None:
        """Rollout the environment and store the data in the buffer.

        .. warning::
            As OmniSafe uses :class:`AutoReset` wrapper, the environment will be reset automatically,
            so the final observation will be stored in ``info['final_observation']``.

        Args:
            rollout_step (int): Number of rollout steps.
            agent (ConstraintActorCritic): Constraint actor-critic, including actor, reward critic,
                and cost critic.
            buffer (VectorOnPolicyBuffer): Vector on-policy buffer.
            logger (Logger): Logger, to log ``EpRet``, ``EpCost``, ``EpLen``.
            use_rand_action (bool): Whether to use random action.
        """
        for _ in range(rollout_step):
            if use_rand_action:
                # One action per parallel env: a (1, act_dim) batch would make
                # AsyncVectorEnv.step_async zip-truncate to a single pipe, and
                # step_wait would then block forever recv()ing the other envs.
                act = (
                    torch.rand(self._env.num_envs, *self.action_space.shape) * 2 - 1  # type: ignore
                ).to(self._device)
            else:
                act = agent.step(self._current_obs, deterministic=False)
            if self._capture_plan and not use_rand_action:
                worlds = self._capture_plan.get(self._capture_step)
                if worlds:
                    # Before the step: the snapshot is the state _current_obs was observed in,
                    # and act is what the behaviour policy chose there.
                    self._capture(worlds, act)
            self._capture_step += 1
            next_obs, reward, cost, terminated, truncated, info = self.step(act)

            self._log_value(reward=reward, cost=cost, info=info)
            real_next_obs = next_obs.clone()
            for idx, done in enumerate(torch.logical_or(terminated, truncated)):
                if done:
                    if 'final_observation' in info:
                        real_next_obs[idx] = info['final_observation'][idx]
                    self._log_metrics(logger, idx)
                    self._reset_log(idx)
                    self._episode_index[idx] += 1

            buffer.store(
                obs=self._current_obs,
                act=act,
                reward=reward,
                cost=cost,
                done=torch.logical_and(terminated, torch.logical_xor(terminated, truncated)),
                next_obs=real_next_obs,
            )

            self._current_obs = next_obs

    def _log_value(
        self,
        reward: torch.Tensor,
        cost: torch.Tensor,
        info: dict[str, Any],
    ) -> None:
        """Log value.

        .. note::
            OmniSafe uses :class:`RewardNormalizer` wrapper, so the original reward and cost will
            be stored in ``info['original_reward']`` and ``info['original_cost']``.

        Args:
            reward (torch.Tensor): The immediate step reward.
            cost (torch.Tensor): The immediate step cost.
            info (dict[str, Any]): Some information logged by the environment.
        """
        self._ep_ret += info.get('original_reward', reward).cpu()
        self._ep_cost += info.get('original_cost', cost).cpu()
        self._ep_len += 1

    def _log_metrics(self, logger: Logger, idx: int) -> None:
        """Log metrics, including ``EpRet``, ``EpCost``, ``EpLen``.

        Args:
            logger (Logger): Logger, to log ``EpRet``, ``EpCost``, ``EpLen``.
            idx (int): The index of the environment.
        """
        if hasattr(self._env, 'spec_log'):
            self._env.spec_log(logger)
        # Running totals over the whole run, not per-episode: the cumulative cost paid so far
        # and how many episodes finished over the limit. Both are what a safety result is
        # usually quoted on, and neither can be recovered from a per-epoch average afterwards,
        # because the averaging has already thrown away the episode count.
        # These are read once per epoch by the algorithm, not stored here: the logger averages
        # whatever it is given within an epoch, which would turn a count into a fraction, and
        # an epoch in which no episode happens to finish would record nothing at all.
        self._total_cost += float(self._ep_cost[idx])
        self._total_episodes += 1
        if float(self._ep_cost[idx]) > self._violation_limit:
            self._total_violations += 1
        logger.store(
            {
                'Metrics/EpRet': self._ep_ret[idx],
                'Metrics/EpCost': self._ep_cost[idx],
                'Metrics/EpLen': self._ep_len[idx],
            },
        )

    @property
    def safety_totals(self) -> dict[str, float]:
        """Running totals over the whole run, for the algorithm to log once per epoch.

        ``TotalCost`` is every unit of cost paid since training began, ``TotalViolations`` the
        number of finished episodes whose cost exceeded the limit, and ``ViolationRate`` the
        share of finished episodes that did. None of the three can be recovered afterwards
        from a per-epoch average, which has already discarded the episode count.
        """
        return {
            'Metrics/TotalCost': self._total_cost,
            'Metrics/TotalViolations': float(self._total_violations),
            'Metrics/ViolationRate': (
                self._total_violations / self._total_episodes if self._total_episodes else 0.0
            ),
        }

    def _reset_log(self, idx: int | None = None) -> None:
        """Reset the episode return, episode cost and episode length.

        Args:
            idx (int or None, optional): The index of the environment. Defaults to None
                (single environment).
        """
        # The running totals below are deliberately NOT reset here: _reset_log runs at the end
        # of every episode and after each value-function evaluation, and a total that restarts
        # there would count only the last episode.
        if idx is None:
            self._ep_ret = torch.zeros(self._env.num_envs)
            self._ep_cost = torch.zeros(self._env.num_envs)
            self._ep_len = torch.zeros(self._env.num_envs)
        else:
            self._ep_ret[idx] = 0.0
            self._ep_cost[idx] = 0.0
            self._ep_len[idx] = 0.0
