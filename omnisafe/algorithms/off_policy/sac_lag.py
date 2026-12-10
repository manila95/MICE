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
"""Implementation of the Lagrangian version of Soft Actor-Critic algorithm."""


from __future__ import annotations

from typing import Callable

import torch

from omnisafe.algorithms import registry
from omnisafe.algorithms.off_policy.sac import SAC
from omnisafe.common.lagrange import Lagrange
from omnisafe.utils.cox_exploration import cox_mean_shift
from omnisafe.utils.quantile import cvar_head


def discounted_limit_scale(gamma: float, horizon: int) -> float:
    """Factor turning an episode cost limit into a limit on the discounted cost value.

    An episode that spends its budget ``d`` evenly over ``T`` steps pays ``d / T`` per step, and
    the discounted value of that stream is ``(d / T) * (1 - gamma^T) / (1 - gamma)``. The factor
    is everything but ``d``. With ``gamma = 0.99`` and ``T = 1000`` it is about 0.1, so a limit
    of 25 becomes about 2.5 on the critic.

    The even-spending assumption is the approximation: a policy that pays its cost late in the
    episode has a smaller discounted value than one that pays the same total early.

    Args:
        gamma (float): Discount factor.
        horizon (int): Episode length ``T``.

    Returns:
        The scale ``(1 - gamma^T) / (T * (1 - gamma))``, or 1 when ``gamma`` is 1.
    """
    if gamma >= 1.0:
        return 1.0
    return (1.0 - gamma**horizon) / (horizon * (1.0 - gamma))


@registry.register
# pylint: disable-next=too-many-instance-attributes, too-few-public-methods
class SACLag(SAC):
    """The Lagrangian version of Soft Actor-Critic (SAC) algorithm.

    References:
        - Title: Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor
        - Authors: Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, Sergey Levine.
        - URL: `SAC <https://arxiv.org/abs/1801.01290>`_
    """

    def _init(self) -> None:
        """The initialization of the algorithm.

        Here we additionally initialize the Lagrange multiplier.
        """
        super()._init()
        self._lagrange: Lagrange = Lagrange(**self._cfgs.lagrange_cfgs)
        self._init_constraint_options()

    def _init_constraint_options(self) -> None:
        """Read the switches that turn SACLag, one step at a time, into CAL and COX-Q.

        Every switch is off by default, and with all of them off this class is the SACLag it
        always was. They compose, so each intermediate combination is a runnable algorithm:

        ==========================  ==========================================================
        Switch                      What it adds
        ==========================  ==========================================================
        ``cost_ensemble_method``    how the cost ensemble is read out (``ucb`` is CAL's)
        ``cost_target_mode``        ``per_member`` keeps the ensemble members independent
        ``lambda_source``           ``critic`` drives the multiplier from the cost critic
        ``alm_coef``                CAL's augmented-Lagrangian term
        ``*_critic_type``           ``quantile`` critics, with ``tqc_drop_*`` truncation
        ``cost_cvar_alpha``         a CVaR read-out of the cost quantiles
        ``cox_exploration``         COX-Q's optimistic exploration policy
        ==========================  ==========================================================

        CAL is the first four; COX-Q is all seven. See ``experiments/offpolicy_presets.py``.
        """
        cfgs = self._cfgs.algo_cfgs
        self._lambda_source: str = str(getattr(cfgs, 'lambda_source', 'episode_cost'))
        if self._lambda_source not in ('episode_cost', 'critic'):
            raise ValueError(
                f'Unknown algo_cfgs.lambda_source "{self._lambda_source}"; '
                'expected "episode_cost" or "critic".',
            )
        self._alm_coef: float = float(getattr(cfgs, 'alm_coef', 0.0))
        self._normalize_actor_loss: bool = bool(getattr(cfgs, 'actor_loss_normalize', True))
        self._cox: bool = bool(getattr(cfgs, 'cox_exploration', False))

        if self._alm_coef < 0.0:
            raise ValueError(f'algo_cfgs.alm_coef must be >= 0, got {self._alm_coef}.')
        self._uses_critic_level: bool = (
            self._lambda_source == 'critic' or self._alm_coef > 0.0 or self._cox
        )
        if self._uses_critic_level and cfgs.cost_normalize:
            # All three compare the cost critic's value with the cost limit. A critic trained
            # on normalized costs is in different units from the limit, and nothing would
            # flag it: the comparison would simply be wrong by the normalizer's scale.
            raise ValueError(
                'algo_cfgs.lambda_source "critic", alm_coef > 0 and cox_exploration all compare '
                'the cost critic with the cost limit, which needs the critic in raw cost units. '
                'Set algo_cfgs.cost_normalize: False.',
            )

        # The undiscounted episode limit d, expressed as a limit on the discounted cost value:
        # d * (1 - gamma^T) / (T * (1 - gamma)). This assumes cost accrues at an even rate over
        # the episode, which is the convention CVPO, CAL and COX-Q all use.
        horizon = getattr(cfgs, 'cost_limit_horizon', None) or self._env.max_episode_steps
        self._cost_limit_scale: float = discounted_limit_scale(float(cfgs.gamma), int(horizon))

        # Diagnostics, refreshed whenever the actor is updated.
        self._critic_cost_estimate: float = 0.0
        self._lambda_effective: float = self._lagrange.lagrangian_multiplier.item()

        if self._cox:
            self._cox_beta_reward: float = float(getattr(cfgs, 'cox_beta_reward', 3.0))
            self._cox_beta_cost: float = float(getattr(cfgs, 'cox_beta_cost', 3.0))
            self._cox_step_max: float = float(getattr(cfgs, 'cox_step_max', 6.0))
            self._cox_step_min: float = float(getattr(cfgs, 'cox_step_min', 0.05))
            # The trust-region size is itself adapted, down when data collection is costing
            # more than the limit and up when it is costing less; see _update_cox_step.
            self._cox_step: torch.nn.Parameter = torch.nn.Parameter(
                torch.as_tensor(self._cox_step_max, device=self._device),
            )
            self._cox_step_optimizer = torch.optim.Adam(
                [self._cox_step],
                lr=float(getattr(cfgs, 'cox_step_lr', 1e-4)),
            )
            recent_episodes = float(getattr(cfgs, 'cox_recent_episodes', 3.0))
            self._env.set_recent_cost_window(
                max(1, round(recent_episodes * self._env.max_episode_steps)),
            )
            self._cox_shift_norm: float = 0.0

    @property
    def _cost_limit_q(self) -> float:
        """The cost limit in the cost critic's units: the episode limit, discounted."""
        return self._lagrange.cost_limit * self._cost_limit_scale

    def _init_log(self) -> None:
        """Log the SACLag specific information.

        +----------------------------+--------------------------+
        | Things to log              | Description              |
        +============================+==========================+
        | Metrics/LagrangeMultiplier | The Lagrange multiplier. |
        +----------------------------+--------------------------+
        """
        super()._init_log()
        self._logger.register_key('Metrics/LagrangeMultiplier')
        for key in self._constraint_log_keys():
            self._logger.register_key(key)

    def _constraint_log_keys(self) -> list[str]:
        """The extra diagnostics, registered only for the switches that are on.

        ``Read from the config directly, so it does not depend on what ``_init`` has set up.
        """
        cfgs = self._cfgs.algo_cfgs
        keys: list[str] = []
        if (
            str(getattr(cfgs, 'lambda_source', 'episode_cost')) == 'critic'
            or float(getattr(cfgs, 'alm_coef', 0.0)) > 0.0
        ):
            # The cost critic's value at the actions the batch took, the limit it is compared
            # with, and the multiplier the actor actually used (after the ALM rectification).
            keys += [
                'Value/cost_critic_taken',
                'Metrics/CostLimitQ',
                'Metrics/LagrangeEffective',
            ]
        if bool(getattr(cfgs, 'cox_exploration', False)):
            keys += ['Misc/CoxStep', 'Misc/CoxShiftNorm']
        return keys

    def _store_constraint_logs(self) -> None:
        """Store the current value of every key :meth:`_constraint_log_keys` registered."""
        values = {
            'Value/cost_critic_taken': self._critic_cost_estimate,
            'Metrics/CostLimitQ': self._cost_limit_q,
            'Metrics/LagrangeEffective': self._lambda_effective,
        }
        if self._cox:
            values['Misc/CoxStep'] = self._cox_step.item()
            values['Misc/CoxShiftNorm'] = self._cox_shift_norm
        self._logger.store({key: values[key] for key in self._constraint_log_keys()})

    def _anneal_cost_limit(self) -> None:
        """Tighten the cost limit over training instead of ramping the multiplier.

        Driving lambda up is a blunt way to buy safety: the multiplier scales the whole
        cost term at once, and past roughly 0.5 on SafetyPointGoal1-v0 the policy stops
        moving rather than learning to move safely. The multiplier is also only able to
        *fall* once cost is under the limit, so a limit the policy cannot yet meet makes
        lambda grow without bound.

        Annealing the limit inverts that. The run starts with a limit the policy can
        actually satisfy, so lambda stays small and reward forms; the limit then tightens
        toward its target, keeping the constraint live but never far out of reach, so
        lambda tracks it instead of ramping. ``cost_limit_start`` is where it begins and
        ``cost_limit_anneal_epochs`` how long it takes to reach the configured
        ``cost_limit``; leaving ``cost_limit_start`` unset keeps the limit fixed.
        """
        cfgs = self._cfgs.algo_cfgs
        start = getattr(cfgs, 'cost_limit_start', 0.0)
        span = getattr(cfgs, 'cost_limit_anneal_epochs', 0)
        if start <= 0.0 or span <= 0:
            return
        target = self._cfgs.lagrange_cfgs.cost_limit
        frac = min(1.0, self._epoch / span)
        self._lagrange.cost_limit = start + frac * (target - start)

    def _lambda_signal(self, Jc: float) -> float | None:
        """The cost estimate the multiplier is actually driven by.

        ``update_cycle: 1`` means this runs once per environment *step*, so the multiplier
        integrates 2000 times per epoch against a ``Metrics/EpCost`` that only refreshes when
        episodes finish -- on a 1000-step task that is a two-episode average. The multiplier
        therefore chases sampling noise and keeps accumulating right up to the moment cost
        crosses the limit, overshooting by the time it gets there.

        Two knobs, both no-ops at their defaults:

        ``lambda_update_every`` skips all but every n-th update, so the multiplier moves on a
        coarser clock (``n = steps_per_epoch`` makes it once per epoch). ``lambda_jc_ema``
        smooths ``Jc`` with an exponential moving average first, so the multiplier responds to
        the trend rather than to which two episodes happened to land in this window.

        Returns:
            The (possibly smoothed) cost estimate, or ``None`` when this call falls on a
            skipped tick. ``None`` means *do not step the optimizer at all*: feeding it the
            cost limit instead would zero the gradient but Adam would still move on stale
            momentum, which is a leaky integrator rather than a skip.
        """
        cfgs = self._cfgs.algo_cfgs
        ema = getattr(cfgs, 'lambda_jc_ema', 0.0)
        if ema > 0.0:
            prev = getattr(self, '_jc_ema', None)
            Jc = Jc if prev is None else ema * prev + (1.0 - ema) * Jc
            self._jc_ema = Jc

        every = getattr(cfgs, 'lambda_update_every', 1)
        if every > 1:
            self._lambda_tick = getattr(self, '_lambda_tick', 0) + 1
            if self._lambda_tick % every:
                return None
        return Jc

    def _update(self) -> None:
        """Update actor, critic, as we used in the :class:`PolicyGradient` algorithm.

        Additionally, we update the Lagrange multiplier parameter by calling the
        :meth:`update_lagrange_multiplier` method.
        """
        super()._update()
        self._anneal_cost_limit()
        if self._lambda_source == 'episode_cost':
            Jc = self._logger.get_stats('Metrics/EpCost')[0]
            if self._epoch > self._cfgs.algo_cfgs.warmup_epochs:
                signal = self._lambda_signal(Jc)
                if signal is not None:
                    self._lagrange.update_lagrange_multiplier(signal)
        # With lambda_source 'critic' the multiplier is stepped in _update_actor instead,
        # where the critic's estimate on the current batch is available.
        if self._cox:
            self._update_cox_step()
        self._logger.store(
            {
                'Metrics/LagrangeMultiplier': self._lagrange.lagrangian_multiplier.data.item(),
            },
        )
        self._store_constraint_logs()

    def _update_actor(self, obs: torch.Tensor) -> None:
        """Update the actor, then the multiplier if it is driven by the cost critic.

        With ``lambda_source: critic`` the multiplier follows the critic's own estimate of the
        cost value against the discounted limit, as in CAL and COX-Q, instead of the logged
        episode cost. The estimate is the one :meth:`_loss_pi` just computed on this batch, at
        the actions the batch took.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
        """
        super()._update_actor(obs)
        if self._lambda_source != 'critic':
            return
        if self._epoch > self._cfgs.algo_cfgs.warmup_epochs:
            signal = self._lambda_signal(self._critic_cost_estimate)
            if signal is not None:
                self._lagrange.update_lagrange_multiplier(signal, cost_limit=self._cost_limit_q)

    def _loss_pi(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        r"""Computing ``pi/actor`` loss.

        The loss function in SACLag is defined as:

        .. math::

            L = -Q^V (s, \pi (s)) + \lambda Q^C (s, \pi (s))

        where :math:`Q^V` is the min value of two reward critic networks outputs, :math:`Q^C` is the
        value of cost critic network, and :math:`\pi` is the policy network.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.

        Returns:
            The loss of pi/actor.
        """
        action = self._actor_critic.actor.predict(obs, deterministic=False)
        log_prob = self._actor_critic.actor.log_prob(action)
        loss_r = self._alpha * log_prob - self._reward_q_pi(obs, action)
        # The same read-out the multiplier and the exploration policy see: per-member
        # estimates (a CVaR head, for a quantile critic), then the ensemble aggregation.
        loss_q_c = self._cost_q(self._actor_critic.cost_critic, obs, action)

        lam = self._lagrange.lagrangian_multiplier.item()
        if self._lambda_source == 'critic' or self._alm_coef > 0.0:
            # The critic's value at the actions the batch actually took: the estimate of how
            # much cost the data-generating behaviour incurs, which is what CAL compares with
            # the limit both here and in the dual step.
            with torch.no_grad():
                self._critic_cost_estimate = (
                    self._cost_q(self._actor_critic.cost_critic, obs, self._batch_act)
                    .mean()
                    .item()
                )
        if self._alm_coef > 0.0:
            # Augmented Lagrangian (CAL, Alg. 1): on top of the slowly integrated multiplier,
            # a term proportional to the current violation. Under the limit it relaxes the
            # penalty, down to zero; over it, it adds to it. The clamp is what keeps the
            # effective multiplier non-negative.
            rect = min(self._alm_coef * (self._cost_limit_q - self._critic_cost_estimate), lam)
            lam -= rect
        self._lambda_effective = lam

        loss = (loss_r + lam * loss_q_c).mean()
        return loss / (1 + lam) if self._normalize_actor_loss else loss

    def _exploration_policy(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """COX exploration when it is switched on, otherwise the policy itself."""
        return self._cox_action if self._cox else None

    def _exploration_bounds(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three values COX differentiates: reward upper bound, cost lower bound, cost mean.

        The bounds are optimistic in both senses -- high reward, low cost -- and come from the
        spread *across ensemble members*, ``mean +/- beta * std``. For quantile critics the
        spread is taken per quantile and the result averaged over quantiles (reward) or over
        the CVaR head (cost), as in Eqs. 13-14 of the paper. With a single member the spread is
        zero and each bound is the member's own value.

        Args:
            obs (torch.Tensor): Observations.
            act (torch.Tensor): Actions, with gradient.

        Returns:
            ``(B,)`` reward upper bound, cost lower bound and cost mean.
        """

        def members(critic: torch.nn.Module) -> torch.Tensor:
            # (N, B, M) for a quantile critic, (N, B, 1) for a scalar one.
            if hasattr(critic, 'quantiles'):
                return torch.stack(critic.quantiles(obs, act), dim=0)
            return torch.stack(critic(obs, act), dim=0).unsqueeze(-1)

        def spread(values: torch.Tensor) -> torch.Tensor:
            return values.std(dim=0) if values.shape[0] > 1 else torch.zeros_like(values[0])

        reward = members(self._actor_critic.reward_critic)
        cost = members(self._actor_critic.cost_critic)
        reward_ub = (reward.mean(dim=0) + self._cox_beta_reward * spread(reward)).mean(dim=-1)
        cost_lb = cvar_head(
            cost.mean(dim=0) - self._cox_beta_cost * spread(cost),
            float(getattr(self._cfgs.algo_cfgs, 'cost_cvar_alpha', 1.0)),
        )
        cost_mean = cost.mean(dim=(0, -1))
        return reward_ub, cost_lb, cost_mean

    def _cox_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Sample an action from the COX exploration policy (COX-Q, Alg. 1).

        The exploration policy is the target policy with its mean shifted, in pre-tanh space,
        toward higher optimistic reward and lower optimistic cost; see
        :func:`omnisafe.utils.cox_exploration.cox_mean_shift` for how the direction and the
        step are chosen. Only data collection uses it: the critics and the actor are trained
        exactly as without it.

        Args:
            obs (torch.Tensor): The current observations, one row per parallel env.

        Returns:
            The actions to execute.
        """
        with torch.no_grad():
            dist = self._actor_critic.actor._distribution(obs)  # pylint: disable=protected-access
            mean, std = dist.mean, dist.stddev
        with torch.enable_grad():
            raw_mean = mean.clone().requires_grad_(True)
            reward_ub, cost_lb, cost_mean = self._exploration_bounds(obs, torch.tanh(raw_mean))
            # Rows are independent, so the gradient of the batch sum is the per-row gradient.
            g_r, g_c, g_m = (
                torch.autograd.grad(value.sum(), raw_mean, retain_graph=True)[0]
                for value in (reward_ub, cost_lb, cost_mean)
            )
        with torch.no_grad():
            shift = cox_mean_shift(
                g_r,
                g_c,
                g_m,
                cost_mean.detach(),
                std.pow(2),
                self._lambda_effective,
                self._cost_limit_q,
                self._cox_step.detach(),
            )
            self._cox_shift_norm = shift.norm(dim=-1).mean().item()
            return torch.tanh(torch.normal(mean + shift, std))

    def _update_cox_step(self) -> None:
        """Adapt the exploration trust region to what data collection is actually costing.

        The step shrinks while the recent behaviour cost is above the limit and grows while it
        is below, between ``cox_step_min`` and ``cox_step_max``. The behaviour cost is the mean
        per-step cost over the adapter's recent window, scaled to an episode so it is in the
        limit's units. Without this, exploration near a vanishing gradient degenerates into
        extra action noise at the full step length (Sec. 4.2 of the paper).
        """
        rate = self._env.recent_cost_rate
        if rate is None:
            return
        recent_episode_cost = rate * self._env.max_episode_steps
        self._cox_step_optimizer.zero_grad()
        (self._cox_step * (recent_episode_cost - self._lagrange.cost_limit)).backward()
        self._cox_step_optimizer.step()
        self._cox_step.data.clamp_(self._cox_step_min, self._cox_step_max)

    def _log_when_not_update(self) -> None:
        super()._log_when_not_update()
        self._logger.store(
            {
                'Metrics/LagrangeMultiplier': self._lagrange.lagrangian_multiplier.data.item(),
            },
        )
        self._store_constraint_logs()
