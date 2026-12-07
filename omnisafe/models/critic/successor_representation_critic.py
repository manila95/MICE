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
"""Successor-representation critic architectures shared by reward and cost value functions.

Two modes are provided, selected by ``model_cfgs.sr_cfgs.sr_mode``:

* ``shared_trunk``: a single feature trunk followed by two independent linear read-out heads
  (reward, cost). The whole network is trained end-to-end by the ordinary value-target MSE
  loss -- there is no dedicated successor-representation loss, so this mode reuses the stock
  training loop (:meth:`PolicyGradient._update_reward_critic` /
  :meth:`PolicyGradient._update_cost_critic`) completely unchanged.
* ``td_ridge``: a literal successor representation. A trunk produces a one-step feature
  ``phi(s)`` (l2-normalized linear read-out) and a successor feature ``psi(s)`` (MLP read-out)
  trained by TD to satisfy ``psi(s_t) ~= phi(s_t) + gamma * psi(s_{t+1})``. The reward/cost
  read-out weights ``w_r`` / ``w_c`` are solved in closed form by ridge regression of the
  one-step reward/cost onto ``phi`` once per update (see :meth:`ridge_update`) and are stored
  as buffers, not parameters.

Each mode comes in a state-only V-critic flavor for the on-policy algorithms and an
action-conditioned Q-critic flavor for the off-policy ones (DDPG/TD3/SAC and their Lagrangian
and PID variants). The Q flavors are the same architectures with ``cat([obs, act], -1)`` as
the trunk input, so ``phi(s, a)`` / ``psi(s, a)`` and the read-outs satisfy the standard
``forward(obs, act) -> [value, ...]`` :class:`Critic` contract:

+---------------+-----------------------------------------+---------------------------------------+
| Mode          | V flavor (on-policy)                    | Q flavor (off-policy)                 |
+===============+=========================================+=======================================+
| shared_trunk  | :class:`SuccessorRepresentationTrunk`   | :class:`QSuccessorRepresentationTrunk`|
|               | :class:`SuccessorRepresentationReadout` | :class:`SuccessorRepresentationQReadout`|
+---------------+-----------------------------------------+---------------------------------------+
| td_ridge      | :class:`TDRidgeSuccessorRepresentationTrunk` | :class:`TDRidgeSuccessorRepresentationQTrunk`|
|               | :class:`SuccessorRepresentationLinearReadout`| :class:`SuccessorRepresentationQLinearReadout`|
+---------------+-----------------------------------------+---------------------------------------+

Within ``td_ridge``, ``model_cfgs.sr_cfgs.phi_source`` selects where ``phi`` comes from:

* ``trunk``: ``phi = normalize(phi_head(trunk(s)))`` -- a linear read-out of the same trunk
  ``psi`` is read from. No loss is differentiable in ``phi``, so ``phi_head`` learns nothing, but
  ``phi(s)`` still drifts every update because the trunk beneath it is trained by the ``psi`` TD
  loss and the value losses. ``psi`` is therefore regressed onto a feature stream that moves
  during the very updates that are fitting it, and the ridge basis shifts under ``w_r`` / ``w_c``.
* ``random``: ``phi = normalize(W s + b)`` with ``W``, ``b`` frozen at initialization -- a fixed
  random projection, the classic successor-feature setting. Stationary, but note that an affine
  map cannot raise rank: ``phi``'s effective rank is capped at ``obs_dim + 1`` no matter how large
  ``sr_dim`` is (measured 18 of 64 on a 17-dim observation), and the ridge can only fit
  rewards/costs that are near-affine in the raw observation. Treat it as a lower-bound baseline
  rather than a competitive mode -- ``separate`` is the full-rank nonlinear version of the same
  stationarity idea.
* ``separate``: ``phi = normalize(MLP(s))``, its own network on the raw observation, frozen at
  initialization -- fixed *deep* random features. Stationary like ``random`` while recovering the
  nonlinearity, and its depth is set independently of the trunk, which ``trunk`` mode cannot do
  (there ``phi`` and ``psi`` are both single linear read-outs of one shared body, so they are
  forced to share depth). ``random`` and ``separate`` both accept ``phi_orthogonal_init=True`` to
  draw their first layer's rows as an orthogonal (rather than i.i.d. Gaussian) matrix, which
  reduces the variance of the resulting random projection and improves effective-rank utilization
  of ``sr_dim`` for the same ``obs_dim`` -- a near-zero-cost fix for the rank cap called out above,
  since ``phi``'s output is always re-normalized so only the projection's *directions* matter.
* ``rff``: ``phi = normalize(cos(W s + b))`` with ``W`` drawn from the spectral density of a
  Gaussian/RBF kernel of bandwidth ``phi_rff_bandwidth`` and ``b ~ Uniform(0, 2*pi)``, frozen at
  initialization -- Random Fourier Features. Unlike ``separate``'s untrained MLP, this basis
  approximates a *named, well-understood* kernel, so its capacity is one interpretable knob (the
  bandwidth) instead of an architecture search, and the ``cos`` nonlinearity escapes ``random``'s
  affine rank cap while staying shallower than ``separate``.
* ``ensemble``: concatenates several independent frozen sub-bases (each one of ``random``,
  ``separate``, or ``rff``, listed in ``phi_ensemble_sources``) into one ``sr_dim``-wide ``phi``,
  splitting ``sr_dim`` as evenly as possible across members. Trades a single arbitrary random draw
  for an average over several, and -- read per-member through :mod:`omnisafe.utils.sr_diagnostics`
  -- doubles as a diagnostic for which family actually carries the reward/cost signal.
* ``contrastive``: ``phi = normalize(MLP(s))``, architecturally identical to ``separate`` but
  *not* frozen -- trained by a time-contrastive InfoNCE loss (see
  :mod:`omnisafe.utils.contrastive` and :meth:`PolicyGradient._contrastive_update_phi`) that pulls
  together states visited close in time within an episode and pushes apart temporally-distant /
  other-episode ones. The only ``phi_source`` trained by a loss of its own rather than either
  drifting implicitly (``trunk``) or staying fixed (every other source); it gets a dedicated
  optimizer (``sr_phi_optimizer``) and is pretrained on the first epoch's rollout before that
  epoch's first ``psi`` TD update ever sees it. On-policy (V flavor) only -- the Q flavor below has
  no episode-boundary bookkeeping to sample temporal pairs from, so it raises
  :func:`build_frozen_phi`'s ``NotImplementedError`` for this value like any other unhandled one.
* ``laplacian``: ``phi = MLP(s)``, the same architecture again and also trained -- but by the
  Augmented Lagrangian Laplacian Objective (see :mod:`omnisafe.utils.laplacian` and
  :meth:`PolicyGradient._laplacian_update_phi`), which drives ``phi`` to the bottom ``sr_dim``
  eigenvectors of the transition graph's Laplacian. Where ``contrastive`` asks only that
  temporally-adjacent states be close, this asks for the property ``td_ridge`` actually depends
  on: by the variational characterization of the eigenvalue problem those eigenvectors are the
  ``sr_dim``-dimensional basis in which an arbitrary state signal is best approximated linearly,
  and the reward and cost read-outs are exactly two such linear approximations. Shares
  ``contrastive``'s pretrain-then-continually-adapt cadence, its dedicated ``sr_phi_optimizer``,
  and its on-policy-only restriction. Alone among the sources its output is *not* l2-normalized
  (the orthonormality constraint sets the scale instead, and satisfying it hands the ridge solve
  an ``N * I`` Gram matrix) -- see :class:`LaplacianPhiFeatures`.
* ``joint``: ``phi = MLP(s)``, the same architecture once more, trainable and unnormalized, but
  with **no objective of its own at all**. It is one factor of the bilinear successor-measure
  critic ``psi(s)^T phi(g)`` that ``model_cfgs.sr_cfgs.psi_objective='contrastive'`` fits (see
  :mod:`omnisafe.utils.clearning`), so it is trained by the same loss, the same optimizer and the
  same step as ``psi`` -- there is no ``phi``-then-``psi`` ordering to get wrong, and no TD target
  referring to a ``phi`` that has since moved. Selecting it is therefore only meaningful together
  with that ``psi_objective``, and the two are validated against each other at construction.

The one structural difference in the Q flavors is that ``td_ridge`` carries ``num_psi_heads``
independent ``psi`` heads over the shared trunk rather than one, so that the off-policy
twin-critic (clipped double-Q) machinery in SAC/TD3 has genuinely distinct estimates to take a
minimum over. ``phi`` stays single -- it defines the regression basis that ``w_r`` / ``w_c`` are
solved against, and is what makes the representation shared between reward and cost.

``model_cfgs.sr_cfgs.cost_only`` (``td_ridge`` only) opts out of that sharing on the reward side:
the constraint actor-critics (:class:`~omnisafe.models.actor_critic.constraint_actor_critic.ConstraintActorCritic`,
:class:`~omnisafe.models.actor_critic.constraint_actor_q_critic.ConstraintActorQCritic`) then
build ``reward_critic`` as an ordinary, independently-trained critic and give this module's
``TDRidge*Trunk`` to ``cost_critic`` alone -- the classes here are unaware of the option and need
no changes to support it, since ``w_r`` keeps being fit exactly as before for diagnostic parity;
it is simply never read out into an actual critic.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from omnisafe.models.base import Critic
from omnisafe.typing import Activation, InitFunction, OmnisafeSpace
from omnisafe.utils.model import build_mlp_network, initialize_layer


class SuccessorRepresentationTrunk(nn.Module):
    """Shared feature trunk producing the successor-representation vector directly.

    Args:
        obs_dim (int): Observation dimension.
        hidden_sizes (list of int): Hidden layer sizes of the trunk.
        sr_dim (int): Dimensionality of the shared feature vector.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
        dropout (float): Dropout probability -- see :func:`build_mlp_network`. Applied to every
            layer including the last: this trunk's own final layer produces the shared feature
            vector consumed by :class:`SuccessorRepresentationReadout`'s downstream ``head``, not
            an unconstrained scalar value itself (that final projection is a different, later
            layer), so it is treated as just another internal representation, not exempted the
            way a critic's true output layer is.
        use_layer_norm (bool): See :func:`build_mlp_network`.
        use_spectral_norm (bool): See :func:`build_mlp_network`.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
        dropout: float = 0.0,
        use_layer_norm: bool = False,
        use_spectral_norm: bool = False,
    ) -> None:
        """Initialize an instance of :class:`SuccessorRepresentationTrunk`."""
        super().__init__()
        self.net = build_mlp_network(
            sizes=[obs_dim, *hidden_sizes, sr_dim],
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
            dropout=dropout,
            use_layer_norm=use_layer_norm,
            use_spectral_norm=use_spectral_norm,
            regularize_last_layer=True,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute the shared feature vector for ``obs``."""
        return self.net(obs)


class SuccessorRepresentationReadout(Critic):
    """A linear read-out head over a shared successor-representation trunk.

    Mirrors the standard :class:`Critic` interface (``forward`` returns a length-1 list holding
    a ``(B,)`` value tensor), so it drops in place of the stock ``reward_critic`` /
    ``cost_critic`` without changing any of their call sites.

    Args:
        obs_space (OmnisafeSpace): Observation space.
        act_space (OmnisafeSpace): Action space.
        trunk (SuccessorRepresentationTrunk): The shared trunk (same instance passed to both the
            reward and the cost head, so its parameters are trained by both losses).
        sr_dim (int): Dimensionality of the shared feature vector.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        trunk: SuccessorRepresentationTrunk,
        sr_dim: int,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`SuccessorRepresentationReadout`."""
        super().__init__(
            obs_space,
            act_space,
            hidden_sizes=[],
            activation='identity',
            weight_initialization_mode=weight_initialization_mode,
            num_critics=1,
            use_obs_encoder=False,
        )
        self.trunk = trunk
        self.head = nn.Linear(sr_dim, 1)
        initialize_layer(weight_initialization_mode, self.head)

    def forward(self, obs: torch.Tensor) -> list[torch.Tensor]:
        """Read out a scalar value from the shared trunk's feature vector."""
        feat = self.trunk(obs)
        value = torch.squeeze(self.head(feat), -1)
        return [value]


class RidgeSolvedReadoutWeights(nn.Module):
    """Owns the ``w_r`` / ``w_c`` read-out weights of a ``td_ridge`` trunk.

    Factored out of the trunks themselves so the state-only (V) and action-conditioned (Q)
    flavors share one implementation. Two ways of learning the weights are supported, selected by
    ``learnable_readout`` (``model_cfgs.sr_cfgs.readout``):

    * ``learnable_readout=False`` (``readout='ridge'``, the default): ``w_r`` / ``w_c`` are
      **buffers** refreshed in closed form by :meth:`ridge_update` -- the exact ridge solution of
      the immediate reward/cost onto ``phi`` on each batch.
    * ``learnable_readout=True`` (``readout='sgd'``): ``w_r`` / ``w_c`` are **parameters** trained
      by gradient descent on the same regression (:meth:`regression_loss`). Because the reward/cost
      read-out ``r(s,a) ~= phi(s,a) . w`` is policy-independent, this can be learned over the whole
      replay buffer; it is the natural choice when ``phi`` is frozen (``phi_source`` ``random`` /
      ``separate``), where the regression target is stationary. The weights are then ordinary
      parameters, so :meth:`ConstraintActorQCritic.polyak_update` tracks them onto the target trunk
      (no ``sync_sr_readout_weights`` needed).

    Args:
        sr_dim (int): Dimensionality of ``phi``, and hence of ``w_r`` / ``w_c``.
        learnable_readout (bool): Register ``w_r`` / ``w_c`` as SGD-trained parameters instead of
            ridge-solved buffers. Defaults to ``False``.
    """

    def __init__(self, sr_dim: int, learnable_readout: bool = False) -> None:
        """Initialize an instance of :class:`RidgeSolvedReadoutWeights`."""
        super().__init__()
        self.sr_dim = sr_dim
        self.learnable_readout = learnable_readout
        if learnable_readout:
            # Learned by SGD on the reward/cost regression (see regression_loss).
            self.w_r = nn.Parameter(torch.zeros(sr_dim))
            self.w_c = nn.Parameter(torch.zeros(sr_dim))
        else:
            # Solved by closed-form ridge regression (see ridge_update), never by SGD.
            # diagnostic cache, see _ridge_solve: the condition numbers cost an SVD each
            self._cond_tick: int = 0
            self._cond_cache: tuple[float, float] | None = None
            # running sufficient statistics (X^T X, X^T y_r, X^T y_c), float64 on the CPU;
            # used only when _ridge_solve is given ridge_stat_decay, see there
            self._ridge_stats: list[torch.Tensor] | None = None

            self.register_buffer('w_r', torch.zeros(sr_dim))
            self.register_buffer('w_c', torch.zeros(sr_dim))

    def regression_loss(
        self,
        phi: torch.Tensor,
        reward: torch.Tensor,
        cost: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        r"""SGD counterpart of :meth:`ridge_update`: MSE of ``phi . w`` onto reward / cost.

        Fits the same linear read-out ``r(s,a) ~= phi(s,a) . w_r`` / ``c(s,a) ~= phi(s,a) . w_c``
        the ridge solve targets, but by gradient descent so it accumulates over many replay
        batches instead of being re-solved from scratch each batch. ``phi`` must be passed already
        detached (it is a fixed basis here -- this loss trains ``w`` only, never the representation).

        Args:
            phi (torch.Tensor): One-step features of shape ``(N, sr_dim)`` (detached).
            reward (torch.Tensor): One-step rewards of shape ``(N,)``.
            cost (torch.Tensor): One-step costs of shape ``(N,)``.

        Returns:
            The scalar regression loss to back-propagate, and a dict of logging statistics whose
            keys match :meth:`ridge_update` (``GramCond`` is not defined for the SGD path).
        """
        assert self.learnable_readout, 'regression_loss requires learnable (sgd) read-out weights.'
        pred_r = (phi * self.w_r).sum(-1)
        pred_c = (phi * self.w_c).sum(-1)
        loss_r = nn.functional.mse_loss(pred_r, reward.reshape(-1))
        loss_c = nn.functional.mse_loss(pred_c, cost.reshape(-1))
        loss = loss_r + loss_c
        stats = {
            'Misc/RidgeResidualReward': loss_r.detach().sqrt().item(),
            'Misc/RidgeResidualCost': loss_c.detach().sqrt().item(),
            'Misc/WrNorm': self.w_r.detach().norm().item(),
            'Misc/WcNorm': self.w_c.detach().norm().item(),
            'Misc/GramCond': 0.0,  # not defined for the SGD read-out
            'Misc/GramCondCost': 0.0,
        }
        return loss, stats

    @torch.no_grad()
    def _ridge_solve(
        self,
        design: torch.Tensor,
        target_r: torch.Tensor,
        target_c: torch.Tensor,
        ridge_kappa: float,
        ema_tau: float,
        ridge_kappa_cost: float | None,
        cond_every: int = 1,
        ridge_stat_decay: float | None = None,
    ) -> dict[str, float]:
        r"""Shared closed-form solve behind :meth:`ridge_update` and :meth:`ridge_update_on_return`.

        .. math::

            w \leftarrow (1 - \tau) w + \tau (X^T X + \kappa I)^{-1} X^T y

        solved in float64 for numerical stability, then EMA-blended into the stored buffer. Callers
        differ only in what ``design`` (``X``) and ``target_r`` / ``target_c`` (``y``) are: the
        design matrix and its regression targets are otherwise interchangeable to this solve.

        The two read-outs share one design matrix but not necessarily one ``kappa``. The
        MSE-optimal shrinkage scales with a target's noise-to-signal ratio, and reward and cost do
        not share one: a sparse cost that the basis fits poorly generalizes far worse than a dense
        reward at the same ``kappa`` (measured on ``SafetyPointGoal1-v0``: a train-minus-val
        ``RidgeR2`` gap of 1.19 for cost against 0.05 for reward). ``ridge_kappa_cost`` therefore
        regularizes the cost read-out independently; left at ``None`` both share ``ridge_kappa``
        and the solve is bit-for-bit what it was before.

        Args:
            design (torch.Tensor): Design matrix of shape ``(N, sr_dim)`` for the fresh batch.
            target_r (torch.Tensor): Reward-stream regression target of shape ``(N,)``.
            target_c (torch.Tensor): Cost-stream regression target of shape ``(N,)``.
            ridge_kappa (float): Ridge regularization coefficient for the reward read-out (scales
                the mean diagonal of the Gram matrix), and for the cost read-out when
                ``ridge_kappa_cost`` is ``None``.
            ema_tau (float): EMA blending coefficient; ``1.0`` means no smoothing (replace).
            ridge_kappa_cost (float or None): Ridge coefficient for the cost read-out only, on the
                same mean-diagonal scale. ``None`` reuses ``ridge_kappa``.
            cond_every (int): Recompute the diagnostic condition numbers every n-th solve.
            ridge_stat_decay (float or None): ``None`` (default) solves on this batch alone, as
                before. A value ``lambda`` in ``(0, 1]`` instead keeps running sufficient
                statistics across calls -- ``G <- lambda G + X^T X`` and ``b <- lambda b + X^T y``
                -- and solves ``(G + kappa * mean(diag G) * I) w = b``: recursive least squares
                with forgetting. With a fixed design map and ``lambda = 1`` this is *exactly*
                the ridge solve on every batch seen so far pooled together, which per-batch
                solves blended by ``ema_tau`` are not (averaging per-batch solutions is biased
                whenever their Gram matrices differ). ``lambda < 1`` down-weights batches seen
                under an older, since-trained ``phi``: the effective memory is about
                ``1 / (1 - lambda)`` calls. ``kappa`` keeps its meaning relative to the Gram
                diagonal, so the shrinkage is the same fraction of the data whatever its size.

        Returns:
            A dict of diagnostic statistics for logging.
        """
        # The solve is a 64x64 system on a 256-row design: on a GPU that is 267x slower
        # than on the CPU (14.7 ms against 0.055 ms measured on an RTX PRO 6000), because
        # it is all kernel-launch and cuSOLVER setup rather than arithmetic, and each
        # .item() below forces a device sync on top. Off-policy calls this once per
        # environment step, so that per-call overhead is multiplied by steps_per_epoch.
        # The tensors are tiny, so moving the whole solve to the CPU costs one small
        # transfer and removes all of it; the weights go back to the original device.
        dev = design.device
        x = design.double().cpu()
        target_r = target_r.cpu()
        target_c = target_c.cpu()
        rhs_r = x.T @ target_r.double()
        rhs_c = x.T @ target_c.double()
        gram = x.T @ x
        if ridge_stat_decay is not None:
            if not 0.0 < ridge_stat_decay <= 1.0:
                raise ValueError(f'ridge_stat_decay must be in (0, 1], got {ridge_stat_decay}.')
            if self._ridge_stats is None:
                self._ridge_stats = [torch.zeros_like(gram), torch.zeros_like(rhs_r),
                                     torch.zeros_like(rhs_c)]
            for acc, new in zip(self._ridge_stats, (gram, rhs_r, rhs_c)):
                acc.mul_(ridge_stat_decay).add_(new)
            gram, rhs_r, rhs_c = self._ridge_stats
        # Both kappas scale the same Gram diagonal, so they stay comparable across bases whatever
        # the design matrix's magnitude is -- the ratio kappa_c / kappa_r is the quantity tuned.
        scale = torch.diagonal(gram).mean().clamp(min=1e-12)
        eye = torch.eye(self.sr_dim, dtype=torch.float64, device=x.device)
        mat_r = gram + ridge_kappa * scale * eye
        # Reuse the reward matrix outright when the kappas coincide: same factorization, and no
        # chance of the two solves drifting apart numerically in the shared-kappa default.
        mat_c = mat_r if ridge_kappa_cost is None else gram + ridge_kappa_cost * scale * eye

        w_r_new = torch.linalg.solve(mat_r, rhs_r)
        w_c_new = torch.linalg.solve(mat_c, rhs_c)
        self.w_r.mul_(1.0 - ema_tau).add_(ema_tau * w_r_new.float().to(dev))
        self.w_c.mul_(1.0 - ema_tau).add_(ema_tau * w_c_new.float().to(dev))

        resid_r = (x @ w_r_new - target_r.double()).pow(2).mean().sqrt().item()
        resid_c = (x @ w_c_new - target_c.double()).pow(2).mean().sqrt().item()
        stats = {
            'Misc/RidgeResidualReward': resid_r,
            'Misc/RidgeResidualCost': resid_c,
            'Misc/WrNorm': self.w_r.norm().item(),
            'Misc/WcNorm': self.w_c.norm().item(),
        }
        # The condition numbers are an SVD apiece and cost more than everything else here
        # put together (191 ms for the pair on GPU, against 14.7 ms for the solves they
        # describe). They are a diagnostic, not part of the fit, and the Gram matrix moves
        # slowly, so recompute them every `cond_every` solves and carry the last value
        # forward in between. `cond_every=1` restores the original behaviour exactly.
        self._cond_tick += 1
        if cond_every <= 1 or self._cond_tick % cond_every == 1 or self._cond_cache is None:
            self._cond_cache = (
                torch.linalg.cond(mat_r).item(),
                torch.linalg.cond(mat_c).item(),
            )
        stats['Misc/GramCond'], stats['Misc/GramCondCost'] = self._cond_cache
        return stats

    def reset_ridge_stats(self) -> None:
        """Drop the running ridge statistics (``ridge_stat_decay``); the next solve starts afresh.

        Call it when the design map changes discontinuously -- e.g. when ``phi`` is frozen, after
        which statistics gathered under the still-training ``phi`` no longer describe the basis.
        """
        self._ridge_stats = None

    @torch.no_grad()
    def ridge_update(
        self,
        phi: torch.Tensor,
        reward: torch.Tensor,
        cost: torch.Tensor,
        ridge_kappa: float,
        ema_tau: float,
        ridge_kappa_cost: float | None = None,
        cond_every: int = 1,
        ridge_stat_decay: float | None = None,
    ) -> dict[str, float]:
        r"""Refresh ``w_r`` and ``w_c`` by closed-form ridge regression of the one-step
        reward/cost onto ``phi`` -- the original successor-feature factorization
        (``sr_cfgs.w_source='phi'``, the default). See :meth:`_ridge_solve` for the solve itself.

        Args:
            phi (torch.Tensor): One-step features of shape ``(N, sr_dim)`` for the fresh batch.
            reward (torch.Tensor): One-step rewards of shape ``(N,)``.
            cost (torch.Tensor): One-step costs of shape ``(N,)``.
            ridge_kappa (float): See :meth:`_ridge_solve`.
            ema_tau (float): See :meth:`_ridge_solve`.
            ridge_kappa_cost (float or None): See :meth:`_ridge_solve`. Defaults to ``None``.
            cond_every (int): See :meth:`_ridge_solve`. Defaults to 1.
            ridge_stat_decay (float or None): See :meth:`_ridge_solve`. Defaults to ``None``
                (per-batch solve).

        Returns:
            A dict of diagnostic statistics for logging.
        """
        return self._ridge_solve(
            phi, reward, cost, ridge_kappa, ema_tau, ridge_kappa_cost, cond_every,
            ridge_stat_decay,
        )

    @torch.no_grad()
    def ridge_update_on_return(
        self,
        psi: torch.Tensor,
        true_r: torch.Tensor,
        true_c: torch.Tensor,
        ridge_kappa: float,
        ema_tau: float,
        ridge_kappa_cost: float | None = None,
        cond_every: int = 1,
    ) -> dict[str, float]:
        r"""Refresh ``w_r`` and ``w_c`` by closed-form ridge regression of the true multi-step
        discounted return onto ``psi`` (``sr_cfgs.w_source='psi'``).

        Regresses the successor feature ``psi`` directly onto the quantity ``V(s) = psi(s) . w``
        is meant to predict -- the true discounted return -- rather than regressing the one-step
        reward/cost onto ``phi`` and relying on ``psi``'s TD fit to the recursion
        ``psi(s) ~= phi(s) + gamma * psi(s')`` to carry that regression through the discounted sum.
        This gives up the strict successor-measure property that a single ``psi`` and several w's
        can be recombined for different reward-like quantities without refitting, in exchange for
        directly optimizing what the critic is scored on -- closer to ordinary linear
        fitted-value regression (LSTD-style) on top of ``psi`` as a learned feature extractor.

        Motivation and validation: under ``phi_source='trunk'``, ``phi_head`` never receives a
        gradient (every trainable loss -- the SR TD loss and both critic MSEs -- reads out through
        ``psi``, never ``phi``, so the only two call sites that ever evaluate ``phi(obs)`` are the
        ridge solve itself and the diagnostic pass, both under ``torch.no_grad()``). Regressing
        against the gradient-shaped ``psi`` instead of the frozen-random ``phi`` was measured, on
        Ant-v4/CPO with a held-out split, to substantially improve both correlation and absolute
        scale against the true discounted cost-to-go over the ``phi``-based fit -- see
        ``SR/{split}/WOracleCostCorr`` / ``WOracleCostR2`` (the diagnostic this mode makes real) in
        :meth:`~omnisafe.algorithms.on_policy.base.policy_gradient.PolicyGradient._sr_split_scalars`.

        Args:
            psi (torch.Tensor): Successor features of shape ``(N, sr_dim)`` for the fresh batch
                (this epoch's pre-update ``psi``, matching how ``ridge_update``'s ``phi`` is also
                this epoch's pre-update value).
            true_r (torch.Tensor): True discounted reward return of shape ``(N,)`` (e.g. the
                buffer's Monte-Carlo ``discounted_ret``).
            true_c (torch.Tensor): True discounted cost return of shape ``(N,)`` (e.g. the
                buffer's Monte-Carlo ``discounted_cost_ret``).
            ridge_kappa (float): See :meth:`_ridge_solve`.
            ema_tau (float): See :meth:`_ridge_solve`.
            ridge_kappa_cost (float or None): See :meth:`_ridge_solve`. Defaults to ``None``.

        Returns:
            A dict of diagnostic statistics for logging, with the same keys as :meth:`ridge_update`.
        """
        return self._ridge_solve(
            psi, true_r, true_c, ridge_kappa, ema_tau, ridge_kappa_cost, cond_every
        )


class FrozenPhiFeatures(nn.Module):
    r"""A one-step feature map ``phi`` held fixed at its initialization.

    Backs the ``phi_source`` settings ``'random'`` (no hidden layers, i.e. a single random linear
    projection) and ``'separate'`` (its own MLP). Both read the *raw* input rather than the trunk
    that ``psi`` is read from, and every parameter is frozen with ``requires_grad_(False)`` and
    left out of the SR optimizer.

    Freezing is the entire point rather than an optimization detail. ``psi`` is *defined* as the
    discounted sum of the ``phi`` stream, so a ``phi`` that moves during training gives ``psi`` a
    target that refers to a feature map which no longer exists, and gives the ridge solve a basis
    that shifts out from under the ``w_r`` / ``w_c`` it fitted. Holding ``phi`` still makes both
    stationary for the whole run.

    Args:
        in_dim (int): Input dimension -- ``obs_dim`` for the V flavor, ``obs_dim + act_dim`` for
            the Q flavor. The Q flavor must include the action: the ridge regresses the immediate
            reward onto ``phi``, and that reward depends on the action taken.
        hidden_sizes (list of int): Hidden layer sizes; empty gives a single linear projection.
        sr_dim (int): Dimensionality of ``phi``.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`FrozenPhiFeatures`."""
        super().__init__()
        self.net = build_mlp_network(
            sizes=[in_dim, *hidden_sizes, sr_dim],
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
        )
        self.net.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the l2-normalized frozen feature of ``x``."""
        p = self.net(x)
        return p / (p.norm(dim=-1, keepdim=True) + 1e-8)


class FrozenRFFPhiFeatures(nn.Module):
    r"""Random Fourier Features: ``phi(x) = normalize(cos(W x + b))``, fixed at initialization.

    Backs ``phi_source='rff'``. ``W``'s rows are drawn i.i.d. ``N(0, 1 / bandwidth^2)`` and
    ``b ~ Uniform(0, 2*pi)`` -- the classic Random Kitchen Sinks construction, whose inner
    products before normalization approximate a Gaussian/RBF kernel of the given ``bandwidth``.
    Unlike :class:`FrozenPhiFeatures` with ``hidden_sizes`` set (``phi_source='separate'``, an
    untrained MLP with no characterizable kernel), this basis corresponds to a *named,
    well-understood* kernel, so its capacity is one interpretable knob -- the bandwidth -- rather
    than an architecture search, while the ``cos`` nonlinearity still escapes the affine rank cap
    that limits ``phi_source='random'``.

    Args:
        in_dim (int): Input dimension -- ``obs_dim`` for the V flavor, ``obs_dim + act_dim`` for
            the Q flavor.
        sr_dim (int): Dimensionality of ``phi``.
        bandwidth (float): RBF kernel bandwidth (:math:`\sigma`). Larger values give
            smoother, lower-frequency features (rows of ``W`` scaled down by ``1/bandwidth``);
            smaller values give higher-frequency, more locally-varying features.
    """

    def __init__(self, in_dim: int, sr_dim: int, bandwidth: float) -> None:
        """Initialize an instance of :class:`FrozenRFFPhiFeatures`."""
        super().__init__()
        assert bandwidth > 0, f'phi_rff_bandwidth must be positive, got {bandwidth}.'
        linear = nn.Linear(in_dim, sr_dim)
        with torch.no_grad():
            linear.weight.normal_(0.0, 1.0 / bandwidth)
            linear.bias.uniform_(0.0, 2 * math.pi)
        linear.requires_grad_(False)
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the l2-normalized random Fourier feature of ``x``."""
        p = torch.cos(self.linear(x))
        return p / (p.norm(dim=-1, keepdim=True) + 1e-8)


class EnsemblePhiFeatures(nn.Module):
    """Concatenates several independent frozen ``phi`` sub-bases into one.

    Backs ``phi_source='ensemble'``. Turns a single arbitrary random draw (whichever family
    ``'random'``/``'separate'``/``'rff'`` would have used alone) into an average over several,
    without giving up stationarity -- every member is itself frozen. ``sr_dim`` is split as evenly
    as possible across ``len(members)`` sub-bases (earlier members get the remainder row, if any),
    each already l2-normalized on its own, and the concatenation is re-normalized as a whole.

    Args:
        members (list of nn.Module): The frozen sub-bases to concatenate, each mapping ``(B,
            in_dim) -> (B, member_sr_dim)``.
    """

    def __init__(self, members: list[nn.Module]) -> None:
        """Initialize an instance of :class:`EnsemblePhiFeatures`."""
        super().__init__()
        assert members, 'EnsemblePhiFeatures requires at least one member.'
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the l2-normalized concatenation of every member's frozen feature of ``x``."""
        p = torch.cat([member(x) for member in self.members], dim=-1)
        return p / (p.norm(dim=-1, keepdim=True) + 1e-8)


class ContrastivePhiFeatures(FrozenPhiFeatures):
    r"""A one-step feature map ``phi`` trained by a time-contrastive loss instead of held fixed.

    Backs ``phi_source='contrastive'``. Architecturally identical to :class:`FrozenPhiFeatures`
    with ``hidden_sizes`` set (i.e. the same standalone MLP :class:`FrozenPhiFeatures` uses for
    ``phi_source='separate'``) -- the only difference is that this one's parameters are left
    trainable, since the whole point is for :meth:`PolicyGradient._contrastive_update_phi` to move
    them. Not constructed by :func:`build_frozen_phi` (whose contract is "frozen, or None for
    ``trunk``"); :class:`TDRidgeSuccessorRepresentationTrunk` builds it directly instead. Excluded
    from the shared ``sr_optimizer``'s parameter list and given its own optimizer
    (``sr_phi_optimizer``, see :class:`~omnisafe.models.actor_critic.constraint_actor_critic.ConstraintActorCritic`)
    so its InfoNCE loss's Adam state never mixes with the very differently-cadenced ``psi`` TD
    loss's.

    Args:
        in_dim (int): Input dimension -- ``obs_dim`` (V flavor only; see the module docstring).
        hidden_sizes (list of int): Hidden layer sizes of the standalone network.
        sr_dim (int): Dimensionality of ``phi``.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`ContrastivePhiFeatures`."""
        super().__init__(in_dim, hidden_sizes, sr_dim, activation, weight_initialization_mode)
        self.net.requires_grad_(True)  # undo FrozenPhiFeatures.__init__'s freeze


class UnnormalizedPhiFeatures(nn.Module):
    r"""A trainable, deliberately **unnormalized** one-step feature map ``phi``.

    The body shared by the two ``phi_source`` settings whose objective sets ``phi``'s scale itself
    rather than delegating it to a projection onto the unit sphere: ``'laplacian'`` (see
    :class:`LaplacianPhiFeatures`), whose orthonormality constraint ``E_rho[phi phi^T] = I`` forces
    ``E[||phi||^2] = sr_dim`` and is unsatisfiable on the sphere, and ``'joint'`` (this class used
    directly), where ``phi`` is one factor of the bilinear successor-measure critic
    ``psi(s)^T phi(g)`` fitted by :mod:`omnisafe.utils.clearning` -- a critic whose *magnitude* is
    the quantity being estimated, so normalizing either factor would discard exactly the
    information the fit is about.

    The network itself is the same standalone MLP on the raw observation that
    :class:`FrozenPhiFeatures` uses for ``phi_source='separate'``, so capacity is never what
    distinguishes these modes from each other -- only what trains them, and on what scale.

    Args:
        in_dim (int): Input dimension -- ``obs_dim`` (V flavor only; see the module docstring).
        hidden_sizes (list of int): Hidden layer sizes of the standalone network.
        sr_dim (int): Dimensionality of ``phi``.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`UnnormalizedPhiFeatures`."""
        super().__init__()
        self.net = build_mlp_network(
            sizes=[in_dim, *hidden_sizes, sr_dim],
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the (deliberately unnormalized) feature of ``x``."""
        return self.net(x)


class LaplacianPhiFeatures(UnnormalizedPhiFeatures):
    r"""A one-step feature map ``phi`` trained to be the graph Laplacian's bottom eigenvectors.

    Backs ``phi_source='laplacian'``, fitted by the Augmented Lagrangian Laplacian Objective (see
    :mod:`omnisafe.utils.laplacian` and
    :meth:`~omnisafe.algorithms.on_policy.base.policy_gradient.PolicyGradient._laplacian_update_phi`).
    The network body is the same standalone MLP on the raw observation that
    :class:`FrozenPhiFeatures` uses for ``phi_source='separate'`` and
    :class:`ContrastivePhiFeatures` for ``phi_source='contrastive'`` -- the three differ only in
    what (if anything) trains it, which is what makes them a controlled comparison at equal
    capacity. Like the contrastive source it is excluded from the shared ``sr_optimizer`` and
    driven by its own ``sr_phi_optimizer``, and like it, it is on-policy (V flavor) only: sampling
    graph edges needs the episode-boundary bookkeeping the off-policy buffer does not keep.

    Two things set it apart from every other source:

    * **The output is not l2-normalized.** Every other ``phi`` is projected onto the unit sphere;
      this one must not be. The objective's constraint is ``E_rho[phi phi^T] = I``, which implies
      ``E[||phi||^2] = sr_dim``, and normalized features have ``||phi|| = 1`` identically -- the
      constraint would be unsatisfiable and the multipliers would diverge trying. Leaving the
      scale to the constraint is also what pays off downstream: a ``phi`` whose second moment is
      the identity gives :meth:`TDRidgeSuccessorRepresentationTrunk.ridge_update` a Gram matrix of
      ``N * I`` up to estimation error, the best-conditioned design matrix any source can hand it.
    * **It carries state beyond its weights.** ``dual`` holds the Lagrange multipliers, one per
      constraint ``<u_i, u_j> = delta_ij`` for ``j <= i``. They are registered as a buffer rather
      than kept in the algorithm object so they are checkpointed, device-moved and
      ``state_dict``-round-tripped along with the weights they constrain -- a resumed run that
      restored the network but reset its multipliers would be pulled back through the transient
      the multipliers exist to have already passed.

    Args:
        in_dim (int): Input dimension -- ``obs_dim`` (V flavor only; see the module docstring).
        hidden_sizes (list of int): Hidden layer sizes of the standalone network.
        sr_dim (int): Dimensionality of ``phi``, i.e. how many Laplacian eigenvectors are sought.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`LaplacianPhiFeatures`."""
        super().__init__(in_dim, hidden_sizes, sr_dim, activation, weight_initialization_mode)
        self.register_buffer('dual', torch.zeros(sr_dim, sr_dim))


def build_frozen_phi(
    phi_source: str,
    in_dim: int,
    phi_hidden_sizes: list[int],
    sr_dim: int,
    activation: Activation,
    weight_initialization_mode: InitFunction,
    phi_orthogonal_init: bool = False,
    phi_rff_bandwidth: float = 1.0,
    phi_ensemble_sources: list[str] | None = None,
) -> nn.Module | None:
    """Validate ``phi_source`` and build the frozen ``phi`` network it asks for, if any.

    Shared by the V and Q ``td_ridge`` trunks so all settings are defined in one place. Recurses
    into itself to build each sub-basis of ``phi_source='ensemble'``.

    Note:
        The two *trained* sources -- ``phi_source='contrastive'`` and ``phi_source='laplacian'`` --
        are not handled here, even though both are valid values for the V-flavor
        :class:`TDRidgeSuccessorRepresentationTrunk`. Everything this function builds is frozen at
        initialization, so that trunk constructs :class:`ContrastivePhiFeatures` /
        :class:`LaplacianPhiFeatures` directly instead of calling it. The Q flavor
        (:class:`TDRidgeSuccessorRepresentationQTrunk`) only ever calls this function, so it falls
        through to the ``NotImplementedError`` below for both -- the correct behavior, since the Q
        flavor's off-policy buffer has no episode-boundary bookkeeping to sample the temporal pairs
        (contrastive) or graph edges (laplacian) either objective needs.

    Args:
        phi_source (str): One of ``'trunk'``, ``'random'``, ``'separate'``, ``'rff'``,
            ``'ensemble'`` (plus ``'contrastive'`` / ``'laplacian'``, V flavor only -- see the
            Note above).
        in_dim (int): Input dimension of the frozen network (see :class:`FrozenPhiFeatures`).
        phi_hidden_sizes (list of int): Hidden sizes, used by ``'separate'`` (and any ``'separate'``
            entries of an ``'ensemble'``) only.
        sr_dim (int): Dimensionality of ``phi``.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode, used as-is unless
            ``phi_orthogonal_init`` overrides it.
        phi_orthogonal_init (bool): For ``'random'`` / ``'separate'`` (including as ``'ensemble'``
            members), draw the frozen network's layers with orthogonal rather than i.i.d. weight
            init. Defaults to ``False``.
        phi_rff_bandwidth (float): RBF kernel bandwidth for ``'rff'`` (including as an
            ``'ensemble'`` member). Defaults to ``1.0``.
        phi_ensemble_sources (list of str or None): Sub-basis families for ``'ensemble'``, each one
            of ``'random'``, ``'separate'``, ``'rff'``. ``None``/empty falls back to one of each.
            Unused outside ``phi_source='ensemble'``.

    Returns:
        The frozen network, or ``None`` for ``'trunk'`` (which reads ``phi`` off the shared trunk
        via a trainable ``phi_head`` instead).
    """
    if phi_source == 'trunk':
        return None
    # phi's output is always l2-normalized (FrozenPhiFeatures.forward), so only the projection's
    # directions matter, never its raw scale -- orthogonal init is therefore a pure swap-in.
    init_mode = 'orthogonal' if phi_orthogonal_init else weight_initialization_mode
    if phi_source == 'random':
        # Pinned to depth 0 rather than reading phi_hidden_sizes: 'random' names one specific
        # experimental condition (a fixed random linear projection of the raw input), and a
        # stray phi_hidden_sizes in a sweep config should not silently redefine what it means.
        return FrozenPhiFeatures(
            in_dim=in_dim,
            hidden_sizes=[],
            sr_dim=sr_dim,
            activation=activation,
            weight_initialization_mode=init_mode,
        )
    if phi_source == 'separate':
        return FrozenPhiFeatures(
            in_dim=in_dim,
            hidden_sizes=list(phi_hidden_sizes),
            sr_dim=sr_dim,
            activation=activation,
            weight_initialization_mode=init_mode,
        )
    if phi_source == 'rff':
        return FrozenRFFPhiFeatures(in_dim=in_dim, sr_dim=sr_dim, bandwidth=phi_rff_bandwidth)
    if phi_source == 'ensemble':
        # null/empty falls back to one of each family, per sr_cfgs.phi_ensemble_sources' doc.
        sources = list(phi_ensemble_sources or ['random', 'separate', 'rff'])
        # Split sr_dim as evenly as possible; earlier members absorb the remainder so the widths
        # sum to exactly sr_dim regardless of len(sources).
        base, remainder = divmod(sr_dim, len(sources))
        members = [
            build_frozen_phi(
                source,
                in_dim=in_dim,
                phi_hidden_sizes=phi_hidden_sizes,
                sr_dim=base + (1 if idx < remainder else 0),
                activation=activation,
                weight_initialization_mode=weight_initialization_mode,
                phi_orthogonal_init=phi_orthogonal_init,
                phi_rff_bandwidth=phi_rff_bandwidth,
            )
            for idx, source in enumerate(sources)
        ]
        for member, source in zip(members, sources):
            assert member is not None, (
                f'phi_ensemble_sources entry "{source}" is not a valid frozen-phi family '
                '("trunk" and "ensemble" cannot be nested inside an ensemble).'
            )
        return EnsemblePhiFeatures(members)  # type: ignore[arg-type]
    raise NotImplementedError(
        f'Unknown sr_cfgs.phi_source "{phi_source}". '
        'Available phi sources are: "trunk", "random", "separate", "rff", "ensemble" '
        '(plus "contrastive" / "laplacian" / "joint", V-flavor td_ridge trunk only -- not '
        'supported here).',
    )


class TDRidgeSuccessorRepresentationTrunk(RidgeSolvedReadoutWeights):
    """phi / psi bundle for the literal successor-representation (``td_ridge``) mode.

    Args:
        obs_dim (int): Observation dimension.
        hidden_sizes (list of int): Hidden layer sizes of the shared trunk.
        sr_dim (int): Dimensionality of ``phi`` and ``psi``.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
        phi_source (str): Where ``phi`` comes from -- ``'trunk'`` (a trainable linear read-out of
            the trunk shared with ``psi``), ``'random'`` / ``'separate'`` / ``'rff'`` /
            ``'ensemble'`` (a frozen map of the raw observation, see :func:`build_frozen_phi`), or
            ``'contrastive'`` / ``'laplacian'`` / ``'joint'`` (*trained* maps of the raw
            observation, fit by a time-contrastive loss, by the Augmented Lagrangian Laplacian
            Objective, and jointly with ``psi`` by the contrastive successor-measure loss
            respectively, rather than frozen or read off the trunk -- see
            :class:`ContrastivePhiFeatures`, :class:`LaplacianPhiFeatures` and
            :class:`UnnormalizedPhiFeatures`).
        phi_hidden_sizes (list of int): Hidden sizes of the standalone ``phi`` network, used by
            ``phi_source`` ``'separate'`` / ``'contrastive'`` / ``'laplacian'`` only.
        phi_orthogonal_init (bool): See :func:`build_frozen_phi`.
        phi_rff_bandwidth (float): See :func:`build_frozen_phi`.
        phi_ensemble_sources (list of str or None): See :func:`build_frozen_phi`.
        dropout (float): Dropout probability applied to the shared ``trunk`` body and to
            ``psi_head`` -- see :func:`build_mlp_network`. Not applied to ``phi_head``/``phi_net``
            (the frozen/contrastive/laplacian phi sources have their own separate training paths
            and hyperparameter surfaces already -- out of scope here). Both regularized networks
            use ``regularize_last_layer=True``: neither ``trunk``'s own last layer nor
            ``psi_head`` (a single ``Linear`` -- every one of its layers *is* "the last layer")
            is an unconstrained scalar output the way a critic's final layer is; both just
            produce a shared feature vector that :class:`SuccessorRepresentationLinearReadout`
            dots with ``w_r``/``w_c`` afterward.
        use_layer_norm (bool): See :func:`build_mlp_network`.
        use_spectral_norm (bool): See :func:`build_mlp_network`.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
        phi_source: str = 'trunk',
        phi_hidden_sizes: list[int] | None = None,
        learnable_readout: bool = False,
        phi_orthogonal_init: bool = False,
        phi_rff_bandwidth: float = 1.0,
        phi_ensemble_sources: list[str] | None = None,
        dropout: float = 0.0,
        use_layer_norm: bool = False,
        use_spectral_norm: bool = False,
    ) -> None:
        """Initialize an instance of :class:`TDRidgeSuccessorRepresentationTrunk`."""
        super().__init__(sr_dim, learnable_readout=learnable_readout)
        trunk_out = hidden_sizes[-1] if hidden_sizes else obs_dim
        self.trunk: nn.Module = (
            build_mlp_network(
                sizes=[obs_dim, *hidden_sizes],
                activation=activation,
                output_activation=activation,
                weight_initialization_mode=weight_initialization_mode,
                dropout=dropout,
                use_layer_norm=use_layer_norm,
                use_spectral_norm=use_spectral_norm,
                regularize_last_layer=True,
            )
            if hidden_sizes
            else nn.Identity()
        )
        phi_net: nn.Module | None
        # The trained sources are built here rather than in build_frozen_phi, whose contract is
        # "frozen, or None for 'trunk'" and which is shared verbatim with the Q flavor -- a flavor
        # that cannot support either of them (no episode-boundary bookkeeping to sample temporal
        # pairs or graph edges from). Branching here instead of teaching that function about them
        # means the Q flavor rejects both automatically via its existing NotImplementedError.
        # Both take the same constructor signature and the same standalone-MLP body as
        # FrozenPhiFeatures under phi_source='separate', so the three differ only in what trains
        # the network -- which is what makes them a controlled comparison at equal capacity.
        trained_phi = {
            'contrastive': ContrastivePhiFeatures,
            'laplacian': LaplacianPhiFeatures,
            # 'joint' is the odd one out: it is trained, but not by an optimizer of its own -- it
            # is one factor of the bilinear successor-measure critic that
            # sr_cfgs.psi_objective='contrastive' fits, so it is stepped by the same loss and the
            # same sr_optimizer as psi. See omnisafe.utils.clearning.
            'joint': UnnormalizedPhiFeatures,
        }.get(phi_source)
        if trained_phi is not None:
            phi_net = trained_phi(
                in_dim=obs_dim,
                hidden_sizes=phi_hidden_sizes or [],
                sr_dim=sr_dim,
                activation=activation,
                weight_initialization_mode=weight_initialization_mode,
            )
        else:
            phi_net = build_frozen_phi(
                phi_source,
                in_dim=obs_dim,
                phi_hidden_sizes=phi_hidden_sizes or [],
                sr_dim=sr_dim,
                activation=activation,
                weight_initialization_mode=weight_initialization_mode,
                phi_orthogonal_init=phi_orthogonal_init,
                phi_rff_bandwidth=phi_rff_bandwidth,
                phi_ensemble_sources=phi_ensemble_sources,
            )
        self._phi_from_trunk = phi_net is None
        if phi_net is None:
            self.phi_head = nn.Linear(trunk_out, sr_dim)
            initialize_layer(weight_initialization_mode, self.phi_head)
        else:
            self.phi_net = phi_net
        self.psi_head = build_mlp_network(
            sizes=[trunk_out, sr_dim],
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
            dropout=dropout,
            use_layer_norm=use_layer_norm,
            use_spectral_norm=use_spectral_norm,
            regularize_last_layer=True,
        )

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """Shared trunk features."""
        return self.trunk(obs)

    def phi(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """L2-normalized one-step feature ``phi(s)``.

        ``z`` is the shared trunk's features, accepted so a caller that already computed them for
        ``psi`` need not pay for them twice. It is ignored when ``phi`` comes from a frozen map of
        the raw observation, which by construction does not read the trunk at all.
        """
        if not self._phi_from_trunk:
            return self.phi_net(obs)
        z = self.features(obs) if z is None else z
        p = self.phi_head(z)
        return p / (p.norm(dim=-1, keepdim=True) + 1e-8)

    def psi(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Successor feature ``psi(s)``."""
        z = self.features(obs) if z is None else z
        return self.psi_head(z)


class SuccessorRepresentationLinearReadout(Critic):
    """A read-out head whose weight vector is solved by ridge regression, not by SGD.

    ``value(s) = psi(s)^T w``, where ``psi`` is the trunk's successor-feature output and ``w``
    is a non-learnable buffer refreshed by :meth:`TDRidgeSuccessorRepresentationTrunk.ridge_update`.

    Args:
        obs_space (OmnisafeSpace): Observation space.
        act_space (OmnisafeSpace): Action space.
        trunk (TDRidgeSuccessorRepresentationTrunk): The shared phi/psi trunk.
        weight_name (str): Name of the trunk buffer to read out (``'w_r'`` or ``'w_c'``).
        weight_initialization_mode (InitFunction): Weight initialization mode.
        value_clip (tuple of float, or None): Optional ``(lo, hi)`` bound clamped onto the raw
            ``psi(s) . w`` output. ``psi . w`` is an unconstrained linear functional with no
            notion of the target's valid range, so nothing stops it landing far outside one even
            for a target that has a known bound -- e.g. a discounted, single-occurrence cost
            (``cost = terminated``, as in plain-Mujoco environments) can never leave
            ``[0, gamma_c^0] = [0, 1]``, yet the unclamped read-out was measured reaching 5.45 on
            Ant-v4/CPO early in training (see the SR calibration study). Clamping folds that prior
            knowledge in directly: every consumer of this critic's output -- the GAE/advantage
            computation included -- sees a bounded value instead of an occasional wild outlier.
            Gradient through :func:`torch.clamp` is zero outside the clamped range, so this also
            stops the value-target MSE loss (the one loss that does reach ``psi`` through this
            read-out; see the note on ``w`` below) from pushing ``psi`` to make an
            already-saturating misprediction more extreme. ``None`` (the default) reproduces the
            unclamped behavior exactly. Defaults to ``None``.
    """

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        trunk: TDRidgeSuccessorRepresentationTrunk,
        weight_name: str,
        weight_initialization_mode: InitFunction,
        value_clip: tuple[float, float] | None = None,
    ) -> None:
        """Initialize an instance of :class:`SuccessorRepresentationLinearReadout`."""
        super().__init__(
            obs_space,
            act_space,
            hidden_sizes=[],
            activation='identity',
            weight_initialization_mode=weight_initialization_mode,
            num_critics=1,
            use_obs_encoder=False,
        )
        self.trunk = trunk
        self._weight_name = weight_name
        self._value_clip = value_clip

    def forward(self, obs: torch.Tensor) -> list[torch.Tensor]:
        """Read out a scalar value as ``psi(s)^T w``, with gradient flowing into ``psi`` only.

        ``w`` is detached so the value-target loss never trains it: it is a buffer under
        ``readout='ridge'`` (detach is a no-op) and an SGD parameter under ``readout='sgd'``
        (trained solely by :meth:`RidgeSolvedReadoutWeights.regression_loss`).
        """
        psi = self.trunk.psi(obs)
        weight = getattr(self.trunk, self._weight_name).detach()
        value = (psi * weight).sum(-1)
        if self._value_clip is not None:
            value = value.clamp(min=self._value_clip[0], max=self._value_clip[1])
        return [value]


# ======================================================================================
# Action-conditioned (Q) flavors, for the off-policy algorithms
# ======================================================================================


class QSuccessorRepresentationTrunk(nn.Module):
    """Shared feature trunk over ``(obs, act)`` pairs, for ``shared_trunk`` mode.

    The action-conditioned counterpart of :class:`SuccessorRepresentationTrunk`: identical
    architecture, but the input is ``cat([obs, act], -1)`` so the read-outs above it are
    Q-functions rather than V-functions.

    Args:
        obs_dim (int): Observation dimension.
        act_dim (int): Action dimension.
        hidden_sizes (list of int): Hidden layer sizes of the trunk.
        sr_dim (int): Dimensionality of the shared feature vector.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`QSuccessorRepresentationTrunk`."""
        super().__init__()
        self.net = build_mlp_network(
            sizes=[obs_dim + act_dim, *hidden_sizes, sr_dim],
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Compute the shared feature vector for the ``(obs, act)`` pair."""
        return self.net(torch.cat([obs, act], dim=-1))


class SuccessorRepresentationQReadout(Critic):
    """Linear read-out heads over a shared action-conditioned trunk.

    Mirrors the standard Q-:class:`Critic` interface (``forward(obs, act)`` returns a list of
    ``num_critics`` ``(B,)`` value tensors), so it drops in place of the stock ``reward_critic``
    / ``cost_critic`` of :class:`ConstraintActorQCritic` without changing any of their call
    sites -- including SAC's and TD3's twin-critic unpacking, ``q1, q2 = reward_critic(obs, act)``.

    Args:
        obs_space (OmnisafeSpace): Observation space.
        act_space (OmnisafeSpace): Action space.
        trunk (QSuccessorRepresentationTrunk): The shared trunk (same instance passed to both
            the reward and the cost read-out, so its parameters are trained by both losses).
        sr_dim (int): Dimensionality of the shared feature vector.
        num_critics (int): Number of independent read-out heads.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        trunk: QSuccessorRepresentationTrunk,
        sr_dim: int,
        num_critics: int,
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`SuccessorRepresentationQReadout`."""
        super().__init__(
            obs_space,
            act_space,
            hidden_sizes=[],
            activation='identity',
            weight_initialization_mode=weight_initialization_mode,
            num_critics=num_critics,
            use_obs_encoder=False,
        )
        self.trunk = trunk
        self.heads = nn.ModuleList(nn.Linear(sr_dim, 1) for _ in range(num_critics))
        for head in self.heads:
            initialize_layer(weight_initialization_mode, head)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> list[torch.Tensor]:
        """Read out one scalar per head from the shared trunk's feature vector."""
        feat = self.trunk(obs, act)
        return [torch.squeeze(head(feat), -1) for head in self.heads]


class TDRidgeSuccessorRepresentationQTrunk(RidgeSolvedReadoutWeights):
    """phi / psi bundle over ``(obs, act)`` pairs, for ``td_ridge`` mode.

    The action-conditioned counterpart of :class:`TDRidgeSuccessorRepresentationTrunk`. Two
    differences beyond the input being ``cat([obs, act], -1)``:

    * ``psi`` is a list of ``num_psi_heads`` independent heads rather than a single one, so the
      off-policy clipped double-Q machinery has genuinely distinct estimates to minimize over.
      They share the trunk body (and therefore the representation), differing only in their
      read-out MLP and its initialization.
    * ``phi`` stays single. It is the basis that ``w_r`` / ``w_c`` are regressed against, so
      duplicating it would mean duplicating the very thing the two critics are meant to share.

    Args:
        obs_dim (int): Observation dimension.
        act_dim (int): Action dimension.
        hidden_sizes (list of int): Hidden layer sizes of the shared trunk.
        sr_dim (int): Dimensionality of ``phi`` and ``psi``.
        num_psi_heads (int): Number of independent ``psi`` read-out heads.
        activation (Activation): Activation function.
        weight_initialization_mode (InitFunction): Weight initialization mode.
        phi_source (str): Where ``phi`` comes from -- ``'trunk'`` (a trainable linear read-out of
            the trunk shared with ``psi``), or ``'random'`` / ``'separate'`` / ``'rff'`` /
            ``'ensemble'`` (a frozen map of the raw ``cat([obs, act], -1)``, see
            :func:`build_frozen_phi`). ``'contrastive'`` is *not* supported here -- it is a
            V-flavor-only source (see :class:`TDRidgeSuccessorRepresentationTrunk`) because it
            needs episode-boundary bookkeeping to sample temporal pairs from, which the off-policy
            buffer this trunk is built for does not track; passing it raises
            :func:`build_frozen_phi`'s ``NotImplementedError``.
        phi_hidden_sizes (list of int): Hidden sizes of the standalone ``phi`` network, used by
            ``phi_source='separate'`` only.
        phi_orthogonal_init (bool): See :func:`build_frozen_phi`.
        phi_rff_bandwidth (float): See :func:`build_frozen_phi`.
        phi_ensemble_sources (list of str or None): See :func:`build_frozen_phi`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: list[int],
        sr_dim: int,
        num_psi_heads: int,
        activation: Activation,
        weight_initialization_mode: InitFunction,
        phi_source: str = 'trunk',
        phi_hidden_sizes: list[int] | None = None,
        learnable_readout: bool = False,
        phi_orthogonal_init: bool = False,
        phi_rff_bandwidth: float = 1.0,
        phi_ensemble_sources: list[str] | None = None,
    ) -> None:
        """Initialize an instance of :class:`TDRidgeSuccessorRepresentationQTrunk`."""
        super().__init__(sr_dim, learnable_readout=learnable_readout)
        in_dim = obs_dim + act_dim
        trunk_out = hidden_sizes[-1] if hidden_sizes else in_dim
        self.trunk: nn.Module = (
            build_mlp_network(
                sizes=[in_dim, *hidden_sizes],
                activation=activation,
                output_activation=activation,
                weight_initialization_mode=weight_initialization_mode,
            )
            if hidden_sizes
            else nn.Identity()
        )
        phi_net = build_frozen_phi(
            phi_source,
            in_dim=in_dim,
            phi_hidden_sizes=phi_hidden_sizes or [],
            sr_dim=sr_dim,
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
            phi_orthogonal_init=phi_orthogonal_init,
            phi_rff_bandwidth=phi_rff_bandwidth,
            phi_ensemble_sources=phi_ensemble_sources,
        )
        self._phi_from_trunk = phi_net is None
        if phi_net is None:
            self.phi_head = nn.Linear(trunk_out, sr_dim)
            initialize_layer(weight_initialization_mode, self.phi_head)
        else:
            self.phi_net = phi_net
        self.psi_heads = nn.ModuleList(
            build_mlp_network(
                sizes=[trunk_out, sr_dim],
                activation=activation,
                weight_initialization_mode=weight_initialization_mode,
            )
            for _ in range(num_psi_heads)
        )

    def features(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Shared trunk features of the ``(obs, act)`` pair."""
        return self.trunk(torch.cat([obs, act], dim=-1))

    def phi(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """L2-normalized one-step feature ``phi(s, a)``.

        ``z`` is the shared trunk's features, accepted so a caller that already computed them for
        ``psi`` need not pay for them twice. It is ignored when ``phi`` comes from a frozen map of
        the raw input, which by construction does not read the trunk at all.
        """
        if not self._phi_from_trunk:
            return self.phi_net(torch.cat([obs, act], dim=-1))
        z = self.features(obs, act) if z is None else z
        p = self.phi_head(z)
        return p / (p.norm(dim=-1, keepdim=True) + 1e-8)

    def psi(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Successor features ``psi_i(s, a)``, one ``(B, sr_dim)`` tensor per head."""
        z = self.features(obs, act) if z is None else z
        return [head(z) for head in self.psi_heads]


class SuccessorRepresentationQLinearReadout(Critic):
    """A Q read-out whose weight vector is solved by ridge regression, not by SGD.

    ``Q_i(s, a) = psi_i(s, a)^T w``, where ``psi_i`` are the trunk's successor-feature heads
    selected by ``head_indices`` and ``w`` is a non-learnable buffer refreshed by
    :meth:`RidgeSolvedReadoutWeights.ridge_update`.

    Args:
        obs_space (OmnisafeSpace): Observation space.
        act_space (OmnisafeSpace): Action space.
        trunk (TDRidgeSuccessorRepresentationQTrunk): The shared phi/psi trunk.
        weight_name (str): Name of the trunk buffer to read out (``'w_r'`` or ``'w_c'``).
        head_indices (list of int): Which of the trunk's ``psi`` heads this critic reads out,
            one returned value per entry. The reward critic takes all of them (giving SAC/TD3
            their twin estimates); the cost critic takes head ``0`` only.
        weight_initialization_mode (InitFunction): Weight initialization mode.
    """

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        trunk: TDRidgeSuccessorRepresentationQTrunk,
        weight_name: str,
        head_indices: list[int],
        weight_initialization_mode: InitFunction,
    ) -> None:
        """Initialize an instance of :class:`SuccessorRepresentationQLinearReadout`."""
        super().__init__(
            obs_space,
            act_space,
            hidden_sizes=[],
            activation='identity',
            weight_initialization_mode=weight_initialization_mode,
            num_critics=len(head_indices),
            use_obs_encoder=False,
        )
        self.trunk = trunk
        self._weight_name = weight_name
        self._head_indices = list(head_indices)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> list[torch.Tensor]:
        """Read out ``psi_i(s, a)^T w``, with gradient flowing into ``psi`` only.

        ``w`` is detached so the critic/actor losses never train it: it is a buffer under
        ``readout='ridge'`` (detach is a no-op) and an SGD parameter under ``readout='sgd'``
        (trained solely by :meth:`RidgeSolvedReadoutWeights.regression_loss`).
        """
        psi = self.trunk.psi(obs, act)
        weight = getattr(self.trunk, self._weight_name).detach()
        return [(psi[idx] * weight).sum(-1) for idx in self._head_indices]
