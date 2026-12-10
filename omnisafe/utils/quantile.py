"""Quantile-critic helpers for the off-policy distributional critics.

Three pieces, each used by both the reward and the cost side:

- :func:`quantile_huber_loss` -- the quantile-regression Huber loss (Dabney et al. 2018).
- :func:`truncated_atoms` -- the TQC target (Kuznetsov et al. 2020): pool every member's
  atoms, sort, and drop some from one end.
- :func:`cvar_head` -- a risk-sensitive scalar read-out of one member's quantiles.

The reward/cost asymmetry lives in the ``side`` argument of :func:`truncated_atoms`. TQC drops
the *top* atoms of a reward critic, because the actor chases high reward estimates and so
overestimation is the exploitable error. A cost critic is exploited in the opposite direction --
the actor chases *low* cost estimates -- so COX-Q (Li, Spaan & Kooij, ICLR 2026) drops the
*bottom* atoms instead.
"""

from __future__ import annotations

import torch


def quantile_huber_loss(
    current: torch.Tensor,
    target: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Quantile-regression Huber loss between predicted quantiles and target atoms.

    Args:
        current: ``(B, M)`` predicted quantiles; head ``m`` is the quantile at level
            ``(m + 0.5) / M``.
        target: ``(B, K)`` target atoms. No gradient is taken through them.
        kappa: Huber threshold.

    Returns:
        The scalar loss, averaged over the batch, the ``M`` heads and the ``K`` atoms.
    """
    num_quantiles = current.shape[-1]
    tau = (
        torch.arange(num_quantiles, dtype=current.dtype, device=current.device) + 0.5
    ) / num_quantiles
    delta = target.detach()[:, None, :] - current[:, :, None]  # (B, M, K)
    abs_delta = delta.abs()
    huber = torch.where(
        abs_delta > kappa,
        kappa * (abs_delta - 0.5 * kappa),
        0.5 * delta.pow(2),
    )
    weight = (tau[None, :, None] - (delta.detach() < 0).to(current.dtype)).abs()
    return (weight * huber).mean()


def truncated_atoms(
    member_quantiles: list[torch.Tensor],
    drop_per_member: int,
    side: str,
) -> torch.Tensor:
    """Pool the members' atoms, sort them, and drop ``drop_per_member`` per member from one end.

    Args:
        member_quantiles: One ``(B, M)`` tensor per ensemble member.
        drop_per_member: Atoms dropped per member, so ``drop_per_member * len(members)`` in
            total, as in TQC. ``0`` keeps every atom.
        side: ``'top'`` drops the largest atoms (reward: counters overestimation); ``'bottom'``
            drops the smallest (cost: counters underestimation).

    Returns:
        ``(B, K)`` sorted atoms, ``K = len(members) * (M - drop_per_member)``.
    """
    if side not in ('top', 'bottom'):
        raise ValueError(f"side must be 'top' or 'bottom', got {side!r}")
    atoms, _ = torch.cat(member_quantiles, dim=-1).sort(dim=-1)
    drop = int(drop_per_member) * len(member_quantiles)
    if drop < 0 or drop >= atoms.shape[-1]:
        raise ValueError(
            f'cannot drop {drop} of {atoms.shape[-1]} pooled atoms '
            f'({drop_per_member} per member, {len(member_quantiles)} members)',
        )
    if drop == 0:
        return atoms
    return atoms[..., :-drop] if side == 'top' else atoms[..., drop:]


def cvar_head(quantiles: torch.Tensor, alpha: float) -> torch.Tensor:
    """Mean of the upper ``alpha`` fraction of one member's quantiles.

    For a cost return this is the conditional value at risk: the expected cost in the worst
    ``alpha`` share of outcomes. ``alpha = 1`` is the plain mean; smaller is more risk-averse.
    The quantiles are sorted first, so the read-out does not depend on the heads having learned
    a monotone order.

    Args:
        quantiles: ``(B, M)`` quantiles of one member.
        alpha: Fraction of the upper tail to average, in ``(0, 1]``.

    Returns:
        ``(B,)`` read-out.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f'alpha must be in (0, 1], got {alpha}')
    num_quantiles = quantiles.shape[-1]
    keep = max(1, int(round(alpha * num_quantiles)))
    if keep >= num_quantiles:
        return quantiles.mean(dim=-1)
    ordered, _ = quantiles.sort(dim=-1)
    return ordered[..., num_quantiles - keep:].mean(dim=-1)
