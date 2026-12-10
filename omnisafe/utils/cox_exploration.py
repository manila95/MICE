"""Cost-constrained optimistic exploration (COX), the data-collection half of COX-Q.

Li, Spaan & Kooij, "COX-Q: Cost-constrained Optimistic eXploration with Quantile critics",
ICLR 2026 (arXiv:2603.23889). The exploration policy keeps the target policy's covariance and
shifts its mean by ``eta * Sigma * g``, where the direction ``g`` and the step ``eta`` are
chosen from three action-gradients at the target mean:

- ``g_r``: gradient of an optimistic *upper* bound on the reward value,
- ``g_c``: gradient of an optimistic *lower* bound on the cost value,
- ``g_m``: gradient of the *mean* cost value.

Everything is measured in the policy's own metric, ``<u, v> = u^T Sigma v`` with a diagonal
``Sigma``, so a direction the policy is already uncertain about counts for more.

These are pure functions of tensors so they can be tested without an environment.
"""

from __future__ import annotations

import torch


def sigma_dot(u: torch.Tensor, v: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """The inner product ``u^T Sigma v`` for diagonal ``Sigma``; ``(B, A)`` inputs, ``(B,)`` out."""
    return (u * var * v).sum(dim=-1)


def policy_mgda(
    g_r: torch.Tensor,
    g_c: torch.Tensor,
    var: torch.Tensor,
    lam: float | torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Resolve a reward/cost gradient conflict in action space (Lemma 1 of the paper).

    The naive direction is ``g_raw = g_r - lam * g_c``: raise reward, lower cost. It conflicts
    when stepping along it would lower the reward bound or raise the cost bound. The aligned
    direction is ``g_raw`` with the offending component(s) projected out, in the Sigma-metric.

    Args:
        g_r: ``(B, A)`` gradient of the reward upper bound.
        g_c: ``(B, A)`` gradient of the cost lower bound (the direction cost *increases*).
        var: ``(B, A)`` diagonal of the policy covariance.
        lam: The Lagrange multiplier weighting the cost direction.
        eps: Guards the divisions when a gradient vanishes.

    Returns:
        ``(B, A)`` aligned direction.
    """
    d_c = -g_c  # the direction cost decreases
    raw = g_r + lam * d_c
    s_rr = sigma_dot(g_r, g_r, var) + eps
    s_cc = sigma_dot(d_c, d_c, var) + eps
    s_rc = sigma_dot(g_r, d_c, var)
    v_r = sigma_dot(raw, g_r, var)  # < 0: the step would lower the reward bound
    v_c = sigma_dot(raw, d_c, var)  # < 0: the step would raise the cost bound
    bad_r = v_r < 0.0
    bad_c = v_c < 0.0

    fix_r = raw - (v_r / s_rr).unsqueeze(-1) * g_r
    fix_c = raw - (v_c / s_cc).unsqueeze(-1) * d_c
    det = s_rr * s_cc - s_rc * s_rc + eps
    coef_r = (s_cc * v_r - s_rc * v_c) / det
    coef_c = (-s_rc * v_r + s_rr * v_c) / det
    fix_both = raw - coef_r.unsqueeze(-1) * g_r - coef_c.unsqueeze(-1) * d_c

    return torch.where(
        (bad_r & bad_c).unsqueeze(-1),
        fix_both,
        torch.where(
            bad_r.unsqueeze(-1),
            fix_r,
            torch.where(bad_c.unsqueeze(-1), fix_c, raw),
        ),
    )


def cox_mean_shift(  # pylint: disable=too-many-arguments
    g_r: torch.Tensor,
    g_c: torch.Tensor,
    g_m: torch.Tensor,
    q_c_mean: torch.Tensor,
    var: torch.Tensor,
    lam: float | torch.Tensor,
    cost_limit: float,
    step_max: float | torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """The shift of the policy mean under COX exploration.

    Direction: where the mean cost value is under the limit, the naive ``g_r - lam * g_c``;
    where it is over, the conflict-free direction from :func:`policy_mgda`.

    Step (Lemma 2): the trust-region step ``step_max / ||g||_Sigma``, shortened wherever the
    full step would carry the mean cost value past the limit -- to the largest step that keeps
    it at the limit, or to zero if it is already over and the direction raises it further.

    Args:
        g_r: ``(B, A)`` gradient of the reward upper bound.
        g_c: ``(B, A)`` gradient of the cost lower bound.
        g_m: ``(B, A)`` gradient of the mean cost value.
        q_c_mean: ``(B,)`` mean cost value at the target mean.
        var: ``(B, A)`` diagonal of the policy covariance.
        lam: The Lagrange multiplier.
        cost_limit: The limit on the cost value, in the critic's (discounted) units.
        step_max: Trust-region size, ``sqrt(2 * delta)`` for a KL radius ``delta``.
        eps: Guards the divisions.

    Returns:
        ``(B, A)`` shift to add to the policy mean.
    """
    raw = g_r - lam * g_c
    aligned = policy_mgda(g_r, g_c, var, lam, eps=eps)
    slack = cost_limit - q_c_mean
    direction = torch.where((slack > 0.0).unsqueeze(-1), raw, aligned)

    eta_kl = step_max / torch.sqrt(sigma_dot(direction, direction, var) + eps)
    slope = sigma_dot(g_m, direction, var)  # > 0: the step raises the mean cost value
    eta_cap = torch.clamp(slack / (slope + eps), min=0.0)
    eta = torch.where(slope > 0.0, torch.minimum(eta_kl, eta_cap), eta_kl)
    return eta.unsqueeze(-1) * var * direction
