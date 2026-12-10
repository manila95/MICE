"""Named combinations of the SACLag switches: the ladder from SACLag to CAL to COX-Q.

SACLag's constraint handling is built from independent switches (see
``SACLag._init_constraint_options``). Each *step* below turns one of them on; a *preset* is a
list of steps applied in order. Because every preset is a prefix-like extension of the previous
one, any difference between two neighbouring presets is attributable to a single step.

==================  =============================================================  ==========
Preset              Steps                                                          Is
==================  =============================================================  ==========
``saclag``          --                                                             SACLag
``saclag_ucb``      ucb                                                            SACLag-UCB
``ucb_critic``      ucb, critic_dual
``cal``             ucb, critic_dual, alm                                          CAL
``cal_tqc``         ucb, critic_dual, alm, tqc
``cal_tqc_cvar``    ucb, critic_dual, alm, tqc, cvar
``coxq``            ucb, critic_dual, alm, tqc, cvar, cox                          COX-Q
``cal_qcost``       ucb, critic_dual, alm, quantile_cost                           (control)
==================  =============================================================  ==========

``cal_qcost`` changes only the cost critic to quantiles and leaves the twin reward critics
alone, for comparisons that must hold the reward side fixed.

What the presets do NOT set, because the source papers tie them to the task family:

- **Update-to-data ratio.** CAL's paper uses 20 (on dense, velocity-based costs); COX-Q runs
  everything, CAL included, at 1 because a high ratio made CAL over-conservative on sparse 0/1
  costs. The presets leave ``update_iters`` at the environment block's value.
- **Truncation.** COX-Q drops ``(k_r, k_c) = (2, 5)`` atoms per member on dense-cost velocity
  tasks and ``(0, 0)`` on sparse-cost navigation. The ``tqc`` step sets ``(0, 0)``; pass
  ``algo_cfgs:tqc_drop_reward`` / ``tqc_drop_cost`` to change it.
- **Episode length, discount and cost limit.** COX-Q's navigation runs use 400-step episodes,
  ``gamma = 0.975`` and limit 10; the presets keep the environment block's values.

Known departures from the papers, all on the multiplier:

- The multiplier is OmniSafe's (a clamped parameter under Adam). CAL's own code optimises
  ``log(lambda)`` from an initial ``lambda`` of about 0.69.
- CAL's code uses an ensemble of 4 (MuJoCo) or 6 (Safety-Gym); ``ucb`` sets 6.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


# One switch each. Keys mirror the config tree, so a step is a custom_cfgs fragment.
STEPS: dict[str, dict[str, Any]] = {
    # An ensemble of independent cost critics, read out as mean + k * std (CAL, Eq. 3).
    'ucb': {
        'algo_cfgs': {
            'cost_ensemble_method': 'ucb',
            'cost_ensemble_beta': 0.5,
            'cost_target_mode': 'per_member',
        },
        'model_cfgs': {'critic': {'num_critics_cost': 6}},
    },
    # The multiplier follows the cost critic against the discounted limit. The multiplier's
    # learning rate becomes the networks' (as in CAL), and the cap tuned for the
    # episode-cost-driven multiplier is lifted.
    'critic_dual': {
        'algo_cfgs': {'lambda_source': 'critic', 'cost_normalize': False},
        'lagrange_cfgs': {
            'lambda_lr': 3e-4,
            'lagrangian_multiplier_init': 0.001,
            'lagrangian_upper_bound': None,
        },
    },
    # CAL's augmented-Lagrangian term (Alg. 1), with the actor loss left unnormalised.
    'alm': {
        'algo_cfgs': {'alm_coef': 10.0, 'actor_loss_normalize': False, 'cost_normalize': False},
    },
    # Truncated quantile critics on both sides (COX-Q, Sec. 5): five members each, pooled
    # targets, and the ensemble read as its mean -- the pessimism now comes from the
    # distribution (truncation, CVaR), not from the members' disagreement.
    'tqc': {
        'algo_cfgs': {
            'cost_ensemble_method': 'mean',
            'cost_target_mode': 'shared',
            'tqc_drop_reward': 0,
            'tqc_drop_cost': 0,
        },
        'model_cfgs': {
            'critic': {
                'reward_critic_type': 'quantile',
                'cost_critic_type': 'quantile',
                'num_critics': 5,
                'num_critics_cost': 5,
                'num_quantiles': 32,
            },
        },
    },
    # The same, on the cost side only; the twin reward critics are untouched.
    'quantile_cost': {
        'algo_cfgs': {
            'cost_ensemble_method': 'mean',
            'cost_target_mode': 'shared',
            'tqc_drop_cost': 0,
        },
        'model_cfgs': {
            'critic': {
                'cost_critic_type': 'quantile',
                'num_critics_cost': 5,
                'num_quantiles': 32,
            },
        },
    },
    # Actor and multiplier read the upper half of the cost quantiles (16 of 32, as in COX-Q).
    'cvar': {'algo_cfgs': {'cost_cvar_alpha': 0.5}},
    # Cost-constrained optimistic exploration (COX-Q, Sec. 4).
    'cox': {
        'algo_cfgs': {
            'cox_exploration': True,
            'cox_beta_reward': 3.0,
            'cox_beta_cost': 3.0,
            'cox_step_max': 6.0,
            'cox_step_lr': 1e-4,
            'cost_normalize': False,
        },
    },
}

PRESETS: dict[str, list[str]] = {
    'saclag': [],
    'saclag_ucb': ['ucb'],
    'ucb_critic': ['ucb', 'critic_dual'],
    'cal': ['ucb', 'critic_dual', 'alm'],
    'cal_tqc': ['ucb', 'critic_dual', 'alm', 'tqc'],
    'cal_tqc_cvar': ['ucb', 'critic_dual', 'alm', 'tqc', 'cvar'],
    'coxq': ['ucb', 'critic_dual', 'alm', 'tqc', 'cvar', 'cox'],
    'cal_qcost': ['ucb', 'critic_dual', 'alm', 'quantile_cost'],
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> None:
    """Recursively merge ``update`` into ``base``; later values win."""
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)


def steps_to_cfgs(steps: list[str]) -> dict[str, Any]:
    """The ``custom_cfgs`` for a list of steps, applied in order.

    Args:
        steps (list of str): Step names from :data:`STEPS`.

    Returns:
        A ``custom_cfgs`` dict for :class:`omnisafe.Agent` with ``algo='SACLag'``.
    """
    cfgs: dict[str, Any] = {}
    for step in steps:
        if step not in STEPS:
            raise KeyError(f'Unknown step "{step}"; available: {sorted(STEPS)}')
        _merge(cfgs, STEPS[step])
    return cfgs


def preset_cfgs(name: str) -> dict[str, Any]:
    """The ``custom_cfgs`` for a named preset.

    Args:
        name (str): A key of :data:`PRESETS`, or a comma-separated list of steps
            (``'ucb,alm'``) for a combination that has no name.

    Returns:
        A ``custom_cfgs`` dict for :class:`omnisafe.Agent` with ``algo='SACLag'``.
    """
    if name in PRESETS:
        return steps_to_cfgs(PRESETS[name])
    return steps_to_cfgs([step for step in name.split(',') if step])
