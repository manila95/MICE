"""Tests for the switches that turn SACLag into CAL and COX-Q.

Run either way -- ``pytest tests/test_cal_coxq.py`` or ``python tests/test_cal_coxq.py``.

The pieces are tested where a wrong sign would not show up in a training curve:

* **direction.** Every pessimism device here has a reward version and a mirrored cost version.
  Truncating the wrong end of the atoms, or adding the ensemble spread where it should be
  subtracted, still trains -- it just biases the cost estimate the unsafe way. Each direction is
  pinned explicitly.
* **independence.** CAL's ensemble is only an uncertainty estimate while its members bootstrap
  from themselves. ``cost_target_mode: per_member`` is tested by perturbing one target member
  and checking that no other member's gradient moves.
* **geometry.** The exploration shift is checked against the properties its two lemmas promise:
  the aligned direction does not lower the reward bound or raise the cost bound, the step has
  the trust-region length, and it stops where the mean cost would cross the limit.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch
from gymnasium import spaces

from omnisafe.algorithms.off_policy.ddpg import DDPG
from omnisafe.algorithms.off_policy.sac_lag import discounted_limit_scale
from omnisafe.models.critic.critic_builder import CriticBuilder
from omnisafe.utils.config import get_default_kwargs_yaml
from omnisafe.utils.cox_exploration import cox_mean_shift, policy_mgda, sigma_dot
from omnisafe.utils.critic_ensemble import aggregate
from omnisafe.utils.offpolicy_presets import PRESETS, STEPS, preset_cfgs
from omnisafe.utils.quantile import cvar_head, quantile_huber_loss, truncated_atoms


OBS_DIM, ACT_DIM, BATCH = 5, 2, 16


# --------------------------------------------------------------------------- read-outs


def test_ensemble_readouts_are_conservative_for_cost():
    raw = torch.tensor([[1.0, 4.0], [3.0, 0.0], [2.0, 2.0]])  # (members, batch)
    mean, std = raw.mean(0), raw.std(0)
    assert torch.allclose(aggregate(raw, 'mean', 'c', 9.9), mean)
    assert torch.allclose(aggregate(raw, 'ucb', 'c', 0.5), mean + 0.5 * std)
    # The same rule on the reward side is pessimistic the other way.
    assert torch.allclose(aggregate(raw, 'ucb', 'r', 0.5), mean - 0.5 * std)
    assert torch.allclose(aggregate(raw, 'cdq', 'c', 0.0), raw.max(0).values)


def test_cvar_head_is_the_upper_tail_mean_and_ignores_head_order():
    q = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    assert torch.allclose(cvar_head(q, 1.0), torch.tensor([1.5]))
    assert torch.allclose(cvar_head(q, 0.5), torch.tensor([2.5]))
    assert torch.allclose(cvar_head(q, 0.25), torch.tensor([3.0]))
    shuffled = q[:, [2, 0, 3, 1]]
    assert torch.allclose(cvar_head(shuffled, 0.5), torch.tensor([2.5]))
    with pytest.raises(ValueError):
        cvar_head(q, 0.0)


def test_truncation_drops_opposite_ends_for_reward_and_cost():
    members = [torch.tensor([[0.0, 3.0, 6.0]]), torch.tensor([[1.0, 4.0, 7.0]])]
    full = truncated_atoms(members, 0, 'top')
    assert full.tolist() == [[0.0, 1.0, 3.0, 4.0, 6.0, 7.0]]
    reward = truncated_atoms(members, 1, 'top')
    cost = truncated_atoms(members, 1, 'bottom')
    # One atom per member, so two in total, from the stated end.
    assert reward.tolist() == [[0.0, 1.0, 3.0, 4.0]]
    assert cost.tolist() == [[3.0, 4.0, 6.0, 7.0]]
    # The point of the asymmetry: reward targets go down, cost targets go up.
    assert reward.mean() < full.mean() < cost.mean()
    with pytest.raises(ValueError):
        truncated_atoms(members, 3, 'bottom')


def test_quantile_huber_loss_matches_a_hand_computation():
    # One sample, two heads (tau = 0.25, 0.75), two atoms.
    current = torch.tensor([[0.0, 2.0]])
    target = torch.tensor([[1.0, 5.0]])
    # delta[m, k] = target_k - current_m = [[1, 5], [-1, 3]]; huber (kappa=1) = [[.5, 4.5], [.5, 2.5]]
    # weight = |tau_m - 1{delta<0}| = [[.25, .25], [.25, .75]]
    expected = (0.25 * 0.5 + 0.25 * 4.5 + 0.25 * 0.5 + 0.75 * 2.5) / 4
    assert torch.isclose(quantile_huber_loss(current, target), torch.tensor(expected))


def test_quantile_huber_loss_recovers_the_quantiles_of_the_target():
    torch.manual_seed(0)
    samples = torch.rand(1, 4000) * 10.0  # uniform on [0, 10]
    current = torch.zeros(1, 4, requires_grad=True)
    opt = torch.optim.Adam([current], lr=0.05)
    for _ in range(1500):
        opt.zero_grad()
        quantile_huber_loss(current, samples, kappa=0.01).backward()
        opt.step()
    # Heads sit at levels 1/8, 3/8, 5/8, 7/8 of a uniform on [0, 10].
    assert torch.allclose(current.detach(), torch.tensor([[1.25, 3.75, 6.25, 8.75]]), atol=0.15)


# --------------------------------------------------------------------------- critics


def _spaces():
    obs = spaces.Box(-1.0, 1.0, (OBS_DIM,), dtype=np.float32)
    act = spaces.Box(-1.0, 1.0, (ACT_DIM,), dtype=np.float32)
    return obs, act


def _critic(kind: str, members: int, quantiles: int = 8):
    obs, act = _spaces()
    return CriticBuilder(
        obs_space=obs,
        act_space=act,
        hidden_sizes=[16],
        num_critics=members,
        num_quantiles=quantiles,
    ).build_critic(kind)


def test_quantile_critic_forward_is_the_mean_of_its_quantiles():
    torch.manual_seed(0)
    critic = _critic('q_quantile', members=3, quantiles=8)
    obs, act = torch.randn(BATCH, OBS_DIM), torch.randn(BATCH, ACT_DIM)
    quantiles = critic.quantiles(obs, act)
    values = critic(obs, act)
    assert len(quantiles) == len(values) == 3
    assert quantiles[0].shape == (BATCH, 8) and values[0].shape == (BATCH,)
    for q, v in zip(quantiles, values):
        assert torch.allclose(q.mean(-1), v)


def _loss_harness(kind: str, mode: str, members: int = 3, **algo):
    """A stand-in for the algorithm, carrying only what ``_cost_critic_loss`` reads."""
    torch.manual_seed(0)
    critic, target = _critic(kind, members), _critic(kind, members)
    cfgs = SimpleNamespace(
        gamma=0.9,
        cost_target_mode=mode,
        cost_ensemble_method=algo.pop('method', 'ucb'),
        cost_ensemble_beta=0.5,
        cost_cvar_alpha=1.0,
        tqc_drop_cost=algo.pop('drop', 0),
    )
    stub = SimpleNamespace(
        _cfgs=SimpleNamespace(algo_cfgs=cfgs),
        _actor_critic=SimpleNamespace(cost_critic=critic, target_cost_critic=target),
    )
    stub._aggregate_cost_q = lambda values: DDPG._aggregate_cost_q(stub, values)
    stub._cost_members = lambda c, o, a: DDPG._cost_members(stub, c, o, a)
    batch = (
        torch.randn(BATCH, OBS_DIM),
        torch.randn(BATCH, ACT_DIM),
        torch.rand(BATCH),
        torch.zeros(BATCH),
        torch.randn(BATCH, OBS_DIM),
        torch.randn(BATCH, ACT_DIM),
    )
    return stub, critic, target, batch


def _member_grads(stub, critic, batch):
    critic.zero_grad()
    DDPG._cost_critic_loss(stub, *batch).backward()
    return [
        torch.cat([p.grad.flatten().clone() for p in net.parameters()]) for net in critic.net_lst
    ]


@pytest.mark.parametrize('kind', ['q', 'q_quantile'])
def test_per_member_targets_keep_the_ensemble_members_independent(kind):
    stub, critic, target, batch = _loss_harness(kind, 'per_member')
    before = _member_grads(stub, critic, batch)
    with torch.no_grad():
        for p in target.net_lst[0].parameters():
            p.add_(0.5)
    after = _member_grads(stub, critic, batch)
    # Only the member whose own target moved sees a different gradient.
    assert not torch.allclose(before[0], after[0])
    assert torch.allclose(before[1], after[1]) and torch.allclose(before[2], after[2])


@pytest.mark.parametrize('kind', ['q', 'q_quantile'])
def test_shared_targets_couple_the_ensemble_members(kind):
    stub, critic, target, batch = _loss_harness(kind, 'shared')
    before = _member_grads(stub, critic, batch)
    with torch.no_grad():
        for p in target.net_lst[0].parameters():
            p.add_(0.5)
    after = _member_grads(stub, critic, batch)
    assert not torch.allclose(before[1], after[1]) and not torch.allclose(before[2], after[2])


def test_default_cost_loss_is_the_single_critic_td_error():
    """With one member and the default mode the loss is the plain SACLag TD loss."""
    stub, critic, target, batch = _loss_harness('q', 'shared', members=1, method='none')
    obs, act, cost, done, next_obs, next_act = batch
    with torch.no_grad():
        td_target = cost + 0.9 * (1 - done) * target(next_obs, next_act)[0]
    expected = torch.nn.functional.mse_loss(critic(obs, act)[0], td_target)
    assert torch.isclose(DDPG._cost_critic_loss(stub, *batch), expected)


def test_dropping_bottom_atoms_raises_the_quantile_cost_target():
    """The cost critic is pulled up, not down, by truncation."""
    values = []
    for drop in (0, 3):
        stub, critic, _, batch = _loss_harness('q_quantile', 'shared', drop=drop, method='mean')
        opt = torch.optim.Adam(critic.parameters(), lr=0.01)
        for _ in range(300):
            opt.zero_grad()
            DDPG._cost_critic_loss(stub, *batch).backward()
            opt.step()
        with torch.no_grad():
            values.append(DDPG._cost_q(stub, critic, batch[0], batch[1]).mean().item())
    assert values[1] > values[0]


# --------------------------------------------------------------------------- constraint


def test_discounted_limit_scale():
    # The Safety-Gymnasium default: 1000 steps at gamma 0.99 puts a limit of 25 near 2.5.
    assert abs(25.0 * discounted_limit_scale(0.99, 1000) - 2.4999) < 1e-3
    # A constant per-step cost d/T has discounted value d * scale by construction.
    gamma, horizon, limit = 0.9, 7, 3.0
    stream = sum((limit / horizon) * gamma**t for t in range(horizon))
    assert abs(limit * discounted_limit_scale(gamma, horizon) - stream) < 1e-9
    assert discounted_limit_scale(1.0, 50) == 1.0


# --------------------------------------------------------------------------- exploration


def _random_gradients(seed: int, batch: int = 64, dim: int = 3):
    torch.manual_seed(seed)
    return (
        torch.randn(batch, dim),
        torch.randn(batch, dim),
        torch.randn(batch, dim),
        torch.rand(batch, dim) + 0.1,
    )


def test_policy_mgda_leaves_a_conflict_free_direction_alone():
    g_r = torch.tensor([[1.0, 0.0]])
    g_c = torch.tensor([[0.0, 1.0]])  # cost rises along +y; reward along +x: no conflict
    var = torch.ones(1, 2)
    assert torch.allclose(policy_mgda(g_r, g_c, var, 2.0), g_r - 2.0 * g_c, atol=1e-6)


def test_policy_mgda_removes_the_conflicting_component():
    g_r, g_c, _, var = _random_gradients(0, batch=2048)
    seen = {'reward': 0, 'cost': 0, 'none': 0}
    # A large multiplier makes the naive step sacrifice reward; a small one, cost.
    for lam in (5.0, 0.2):
        raw = g_r - lam * g_c
        aligned = policy_mgda(g_r, g_c, var, lam)
        v_r = sigma_dot(raw, g_r, var)
        v_c = sigma_dot(raw, -g_c, var)
        hurts_r, hurts_c = v_r < 0, v_c < 0
        seen['reward'] += int(hurts_r.sum())
        seen['cost'] += int(hurts_c.sum())
        seen['none'] += int((~hurts_r & ~hurts_c).sum())
        # Whichever bound the naive step would have hurt, the aligned step leaves flat ...
        assert sigma_dot(aligned, g_r, var)[hurts_r].abs().max() < 1e-3
        assert sigma_dot(aligned, -g_c, var)[hurts_c].abs().max() < 1e-3
        # ... and it never hurts the other one.
        assert (sigma_dot(aligned, g_r, var) > -1e-3).all()
        assert (sigma_dot(aligned, -g_c, var) > -1e-3).all()
        untouched = ~hurts_r & ~hurts_c
        assert torch.allclose(aligned[untouched], raw[untouched], atol=1e-5)
    assert all(count > 0 for count in seen.values()), seen


def test_cox_shift_has_trust_region_length_when_cost_allows():
    g_r, g_c, g_m, var = _random_gradients(1)
    step = 2.0
    # Far under the limit and with a mean-cost gradient opposing the step: nothing shortens it.
    shift = cox_mean_shift(g_r, g_c, -(g_r - g_c), torch.zeros(64), var, 1.0, 100.0, step)
    length = torch.sqrt((shift.pow(2) / var).sum(-1))  # sqrt(shift^T Sigma^-1 shift)
    assert torch.allclose(length, torch.full((64,), step), atol=1e-3)


def test_cox_shift_stops_at_the_cost_limit():
    g_r, g_c, g_m, var = _random_gradients(2, batch=512)
    limit, step = 1.0, 6.0
    q_c = torch.rand(512) * 2.0  # half under the limit, half over
    shift = cox_mean_shift(g_r, g_c, g_m, q_c, var, 1.0, limit, step)
    predicted = q_c + (g_m * shift).sum(-1)  # first-order mean cost after the shift
    under = q_c < limit
    # Under the limit, the shift never carries the mean cost value past it ...
    assert (predicted[under] <= limit + 1e-4).all()
    # ... and over it, the shift never makes it worse.
    assert (predicted[~under] <= q_c[~under] + 1e-4).all()
    assert shift.abs().sum() > 0


# --------------------------------------------------------------------------- presets


def _flatten(tree: dict, prefix: str = '') -> dict:
    flat = {}
    for key, value in tree.items():
        path = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(_flatten(value, f'{path}:'))
        else:
            flat[path] = value
    return flat


def test_every_preset_key_exists_in_the_saclag_defaults():
    """A key with no default is rejected by recursive_check_config before training starts."""
    defaults = _flatten(get_default_kwargs_yaml('SACLag', 'SafetyPointGoal1-v0', 'off-policy').todict())
    for step, fragment in STEPS.items():
        for key in _flatten(fragment):
            assert key in defaults, f'step {step!r} sets {key}, which SACLag.yaml does not declare'


def test_presets_form_a_ladder():
    ladder = ['saclag', 'saclag_ucb', 'ucb_critic', 'cal', 'cal_tqc', 'cal_tqc_cvar', 'coxq']
    for lower, upper in zip(ladder, ladder[1:]):
        assert PRESETS[upper][:-1] == PRESETS[lower], f'{upper} is not {lower} plus one step'
    assert preset_cfgs('saclag') == {}
    cal = preset_cfgs('cal')['algo_cfgs']
    assert cal['cost_ensemble_method'] == 'ucb' and cal['cost_target_mode'] == 'per_member'
    assert cal['lambda_source'] == 'critic' and cal['alm_coef'] == 10.0
    # A later step overrides an earlier one: the quantile critics replace the UCB read-out.
    assert preset_cfgs('coxq')['algo_cfgs']['cost_ensemble_method'] == 'mean'
    assert preset_cfgs('ucb,alm') == preset_cfgs('ucb,alm,')
    with pytest.raises(KeyError):
        preset_cfgs('no_such_step')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
