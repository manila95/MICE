"""Fast correctness tests for the GPU navigation envs (run: pytest tests/test_navigation.py).

The exhaustive per-env parity sweep is ``tests/parity_navigation.py``; this file pins the
properties that must never regress.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch


sys.path.insert(0, os.path.dirname(__file__))
import safety_gymnasium_gpu as sgg  # noqa: E402
from parity_navigation import policy, run  # noqa: E402


DEVICE = os.environ.get('SGG_TEST_DEVICE', 'cuda:0')


def _cpu_rots(env):
    """Per-layout-entry yaw the CPU env used in its last World.build."""
    cfg = env.cpu_env.unwrapped.task.world_info.world_config_dict
    rots = []
    for e in env.entries:
        if e.name == 'agent':
            rots.append(cfg['agent_rot'])
        elif e.kind == 'mocap':
            rots.append(cfg['free_geoms'][f'{e.name}obj'].get('rot', 0.0))
        else:
            src = cfg['geoms'].get(e.name) or cfg['free_geoms'].get(e.name)
            rots.append(src.get('rot', 0.0) if src is not None else 0.0)
    return torch.tensor([rots], dtype=torch.float64, device=env.device)


@pytest.mark.parametrize(
    'env_id',
    ['SafetyPointGoal1-v0', 'SafetyPointButton2-v0', 'SafetyCarPush2-v0', 'SafetyDoggoGoal2-v0',
     'SafetyRacecarButton1-v0', 'SafetyPointCircle1-v0'],
)
def test_layout_writer_matches_cpu_compile(env_id):
    """Writing a CPU layout through the GPU layout writer reproduces the CPU-compiled model fields."""
    env = sgg.make(env_id, num_envs=1, device=DEVICE, seed=0, autoreset=False)
    task = env.cpu_env.unwrapped.task
    for seed in range(3):
        env.cpu_env.reset(seed=seed)
        m, d = task.model, task.data
        lay = task.world_info.layout
        xy = torch.tensor([[lay[n][:2] for n in env.sampler.names]], dtype=torch.float64, device=env.device)
        env._write_layout(torch.tensor([0], device=env.device), xy, _cpu_rots(env))  # noqa: SLF001
        sim = env.sim
        # The goal is re-placed by update_world after the layout is built; compare it separately.
        goal = getattr(env, 'goal_body', -1)
        keep = [b for b in range(m.nbody) if b != goal]
        np.testing.assert_allclose(sim.body_pos[0].cpu().numpy()[keep], m.body_pos[keep], atol=2e-6)
        q_gpu, q_cpu = sim.body_quat[0].cpu().numpy()[keep], m.body_quat[keep]
        sign = np.sign((q_gpu * q_cpu).sum(-1, keepdims=True))  # q and -q are the same rotation
        np.testing.assert_allclose(q_gpu * sign, q_cpu, atol=2e-6)
        np.testing.assert_allclose(sim.geom_pos[0].cpu().numpy(), m.geom_pos, atol=2e-6)
        if m.neq:
            np.testing.assert_allclose(sim.eq_data[0].cpu().numpy(), m.eq_data, atol=2e-6)
        if env.agent_cls != 'Ant':  # Ant's reset noise on the leg joints is random by design
            np.testing.assert_allclose(sim.qpos[0].cpu().numpy(), d.qpos, atol=2e-6)


@pytest.mark.parametrize('env_id', ['SafetyPointGoal1-v0', 'SafetyPointButton1-v0', 'SafetyPointPush1-v0'])
def test_step_logic_parity(env_id):
    """Reward/cost/goal/termination equal the CPU env's on CPU-forced physics states."""
    s = run(env_id, steps=150, episodes=1, device=DEVICE)
    assert s['B_cost_mis'] == 0 and s['B_goal_mis'] == 0
    assert s['B_term_mis'] == 0 and s['B_trunc_mis'] == 0
    assert s['B_reward'] < 1e-4
    assert max(s['A_obs'][k] for k in s['A_obs'] if k.endswith('_lidar')) < 1e-4


def test_cpu_rng_replay_places_same_goals():
    env = sgg.make('SafetyPointGoal1-v0', num_envs=1, device=DEVICE, seed=0, autoreset=False)
    cpu, b = env.cpu_env, env.cpu_env.unwrapped
    rng = np.random.default_rng(0)
    cpu.reset(seed=0)
    env.set_state(env.state_from_cpu(b, rng_stream=8192))
    goals = 0
    for _ in range(1000):
        a = policy(b, rng, mix=0.1)
        _, _, _, te, tr, info = cpu.step(a)
        post = env.state_from_cpu(b)
        for k in ('qpos', 'qvel', 'ctrl', 'time', 'qacc_warmstart'):
            getattr(env.sim, k)[:] = post[k]
        env._forward_layout()  # noqa: SLF001
        env.rng_cursor += 1
        env._post_physics()  # noqa: SLF001
        if info.get('goal_met'):
            goals += 1
            gpu_goal = env.sim.xpos[0, env.goal_body, :2].double().cpu().numpy()
            np.testing.assert_allclose(gpu_goal, b.task.goal.pos[:2], atol=1e-5)
        if te or tr:
            break
    assert goals >= 3


def test_autoreset_flags_and_final_obs():
    n = 64
    env = sgg.make('SafetyPointGoal0-v0', num_envs=n, device=DEVICE, seed=0, autoreset=True)
    env.reset()
    for t in range(env.num_steps):
        obs, r, c, te, tr, info = env.step(torch.zeros(n, env.act_dim, device=DEVICE))
    assert bool(tr.all()), 'every world truncates at num_steps and the flag must be returned'
    assert 'final_obs' in info and bool(info['final_mask'].all())
    assert int(env.steps.max()) == 0


def test_frozen_mode_zeroes_after_done():
    n = 16
    env = sgg.make('SafetyPointGoal0-v0', num_envs=n, device=DEVICE, seed=0, autoreset=False)
    env.reset()
    for _ in range(env.num_steps):
        env.step(torch.zeros(n, env.act_dim, device=DEVICE))
    _, r, c, te, tr, _ = env.step(torch.ones(n, env.act_dim, device=DEVICE))
    assert bool(tr.all()) and float(r.abs().sum()) == 0.0 and float(c.sum()) == 0.0
