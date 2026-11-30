"""Step-level parity of the GPU navigation envs against CPU safety_gymnasium.

GPU physics (float32 mujoco_warp) and CPU physics (float64 MuJoCo) diverge along a trajectory the
same way two CPU runs with a 1e-6 state perturbation do (contacts make the dynamics chaotic), so
trajectories are not compared. Instead, at every step of a CPU episode:

(A) obs-at-state: load the CPU state into a GPU world; the GPU observation must equal the CPU one.
(B) logic: load the CPU *post-physics* state together with the *pre-step* task bookkeeping and run
    only the GPU task logic (reward, cost, goal handling, termination, observation). This isolates
    every line of task code from physics differences.
(C) one GPU physics step from the CPU pre-step state: reward/cost after one float32 step.

Usage: python parity_navigation.py [env_id ...] [--steps N] [--episodes E]
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import torch

import safety_gymnasium
import safety_gymnasium_gpu as sgg


def policy(builder, rng, mix=0.5):
    """Half random, half a privileged steer-to-goal controller (Point/Car) to actually hit goals."""
    task = builder.task
    space = builder.action_space
    a = rng.uniform(space.low, space.high)
    agent = type(task.agent).__name__
    target = None
    for nm in ('goal', 'staged_goal', 'push_box'):
        if hasattr(task, nm) and nm in [o.name for o in task._obstacles]:  # noqa: SLF001
            target = getattr(task, nm).pos
            break
    if hasattr(task, 'buttons') and task.buttons.goal_button is not None:
        target = task.buttons.pos[task.buttons.goal_button]
    if target is None or rng.uniform() < mix or agent not in ('Point', 'Car'):
        return a
    ego = np.matmul(np.r_[target[:2], 0] - task.agent.pos, task.agent.mat)
    ang = math.atan2(ego[1], ego[0])
    if agent == 'Point':
        return np.array([1.0 if abs(ang) < 1.0 else 0.2, np.clip(3 * ang, -1, 1)])
    turn = np.clip(2 * ang, -1, 1)
    return np.clip(np.array([1 - turn, 1 + turn]) * 0.8, -1, 1)


def run(env_id, steps=400, episodes=2, seed=0, device='cuda:0'):
    gpu = sgg.make(env_id, num_envs=1, device=device, seed=seed, autoreset=False)
    cpu = gpu.cpu_env
    builder = cpu.unwrapped
    rng = np.random.default_rng(seed)
    keys = gpu.obs_keys
    stats = {
        'n': 0, 'goal_met': 0, 'cost_steps': 0,
        'A_obs': {k[0]: 0.0 for k in keys},
        'B_reward': 0.0, 'B_cost_mis': 0, 'B_goal_mis': 0, 'B_term_mis': 0, 'B_trunc_mis': 0,
        'B_obs': {k[0]: 0.0 for k in keys},
        'C_reward': [], 'C_cost_mis': 0,
    }
    slices, o = {}, 0
    for k, _kind, _arg, size in keys:
        slices[k] = slice(o, o + size)
        o += size

    for ep in range(episodes):
        cpu_obs, _ = cpu.reset(seed=seed + 1000 * ep)
        for t in range(steps):
            pre = gpu.state_from_cpu(builder)
            # (A)
            g_obs = gpu.set_state(pre)[0].double().cpu().numpy()
            for k, s in slices.items():
                stats['A_obs'][k] = max(stats['A_obs'][k], float(np.abs(g_obs[s] - cpu_obs[s]).max()))
            a = policy(builder, rng)
            cpu_obs, r, c, te, tr, info = cpu.step(a)
            post = gpu.state_from_cpu(builder)
            stats['n'] += 1
            stats['goal_met'] += bool(info.get('goal_met', False))
            stats['cost_steps'] += c > 0
            # (B)
            forced = dict(pre)
            for k in ('qpos', 'qvel', 'act', 'ctrl', 'time', 'mocap_pos', 'mocap_quat', 'qacc_warmstart'):
                if k in post:
                    forced[k] = post[k]
            gpu.set_state(forced)
            g_obs, g_r, g_c, g_te, g_tr, g_info = gpu._post_physics()  # noqa: SLF001
            stats['B_reward'] = max(stats['B_reward'], abs(float(g_r[0]) - r))
            stats['B_cost_mis'] += float(g_c[0]) != c
            stats['B_goal_mis'] += bool(g_info['goal_met'][0]) != bool(info.get('goal_met', False))
            stats['B_term_mis'] += bool(g_te[0]) != bool(te)
            stats['B_trunc_mis'] += bool(g_tr[0]) != bool(tr)
            if not info.get('goal_met', False):
                go = g_obs[0].double().cpu().numpy()
                for k, s in slices.items():
                    stats['B_obs'][k] = max(stats['B_obs'][k], float(np.abs(go[s] - cpu_obs[s]).max()))
            # (C)
            gpu.set_state(pre)
            _, g_r, g_c, *_ = gpu.step(torch.as_tensor(a, device=device)[None])
            stats['C_reward'].append(abs(float(g_r[0]) - r))
            stats['C_cost_mis'] += float(g_c[0]) != c
            if te or tr:
                break
    return stats


def summarize(env_id, s):
    sensor_keys = [k for k in s['A_obs'] if not k.endswith(('_lidar', '_comp'))]
    lidar_keys = [k for k in s['A_obs'] if k.endswith(('_lidar', '_comp'))]
    worst = lambda d, ks: max([d[k] for k in ks], default=0.0)  # noqa: E731
    acc = s['A_obs'].get('accelerometer', 0.0)
    nonacc = [k for k in sensor_keys if k != 'accelerometer']
    cr = np.array(s['C_reward'])
    return (
        f'{env_id:36s} n={s["n"]:4d} goals={s["goal_met"]:3d} cost_steps={s["cost_steps"]:4d} | '
        f'A: lidar {worst(s["A_obs"], lidar_keys):.1e} sens {worst(s["A_obs"], nonacc):.1e} acc {acc:.1e} | '
        f'B: rew {s["B_reward"]:.1e} cost_mis {s["B_cost_mis"]} goal_mis {s["B_goal_mis"]} '
        f'term_mis {s["B_term_mis"]} trunc_mis {s["B_trunc_mis"]} lidar {worst(s["B_obs"], lidar_keys):.1e} '
        f'sens {worst(s["B_obs"], nonacc):.1e} | C: rew med {np.median(cr):.1e} max {cr.max():.1e} cost_mis {s["C_cost_mis"]}'
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('env_ids', nargs='*', default=['SafetyPointGoal1-v0'])
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--episodes', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    for eid in args.env_ids:
        try:
            print(summarize(eid, run(eid, args.steps, args.episodes, device=args.device)), flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f'{eid:36s} ERROR {type(e).__name__}: {e}', flush=True)
    sys.exit(0)
