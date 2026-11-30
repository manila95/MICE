"""Wall-clock of a full value evaluation: P probe states x R repeats, full episodes.

    python bench_states.py --P 512 --R 64 [--num-envs N] [--device cuda:1] [--capture cpu|gpu]

Components timed separately:
  capture_cpu_s  P serial CPU resets + state_from_cpu (the path that reproduces CPU seed layouts)
  capture_gpu_s  P layouts drawn GPU-natively (env.reset() + get_state); no CPU env involved
  rollout_s      mc_returns over all P*R episodes, in ceil(P*R / num_envs) waves
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

import safety_gymnasium_gpu as sgg
from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy, mc_returns, stack_states

CKPT = ('/home/kaustubh/projects/calibration_rl/MICE/runs/cpo_pointgoal1_video_cl25/'
        'CPO-{SafetyPointGoal1-v0}/seed-000-2026-09-18-12-41-21/torch_save/epoch-500.pt')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-id', default='SafetyPointGoal1-v0')
    p.add_argument('--P', type=int, required=True)
    p.add_argument('--R', type=int, required=True)
    p.add_argument('--num-envs', type=int, default=None)
    p.add_argument('--max-envs', type=int, default=65536)
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--capture', choices=['cpu', 'gpu'], default='cpu')
    p.add_argument('--seed-offset', type=int, default=0)
    p.add_argument('--ckpt', default=CKPT)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    total = a.P * a.R
    n = a.num_envs or min(total, a.max_envs)
    t0 = time.time()
    env = sgg.make(a.env_id, num_envs=n, device=a.device, seed=a.seed_offset, autoreset=False)
    build_s = time.time() - t0

    res = {'env_id': a.env_id, 'P': a.P, 'R': a.R, 'episodes': total, 'num_envs': n,
           'waves': math.ceil(total / n), 'build_s': build_s, 'capture': a.capture}
    if a.capture == 'cpu':
        t0 = time.time()
        cpu = env.cpu_env
        states = []
        for s in range(a.seed_offset, a.seed_offset + a.P):
            cpu.reset(seed=s)
            states.append(env.state_from_cpu(cpu.unwrapped))
        states = stack_states(states)
        torch.cuda.synchronize(a.device)
        res['capture_s'] = time.time() - t0
    else:
        t0 = time.time()
        chunks = []
        got = 0
        while got < a.P:
            env.reset()
            k = min(n, a.P - got)
            chunks.append(env.get_state(torch.arange(k, device=env.device)))
            got += k
        states = {key: torch.cat([c[key] for c in chunks]) for key in chunks[0]}
        torch.cuda.synchronize(a.device)
        res['capture_s'] = time.time() - t0

    pol = OmnisafeGaussianPolicy(a.ckpt, env.action_space.low, env.action_space.high, device=a.device)
    mc_returns(env, pol, {k: v[:1] for k, v in states.items()}, 1, 0.99, 0.99, max_steps=5)  # warm-up
    r = mc_returns(env, pol, states, a.R, 0.99, 0.99)
    steps = int(r.length.sum())
    res.update({
        'rollout_s': r.seconds, 'steps': steps, 'steps_per_s': steps / r.seconds,
        'world_steps_per_s': res['waves'] * n * 1000 / r.seconds,
        'total_s': res['capture_s'] + r.seconds,
        'overflow': bool(env.sim.contact_overflow()),
        'mean_r': float(r.returns_r.mean()), 'mean_c': float(r.returns_c.mean()),
        'mc_se_r': float((r.returns_r.std(1) / a.R ** 0.5).mean()),
        'mc_se_c': float((r.returns_c.std(1) / a.R ** 0.5).mean()),
    })
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
