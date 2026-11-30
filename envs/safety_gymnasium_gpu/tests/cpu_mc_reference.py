"""CPU Monte-Carlo reference: discounted returns of an omnisafe checkpoint from seeded layouts.

Imports no GPU-env code beyond the torch-only policy, so it runs in any env with
``safety_gymnasium`` -- in particular the training env (mujoco 2.3.3) as well as the GPU env's
(mujoco 3.6). Episodes are spread over a process pool.

    python cpu_mc_reference.py --env-id SafetyPointGoal1-v0 --ckpt CKPT --seeds 0-23 \
        --repeats 16 --out ref.npz --procs 32
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy  # noqa: E402


def _worker(args):
    env_id, ckpt, tasks, gamma_r, gamma_c, max_steps, reseed = args
    import safety_gymnasium  # noqa: PLC0415

    torch.set_num_threads(1)
    env = safety_gymnasium.make(env_id)
    pol = OmnisafeGaussianPolicy(ckpt, env.action_space.low, env.action_space.high, device='cpu')
    out = []
    for seed, rep in tasks:
        gen = torch.Generator().manual_seed(seed * 100003 + rep)
        obs, _ = env.reset(seed=seed)
        if reseed:
            # Independent future goals per repeat: reseed the task RNG *after* the layout and
            # first goal are drawn (reset(seed) otherwise fixes every future goal resample too).
            env.unwrapped.task.random_generator.set_random_seed(10_000_000 + seed * 1000 + rep)
        g_r = g_c = 0.0
        dr = dc = 1.0
        n = 0
        for _ in range(max_steps):
            a = pol(torch.as_tensor(obs, dtype=torch.float32)[None], gen)[0].numpy().astype(np.float64)
            obs, r, c, term, trunc, _ = env.step(a)
            g_r += dr * float(r)
            g_c += dc * float(c)
            dr *= gamma_r
            dc *= gamma_c
            n += 1
            if term or trunc:
                break
        out.append((seed, rep, g_r, g_c, n))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-id', default='SafetyPointGoal1-v0')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--seeds', default='0-23')
    p.add_argument('--repeats', type=int, default=16)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--cost-gamma', type=float, default=0.99)
    p.add_argument('--max-steps', type=int, default=1000)
    p.add_argument('--procs', type=int, default=32)
    p.add_argument('--out', required=True)
    p.add_argument('--reseed-after-reset', action='store_true')
    a = p.parse_args()
    lo, hi = (int(x) for x in a.seeds.split('-'))
    seeds = list(range(lo, hi + 1))
    tasks = [(s, r) for s in seeds for r in range(a.repeats)]
    chunks = [tasks[i :: a.procs] for i in range(a.procs)]
    t0 = time.time()
    with mp.get_context('fork').Pool(a.procs) as pool:
        res = pool.map(_worker, [(a.env_id, a.ckpt, c, a.gamma, a.cost_gamma, a.max_steps, a.reseed_after_reset) for c in chunks])
    dt = time.time() - t0
    R = np.zeros((len(seeds), a.repeats))
    C = np.zeros_like(R)
    L = np.zeros_like(R)
    for chunk in res:
        for seed, rep, g_r, g_c, n in chunk:
            R[seed - lo, rep], C[seed - lo, rep], L[seed - lo, rep] = g_r, g_c, n
    import mujoco  # noqa: PLC0415

    np.savez(a.out, seeds=np.array(seeds), returns_r=R, returns_c=C, length=L, seconds=dt,
             mujoco=mujoco.__version__, procs=a.procs)
    print(f'mujoco {mujoco.__version__}: {len(tasks)} episodes, {L.sum():.0f} steps in {dt:.1f}s '
          f'with {a.procs} procs -> {L.sum() / dt:,.0f} steps/s')


if __name__ == '__main__':
    main()
