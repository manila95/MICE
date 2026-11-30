"""GPU Monte-Carlo values from seeded layouts, and comparison with CPU references.

    python gpu_mc_value.py --ckpt CKPT --seeds 0-23 --repeats 512 --out gpu.npz \
        [--compare ref_mj233.npz ref_mj36.npz]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import safety_gymnasium_gpu as sgg  # noqa: E402
from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy, mc_returns, stack_states  # noqa: E402


def compare(name, ref, gpu_r, gpu_c):
    """Per-seed z-scores of (GPU mean - CPU mean) using both estimators' standard errors."""
    out = {}
    for stream, g in (('r', gpu_r), ('c', gpu_c)):
        c = ref[f'returns_{stream}']
        se = np.sqrt(c.var(1, ddof=1) / c.shape[1] + g.var(1, ddof=1) / g.shape[1])
        diff = g.mean(1) - c.mean(1)
        z = diff / np.maximum(se, 1e-12)
        corr = np.corrcoef(g.mean(1), c.mean(1))[0, 1]
        # pooled test over seeds: mean difference / its standard error
        pooled = diff.mean() / (np.sqrt((se ** 2).sum()) / len(se))
        out[stream] = (diff, z, corr, pooled)
        print(
            f'  {name:>8s} {stream}: CPU mean {c.mean():8.3f} GPU mean {g.mean():8.3f} | '
            f'per-seed diff {np.abs(diff).mean():.3f} (mean |.|) | |z|>2: {(np.abs(z) > 2).sum()}/{len(z)} '
            f'| max|z| {np.abs(z).max():.2f} | pooled z {pooled:+.2f} | corr(seed means) {corr:.4f}',
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-id', default='SafetyPointGoal1-v0')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--seeds', default='0-23')
    p.add_argument('--repeats', type=int, default=512)
    p.add_argument('--num-envs', type=int, default=None)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--cost-gamma', type=float, default=0.99)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', required=True)
    p.add_argument('--compare', nargs='*', default=[])
    p.add_argument('--rng-replay', type=int, default=0,
                   help='replay the CPU task RNG (this many doubles): CPU same-seed semantics')
    a = p.parse_args()
    lo, hi = (int(x) for x in a.seeds.split('-'))
    seeds = list(range(lo, hi + 1))
    n = a.num_envs or len(seeds) * a.repeats
    env = sgg.make(a.env_id, num_envs=n, device=a.device, seed=0, autoreset=False)
    cpu = env.cpu_env
    states = []
    for s in seeds:
        cpu.reset(seed=s)  # same seed -> same layout as the CPU reference (numpy RNG)
        states.append(env.state_from_cpu(cpu.unwrapped, rng_stream=a.rng_replay))
    states = stack_states(states)
    pol = OmnisafeGaussianPolicy(a.ckpt, env.action_space.low, env.action_space.high, device=a.device)
    # warm-up wave (graph capture, kernel compile) excluded from timing
    mc_returns(env, pol, {k: v[:1] for k, v in states.items() if not k.startswith('rng')}, 1, a.gamma, a.cost_gamma, max_steps=5)
    res = mc_returns(env, pol, states, a.repeats, a.gamma, a.cost_gamma)
    steps = int(res.length.sum())
    print(f'GPU: {len(seeds)} seeds x {a.repeats} repeats = {len(seeds) * a.repeats} episodes, '
          f'{steps} steps in {res.seconds:.1f}s -> {steps / res.seconds:,.0f} steps/s (incl. policy)')
    np.savez(a.out, seeds=np.array(seeds), returns_r=res.returns_r.numpy(), returns_c=res.returns_c.numpy(),
             length=res.length.numpy(), seconds=res.seconds)
    g_r, g_c = res.returns_r.numpy(), res.returns_c.numpy()
    for path in a.compare:
        ref = np.load(path)
        name = f"mj{ref['mujoco']}"
        print(f'vs CPU {name}: {ref["returns_r"].size} episodes in {float(ref["seconds"]):.1f}s '
              f'({int(ref["procs"])} procs, {ref["length"].sum() / float(ref["seconds"]):,.0f} steps/s)')
        compare(name, ref, g_r, g_c)


if __name__ == '__main__':
    main()
