"""Throughput of GPU MC rollouts (env + policy) vs number of parallel worlds.

    python bench_batch.py --env-id SafetyPointGoal1-v0 --device cuda:1 --sizes 1024 4096 ... \
        [--ckpt CKPT] [--steps 200] [--out results.jsonl]

Each size is run in a fresh subprocess (an OOM or warp failure in one size must not poison the
others, and memory is measured per size). Measured: steps/s over ``--steps`` timed steps after a
warm-up, peak torch memory, and the device memory delta from nvidia-smi (captures warp/mujoco_warp
allocations torch does not see).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

CKPT = ('/home/kaustubh/projects/calibration_rl/MICE/runs/cpo_pointgoal1_video_cl25/'
        'CPO-{SafetyPointGoal1-v0}/seed-000-2026-09-18-12-41-21/torch_save/epoch-500.pt')


def gpu_mem_mib(device: str) -> int:
    idx = device.split(':')[1] if ':' in device else '0'
    out = subprocess.check_output(
        ['nvidia-smi', f'--id={idx}', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
    ).decode()
    for line in out.strip().splitlines():
        pid, mem = (x.strip() for x in line.split(','))
        if int(pid) == os.getpid():
            return int(mem)
    return -1


def run_one(env_id, n, device, ckpt, steps, policy_kind):
    import torch  # noqa: PLC0415

    import safety_gymnasium_gpu as sgg  # noqa: PLC0415
    from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy  # noqa: PLC0415

    t0 = time.time()
    env = sgg.make(env_id, num_envs=n, device=device, seed=0, autoreset=False)
    obs, _ = env.reset()
    build_s = time.time() - t0
    if policy_kind == 'ckpt':
        pol = OmnisafeGaussianPolicy(ckpt, env.action_space.low, env.action_space.high, device=device)
    else:
        lo = torch.as_tensor(env.action_space.low, device=device, dtype=torch.float32)
        hi = torch.as_tensor(env.action_space.high, device=device, dtype=torch.float32)

        def pol(o, g=None):
            return lo + (hi - lo) * torch.rand(o.shape[0], lo.numel(), device=device, generator=g)
    gen = torch.Generator(device=device).manual_seed(0)
    for _ in range(20):
        obs, *_ = env.step(pol(obs, gen))
    torch.cuda.synchronize(device)
    t0 = time.time()
    for _ in range(steps):
        obs, *_ = env.step(pol(obs, gen))
    torch.cuda.synchronize(device)
    dt = time.time() - t0
    return {
        'env_id': env_id, 'num_envs': n, 'policy': policy_kind, 'steps': steps,
        'step_ms': 1e3 * dt / steps, 'steps_per_s': n * steps / dt, 'build_s': build_s,
        'torch_peak_mib': torch.cuda.max_memory_allocated(device) / 2**20,
        'device_mib': gpu_mem_mib(device), 'overflow': bool(env.sim.contact_overflow()),
        'naconmax_per_world': env.sim.naconmax // n, 'njmax': int(env.sim.d.njmax),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-id', default='SafetyPointGoal1-v0')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--sizes', type=int, nargs='+', default=[1024, 4096, 8192, 16384, 32768, 65536, 131072])
    p.add_argument('--ckpt', default=CKPT)
    p.add_argument('--policy', choices=['ckpt', 'random'], default='ckpt')
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--out', default=None)
    p.add_argument('--one', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        print('RESULT ' + json.dumps(run_one(a.env_id, a.sizes[0], a.device, a.ckpt, a.steps, a.policy)), flush=True)
        return
    for n in a.sizes:
        cmd = [sys.executable, __file__, '--one', '--env-id', a.env_id, '--device', a.device, '--sizes', str(n),
               '--ckpt', a.ckpt, '--policy', a.policy, '--steps', str(a.steps)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith('RESULT ')]
        if line:
            res = json.loads(line[0][7:])
        else:
            err = (r.stderr.strip().splitlines() or ['?'])[-1][:300]
            res = {'env_id': a.env_id, 'num_envs': n, 'error': err}
        res['wall_s'] = time.time() - t0
        print(json.dumps(res), flush=True)
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
