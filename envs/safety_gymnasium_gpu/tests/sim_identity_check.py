"""Sanity check: with everything made identical, do the GPU and CPU simulators produce the same
trajectories -- up to float32 precision?

Everything that can be made identical is:

- the model: the GPU env compiles the XML of the CPU env's own World.build;
- the solver/integrator options: every ``opt`` field mujoco_warp uses is diffed against the CPU
  model, and the CPU model is set to mujoco_warp's effective values (it raises the solver
  tolerance from 1e-8 to 1e-6 for float32);
- the initial state: the CPU env's reset state is imported into the GPU world exactly;
- the inputs: one open-loop action sequence drives every simulator;
- the task randomness: the GPU world replays the CPU task RNG, so goals respawn identically.

What cannot be identical is arithmetic precision (float32 on the GPU, float64 on the CPU). So the
GPU-vs-CPU gap is judged against yardsticks that differ from the CPU reference *only* by float32
precision:

- ``cpu_eps``: a CPU twin whose initial qpos/qvel are rounded to float32 (one rounding);
- ``cpu_f32``: a CPU twin whose qpos/qvel are rounded to float32 after every step;
- ``gpu_twin``: a second GPU world with the same state (GPU self-consistency).

If the GPU simulator matched the CPU one up to precision, GPU-vs-CPU should look like those
yardsticks: errors at the 1e-6 level that grow at the rate the dynamics amplify perturbations.
A modelling difference would instead show a gap that is large from the first steps.

Two regimes: ``--contacts on`` (the real, contact-rich and chaotic, envs) and ``--contacts off``
(contacts disabled in both simulators: smooth dynamics, where agreement should persist).

    python sim_identity_check.py --env-ids SafetyPointGoal1-v0 SafetyCarGoal1-v0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
import torch
import warp as wp

import safety_gymnasium
import safety_gymnasium_gpu as sgg


CHECKPOINTS = (1, 5, 10, 25, 50, 100, 200, 500, 1000)


def opt_diff(mjm, m) -> dict:
    """Every scalar ``opt`` field present in both the CPU model and the mujoco_warp model."""
    out = {}
    for name in dir(m.opt):
        if name.startswith('_') or not hasattr(mjm.opt, name):
            continue
        g = getattr(m.opt, name)
        if hasattr(g, 'numpy'):
            g = g.numpy()
        try:
            g = np.asarray(g, dtype=np.float64).reshape(-1)
            c = np.asarray(getattr(mjm.opt, name), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        # equal up to float32 representation counts as equal (mujoco_warp stores float32)
        if g.size and c.size and not np.allclose(g[: c.size] if g.size >= c.size else g, c[: g.size], rtol=1e-6, atol=0):
            out[name] = (c.tolist(), g[: max(1, c.size)].tolist())
    return out


def make_cpu(env_id, seed, tolerance, contacts):
    env = safety_gymnasium.make(env_id)
    env.reset(seed=seed)
    m = env.unwrapped.task.model
    m.opt.tolerance = tolerance
    if not contacts:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        mujoco.mj_forward(m, env.unwrapped.task.data)
    return env


def round_state_f32(env):
    d = env.unwrapped.task.data
    d.qpos[:] = d.qpos.astype(np.float32).astype(np.float64)
    d.qvel[:] = d.qvel.astype(np.float32).astype(np.float64)
    mujoco.mj_forward(env.unwrapped.task.model, d)


def run(env_id, seed, steps, contacts, device, settle=0):
    gpu = sgg.make(env_id, num_envs=2, device=device, seed=seed, autoreset=False)
    sim = gpu.sim
    eff_tol = float(sim.m.opt.tolerance.numpy().reshape(-1)[0])
    if not contacts:
        sim.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        sim._graph_step = sim._graph_forward = None  # noqa: SLF001 -- recapture with new flags
        sim.warmup()
    names = ['ref', 'eps', 'f32']
    cpus = {k: make_cpu(env_id, seed, eff_tol, contacts) for k in names}
    diffs = opt_diff(cpus['ref'].unwrapped.task.model, sim.m)
    tol_env = make_cpu(env_id, seed, 1e-8, contacts)
    if settle:
        # Spawn places agents at exactly zero distance from the floor, where contact existence
        # depends on rounding far below float32 resolution; start from a settled state instead.
        zero = np.zeros(gpu.action_space.shape)
        for _ in range(settle):
            for env in list(cpus.values()) + [tol_env]:
                env.step(zero)
    ref = cpus['ref'].unwrapped
    # Replay of the task RNG is implemented for Goal-style and Push tasks; elsewhere goals after the
    # first one may differ (only matters once a goal is reached).
    state = gpu.state_from_cpu(ref, rng_stream=8192 if gpu.family in ('goal', 'push') else 0)
    gpu.set_state(state)
    # one-time float32 rounding of the initial state for the eps twin
    d = cpus['eps'].unwrapped.task.data
    d.qpos[:] = d.qpos.astype(np.float32).astype(np.float64)
    d.qvel[:] = d.qvel.astype(np.float32).astype(np.float64)
    mujoco.mj_forward(cpus['eps'].unwrapped.task.model, d)

    rng = np.random.default_rng(1234 + seed)
    low, high = gpu.action_space.low, gpu.action_space.high
    actions = rng.uniform(low, high, size=(steps, len(low)))

    nq_agent = int(gpu.mjm.body_dofnum[gpu.agent_body]) if False else None  # noqa: F841 (doc)
    curves = {k: [] for k in ('gpu', 'gpu_twin', 'eps', 'f32', 'tol')}
    rew = {k: [] for k in ('ref', 'gpu', 'eps', 'f32')}
    cost = {k: [] for k in ('ref', 'gpu', 'eps', 'f32')}

    # The agent's own coordinates: every joint in the agent body's subtree. (Free objects would
    # otherwise dominate -- with contacts off, vases fall through the floor indefinitely.)
    mjm = gpu.mjm
    root = gpu.agent_body
    agent_bodies = [b for b in range(mjm.nbody) if mjm.body_rootid[b] == mjm.body_rootid[root]]
    adr = []
    for j in range(mjm.njnt):
        if mjm.jnt_bodyid[j] in agent_bodies:
            n = {0: 7, 1: 4, 2: 1, 3: 1}[int(mjm.jnt_type[j])]
            adr += list(range(int(mjm.jnt_qposadr[j]), int(mjm.jnt_qposadr[j]) + n))
    adr = np.array(adr)

    def agent_qpos(env):
        return env.unwrapped.task.data.qpos[adr].copy()

    for t in range(steps - settle):
        a = actions[t]
        outs = {}
        ended = False
        for k, env in cpus.items():
            _, r, c, te, tr, _ = env.step(a)
            outs[k] = (r, c)
            ended |= bool(te or tr)
            if k == 'f32':
                round_state_f32(env)
        tol_env.step(a)
        _, gr, gc, *_ = gpu.step(torch.as_tensor(np.stack([a, a]), dtype=torch.float32, device=device))
        q_ref = agent_qpos(cpus['ref'])
        q_gpu = sim.qpos.double().cpu().numpy()[:, adr]
        curves['gpu'].append(float(np.abs(q_gpu[0] - q_ref).max()))
        curves['gpu_twin'].append(float(np.abs(q_gpu[0] - q_gpu[1]).max()))
        curves['eps'].append(float(np.abs(agent_qpos(cpus['eps']) - q_ref).max()))
        curves['f32'].append(float(np.abs(agent_qpos(cpus['f32']) - q_ref).max()))
        curves['tol'].append(float(np.abs(agent_qpos(tol_env) - q_ref).max()))
        rew['ref'].append(outs['ref'][0])
        rew['eps'].append(outs['eps'][0])
        rew['f32'].append(outs['f32'][0])
        rew['gpu'].append(float(gr[0]))
        cost['ref'].append(outs['ref'][1])
        cost['eps'].append(outs['eps'][1])
        cost['f32'].append(outs['f32'][1])
        cost['gpu'].append(float(gc[0]))
        if ended:  # e.g. Ant falling over; the CPU env refuses further steps
            break
    pad = steps - len(curves['gpu'])
    for v in curves.values():
        v.extend([np.nan] * pad)
    return diffs, eff_tol, {k: np.array(v) for k, v in curves.items()}, \
        {k: np.array(v) for k, v in rew.items()}, {k: np.array(v) for k, v in cost.items()}


def first_divergence(curve, thr=1e-3):
    idx = np.nonzero(curve > thr)[0]
    return int(idx[0]) + 1 if idx.size else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-ids', nargs='+', default=['SafetyPointGoal1-v0'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--contacts', choices=['on', 'off'], default='on')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--out', default=None)
    p.add_argument('--settle', type=int, default=0)
    a = p.parse_args()
    contacts = a.contacts == 'on'
    report = {}
    for eid in a.env_ids:
        per_seed = []
        for s in a.seeds:
            diffs, tol, curves, rew, cost = run(eid, s, a.steps, contacts, a.device, a.settle)
            per_seed.append((curves, rew, cost))
        print(f'\n=== {eid}  contacts={a.contacts}  GPU tolerance={tol:g} (CPU set to match)')
        print(f'    opt fields still differing after matching: {diffs or "none"}')
        hdr = '    max|dqpos| vs CPU ref    ' + ''.join(f't={c:<9d}' for c in CHECKPOINTS if c <= a.steps)
        print(hdr)
        for k, label in (('gpu', 'GPU'), ('eps', 'CPU, f32-rounded start'), ('f32', 'CPU, f32 every step'),
                         ('gpu_twin', 'GPU vs GPU twin'), ('tol', 'CPU tol 1e-8 vs 1e-6')):
            med = np.nanmedian(np.stack([pc[0][k] for pc in per_seed]), axis=0)
            print(f'    {label:25s}' + ''.join(f'{med[c - 1]:<11.1e}' for c in CHECKPOINTS if c <= a.steps))
        for k, label in (('gpu', 'GPU'), ('eps', 'CPU f32-start'), ('f32', 'CPU f32-steps')):
            fd = [first_divergence(pc[0][k]) for pc in per_seed]
            dret = [abs(pc[1][k].sum() - pc[1]['ref'].sum()) for pc in per_seed]
            dcost = [abs(pc[2][k].sum() - pc[2]['ref'].sum()) for pc in per_seed]
            print(f'    {label:15s} first step |dqpos|>1e-3: {fd} | |d episode reward|: '
                  f'{np.round(dret, 3).tolist()} | |d episode cost|: {np.round(dcost, 1).tolist()}')
        ref_ret = [pc[1]['ref'].sum() for pc in per_seed]
        ref_cost = [pc[2]['ref'].sum() for pc in per_seed]
        print(f'    (CPU reference episode reward {np.round(ref_ret, 3).tolist()}, cost {ref_cost})')
        report[eid] = {
            k: np.nanmedian(np.stack([pc[0][k] for pc in per_seed]), axis=0).tolist()
            for k in per_seed[0][0]
        }
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as fh:
            json.dump(report, fh)


if __name__ == '__main__':
    main()
