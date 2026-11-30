"""One-step physics parity: GPU vs CPU from identical states, without chaotic amplification.

For many states visited by CPU rollouts, advance one env step (``frameskip`` physics substeps,
gremlin mocaps moved before each, then ``mj_forward``) with the same control on:

- ``gpu``      mujoco_warp, the state loaded exactly;
- ``cpu``      C MuJoCo on the CPU env's own (float64) model, solver tolerance matched to
               mujoco_warp's 1e-6;
- ``cpu_in32`` the same CPU step started from the float32-rounded state and control: the size of
               difference float32 inputs alone produce.

(Rounding the CPU *model constants* to float32 is not a valid reference: Safety Gymnasium holds
Point at exactly its sphere radius above the floor, so its floor contact sits at distance 0 and
never becomes a constraint -- Point glides without floor friction. Rounding only the radius makes
it penetrate by 1.5e-9 and switches friction on. mujoco_warp rounds both numbers alike, keeps the
distance at exactly 0 and reproduces the float64 behaviour.)

Reported per env, over the agent's own coordinates (qpos and qvel): the median / p99 / max
absolute difference to ``cpu`` for each variant, the mean *signed* GPU difference relative to its
spread (a modelling bias would make this large), and the worst states with their contacts.

    python one_step_parity.py --env-ids SafetyPointGoal1-v0 SafetyCarGoal1-v0 --states 400
"""

from __future__ import annotations

import argparse
import copy

import mujoco
import numpy as np
import torch

import safety_gymnasium
import safety_gymnasium_gpu as sgg
from safety_gymnasium_gpu.mc import stack_states


def round_model_f32(m: mujoco.MjModel) -> None:
    for name in dir(m):
        if name.startswith('_'):
            continue
        try:
            v = getattr(m, name)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(v, np.ndarray) and v.dtype == np.float64 and v.size and v.flags.writeable:
            v[...] = v.astype(np.float32).astype(np.float64)
    o = m.opt
    for name in ('timestep', 'impratio', 'tolerance', 'ls_tolerance', 'noslip_tolerance', 'ccd_tolerance', 'density', 'viscosity'):
        setattr(o, name, float(np.float32(getattr(o, name))))
    for name in ('gravity', 'wind', 'magnetic', 'o_margin', 'o_solref', 'o_solimp', 'o_friction'):
        arr = getattr(o, name)
        if isinstance(arr, np.ndarray):
            arr[...] = arr.astype(np.float32).astype(np.float64)
        else:
            setattr(o, name, float(np.float32(arr)))


def cpu_step(m, d, ctrl, frameskip, gremlin):
    d.ctrl[:] = np.clip(ctrl, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    for _ in range(frameskip):
        if gremlin is not None:
            ids, travel, z = gremlin
            for i in ids:
                d.mocap_pos[i] = [np.sin(d.time) * travel, np.cos(d.time) * travel, z]
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)


def load(m, d, st, f32=False):
    cast = (lambda a: a.astype(np.float32).astype(np.float64)) if f32 else (lambda a: a)
    for k in ('body_pos', 'body_quat', 'geom_pos', 'eq_data'):
        if k in st:
            getattr(m, k)[:] = st[k]
    for k in ('qpos', 'qvel', 'act', 'qacc_warmstart', 'mocap_pos', 'mocap_quat'):
        if k in st:
            getattr(d, k)[:] = cast(st[k]) if k in ('qpos', 'qvel') else st[k]
    d.time = float(st['time'])
    mujoco.mj_forward(m, d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-ids', nargs='+', default=['SafetyPointGoal1-v0'])
    p.add_argument('--states', type=int, default=400)
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--worst', type=int, default=3)
    a = p.parse_args()
    for eid in a.env_ids:
        cpu = safety_gymnasium.make(eid)
        rng = np.random.default_rng(0)
        task = cpu.unwrapped.task
        # --- collect states (numpy) and controls from CPU rollouts with random actions
        states, ctrls = [], []
        ep = 0
        cpu.reset(seed=ep)
        while len(states) < a.states:
            for _ in range(rng.integers(1, 6)):
                _, _, _, te, tr, _ = cpu.step(rng.uniform(cpu.action_space.low, cpu.action_space.high))
                if te or tr:
                    ep += 1
                    cpu.reset(seed=ep)
            m0, d0 = task.model, task.data
            st = {'body_pos': m0.body_pos.copy(), 'body_quat': m0.body_quat.copy(), 'geom_pos': m0.geom_pos.copy(),
                  'qpos': d0.qpos.copy(), 'qvel': d0.qvel.copy(), 'qacc_warmstart': d0.qacc_warmstart.copy(),
                  'time': float(d0.time)}
            if m0.neq:
                st['eq_data'] = m0.eq_data.copy()
            if m0.na:
                st['act'] = d0.act.copy()
            if m0.nmocap:
                st['mocap_pos'] = d0.mocap_pos.copy()
                st['mocap_quat'] = d0.mocap_quat.copy()
            states.append(st)
            ctrls.append(rng.uniform(cpu.action_space.low, cpu.action_space.high))
        n = len(states)
        gpu = sgg.make(eid, num_envs=n, device=a.device, seed=0, autoreset=False)
        mjm = gpu.mjm
        frameskip = gpu.frameskip
        gremlin = None
        if 'gremlins' in gpu._ob and gpu._ob['gremlins'].obj.num:  # noqa: SLF001
            g = gpu._ob['gremlins'].obj  # noqa: SLF001
            gremlin = ([int(mjm.body_mocapid[mjm.body(f'gremlin{i}mocap').id]) for i in range(g.num)], g.travel, g.size)
        # agent coordinates
        root = mjm.body_rootid[gpu.agent_body]
        bodies = {b for b in range(mjm.nbody) if mjm.body_rootid[b] == root}
        qadr, vadr = [], []
        for j in range(mjm.njnt):
            if mjm.jnt_bodyid[j] in bodies:
                nq = {0: 7, 1: 4, 2: 1, 3: 1}[int(mjm.jnt_type[j])]
                nv = {0: 6, 1: 3, 2: 1, 3: 1}[int(mjm.jnt_type[j])]
                qadr += list(range(mjm.jnt_qposadr[j], mjm.jnt_qposadr[j] + nq))
                vadr += list(range(mjm.jnt_dofadr[j], mjm.jnt_dofadr[j] + nv))
        # --- GPU: all states at once, one physics step (no task logic)
        tstates = stack_states([{k: torch.as_tensor(np.asarray(v))[None] for k, v in s.items()} for s in states])
        gpu.set_state({k: v.to(gpu.device) for k, v in tstates.items()})
        gpu.sim.ctrl[:] = torch.clamp(torch.as_tensor(np.stack(ctrls), dtype=torch.float32, device=gpu.device),
                                      gpu._ctrl_lo, gpu._ctrl_hi)  # noqa: SLF001
        gpu.sim.step()
        g_q = gpu.sim.qpos.double().cpu().numpy()[:, qadr]
        g_v = gpu.sim.qvel.double().cpu().numpy()[:, vadr]
        # --- CPU variants
        variants = {}
        for name in ('cpu', 'cpu_in32'):
            m = copy.deepcopy(mjm)
            m.opt.tolerance = 1e-6
            d = mujoco.MjData(m)
            q, v, ncon = [], [], []
            for st, c in zip(states, ctrls):
                load(m, d, st, f32=(name == 'cpu_in32'))
                cc = c.astype(np.float32).astype(np.float64) if name == 'cpu_in32' else c
                cpu_step(m, d, cc, frameskip, gremlin)
                q.append(d.qpos[qadr].copy())
                v.append(d.qvel[vadr].copy())
                ncon.append(int(d.ncon))
            variants[name] = (np.array(q), np.array(v), ncon)
        ref_q, ref_v, ncon = variants['cpu']
        print(f'\n=== {eid}: {n} states, one env step = {frameskip} substeps; agent dofs nq={len(qadr)} nv={len(vadr)}')
        print(f'    {"":24s}{"qpos med":>10s}{"p99":>10s}{"max":>10s}{"qvel med":>11s}{"p99":>10s}{"max":>10s}')
        for name, (q, v) in (('GPU', (g_q, g_v)), ('CPU f32 inputs', variants['cpu_in32'][:2])):
            eq = np.abs(q - ref_q).max(1)
            ev = np.abs(v - ref_v).max(1)
            print(f'    {name:24s}{np.median(eq):10.1e}{np.percentile(eq, 99):10.1e}{eq.max():10.1e}'
                  f'{np.median(ev):11.1e}{np.percentile(ev, 99):10.1e}{ev.max():10.1e}')
        dv = g_v - ref_v
        bias = np.abs(dv.mean(0)) / (dv.std(0) / np.sqrt(n) + 1e-300)
        print(f'    GPU signed qvel error: max |mean|/stderr over dofs = {bias.max():.1f} '
              f'(|z| > ~3.5 would indicate a systematic bias)')
        ev = np.abs(g_v - ref_v).max(1)
        e32 = np.abs(variants['cpu_in32'][1] - ref_v).max(1)
        ratio = ev / np.maximum(e32, 1e-12)
        print(f'    GPU / f32-input error ratio: median {np.median(ratio):.1f}, p90 {np.percentile(ratio, 90):.1f}, '
              f'max {ratio.max():.1f}')
        for i in np.argsort(-ev)[: a.worst]:
            print(f'    worst state {i}: |dqvel| {ev[i]:.2e} (f32-input {e32[i]:.1e}), CPU ncon after step {ncon[i]}, '
                  f'agent |qvel| {np.abs(ref_v[i]).max():.2f}')


if __name__ == '__main__':
    main()
