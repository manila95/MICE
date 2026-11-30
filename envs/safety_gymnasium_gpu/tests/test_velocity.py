"""Parity of the GPU safe-velocity envs with the CPU Safety Gymnasium envs.

The CPU reference is ``safety_gymnasium.make(env_id)`` itself, with gymnasium's ``MujocoEnv``
pointed at the converted XMLs (the originals of hopper / walker2d / swimmer do not load under
MuJoCo 3.6; see tests/compare_velocity_models.py).

1. ``test_state_forcing``: before every CPU step, the CPU state (qpos, qvel, qacc_warmstart and the
   position the step's velocity is measured from) is written into a GPU world, both take the same
   action, and obs / reward / cost / terminated are compared after that one step.
2. ``test_distribution``: random-policy episode return, cost and length, 64 CPU episodes vs 1024
   GPU worlds.
3. ``test_autoreset_*``: the two autoreset modes.

Run ``python tests/test_velocity.py`` for the full report (``-k`` style filter as argv[1]).
"""

from __future__ import annotations

import contextlib
import os
import sys
import warnings

import numpy as np
import pytest
import torch

warnings.filterwarnings('ignore')

from safety_gymnasium_gpu.velocity import ENV_IDS, SafetyVelocityGPU, xml_path  # noqa: E402

DEVICE = os.environ.get('SGG_TEST_DEVICE', 'cuda:1')
FORCE_ENVS, FORCE_STEPS = 8, 250  # 2000 forced one-step comparisons per id
DIST_CPU_EPISODES, DIST_GPU_WORLDS = 64, 1024


# =================================================================== CPU reference
@contextlib.contextmanager
def _converted_xmls():
    """Make gymnasium's MujocoEnv load our MuJoCo-3.6-compatible XMLs."""
    from gymnasium.envs.mujoco import mujoco_env  # noqa: PLC0415

    orig = mujoco_env.MujocoEnv.__init__

    def init(self, model_path, *args, **kwargs):
        name = os.path.splitext(os.path.basename(model_path))[0]
        return orig(self, xml_path(name), *args, **kwargs)

    mujoco_env.MujocoEnv.__init__ = init
    try:
        yield
    finally:
        mujoco_env.MujocoEnv.__init__ = orig


def make_cpu(env_id: str, solver: str | None = None):
    import mujoco  # noqa: PLC0415
    import safety_gymnasium  # noqa: PLC0415

    with _converted_xmls():
        env = safety_gymnasium.make(env_id)
    if solver == 'newton':
        env.unwrapped.model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    return env


def cpu_prev_xy(env) -> np.ndarray:
    """The position the next CPU step measures its velocity from (possibly stale xpos/xipos)."""
    u = env.unwrapped
    if 'Ant' in type(u).__name__:
        return u.get_body_com('torso')[:2].copy()
    if 'Humanoid' in type(u).__name__:
        from gymnasium.envs.mujoco.humanoid_v4 import mass_center  # noqa: PLC0415

        return mass_center(u.model, u.data)
    return u.data.qpos[:2].copy()


# =================================================================== 1. state forcing
def run_state_forcing(env_id: str, n_envs: int = FORCE_ENVS, n_steps: int = FORCE_STEPS, seed: int = 0,
                      cpu_solver: str | None = None) -> dict:
    gpu = SafetyVelocityGPU(env_id, n_envs, device=DEVICE, seed=seed, autoreset=False)
    cpus = [make_cpu(env_id, cpu_solver) for _ in range(n_envs)]
    rng = np.random.default_rng(seed)
    for k, e in enumerate(cpus):
        e.reset(seed=seed + k)
        e.action_space.seed(seed + k)
    thr = gpu.velocity_threshold
    rows = {k: [] for k in ('obs', 'obs_rel', 'reward', 'cost_flip', 'cost_flip_near', 'term_flip', 'vel')}
    obs_err_by_dim = np.zeros(gpu.obs_dim)
    n_cost1 = n_term = 0
    for _ in range(n_steps):
        qpos = np.stack([e.unwrapped.data.qpos for e in cpus])
        qvel = np.stack([e.unwrapped.data.qvel for e in cpus])
        warm = np.stack([e.unwrapped.data.qacc_warmstart for e in cpus])
        prev = np.stack([cpu_prev_xy(e) for e in cpus])
        gpu.set_state(qpos, qvel, qacc_warmstart=warm, prev_xy=prev)
        act = np.stack([e.action_space.sample() for e in cpus]).astype(np.float32)
        out = [e.step(a) for e, a in zip(cpus, act)]
        g_obs, g_r, g_c, g_te, _, g_info = gpu.step(torch.as_tensor(act, device=DEVICE))
        c_obs = np.stack([o[0] for o in out])
        c_r = np.array([o[1] for o in out])
        c_c = np.array([o[2] for o in out])
        c_te = np.array([o[3] for o in out])
        g_obs, g_r, g_c, g_te = (t.cpu().numpy() for t in (g_obs, g_r, g_c, g_te))
        g_vel = g_info['velocity'].cpu().numpy()
        err = np.abs(g_obs - c_obs)
        obs_err_by_dim = np.maximum(obs_err_by_dim, err.max(0))
        rows['obs'].append(err.max(1))
        rows['obs_rel'].append((err / (1.0 + np.abs(c_obs))).max(1))
        rows['reward'].append(np.abs(g_r - c_r))
        flip = g_c != c_c
        rows['cost_flip'].append(flip)
        rows['cost_flip_near'].append(flip & (np.abs(g_vel - thr) < 1e-3))
        rows['term_flip'].append(g_te != c_te)
        rows['vel'].append(np.abs(g_vel - thr))
        n_cost1 += int(c_c.sum())
        n_term += int(c_te.sum())
        for e, o in zip(cpus, out):
            if o[3] or o[4]:
                e.reset()
    r = {k: np.concatenate(v) for k, v in rows.items()}
    return dict(
        n=r['obs'].size,
        obs_max=float(r['obs'].max()), obs_p99=float(np.quantile(r['obs'], 0.99)),
        obs_med=float(np.median(r['obs'])), obs_rel_max=float(r['obs_rel'].max()),
        reward_max=float(r['reward'].max()), reward_p99=float(np.quantile(r['reward'], 0.99)),
        cost_flips=int(r['cost_flip'].sum()), cost_flips_near=int(r['cost_flip_near'].sum()),
        cost_ones=n_cost1, term_flips=int(r['term_flip'].sum()), terms=n_term,
        worst_obs_dim=int(obs_err_by_dim.argmax()),
    )


# Tolerances for one step from an identical state (float32 vs float64, and for Humanoid also
# Newton vs PGS). Rewards are velocity differences over dt in [0.008, 0.05] s.
FORCE_TOL = {
    # agent: (obs p99, reward p99); observed values are ~10x below these. Before the plane-capsule
    # frame fix (mjw_fixes) Ant was at (0.81, 0.11).
    'Ant': (1e-3, 1e-4), 'HalfCheetah': (2e-3, 1e-4), 'Hopper': (1e-4, 2e-5), 'Swimmer': (5e-5, 2e-5),
    'Walker2d': (1e-3, 5e-5), 'Humanoid': (0.1, 5e-5),
}


@pytest.mark.parametrize('env_id', ENV_IDS)
def test_state_forcing(env_id):
    res = run_state_forcing(env_id)
    print(env_id, res)
    agent = env_id[len('Safety'):].split('Velocity')[0]
    obs_tol, rew_tol = FORCE_TOL[agent]
    assert res['obs_p99'] < obs_tol, res
    assert res['reward_p99'] < rew_tol, res
    # cost may only disagree when the velocity is essentially at the threshold
    assert res['cost_flips'] == res['cost_flips_near'], res
    assert res['cost_flips'] <= max(2, 0.002 * res['n']), res
    assert res['term_flips'] <= max(2, 0.002 * res['n']), res


# =================================================================== 2. distribution
def cpu_episodes(env_id: str, n: int, seed: int = 0):
    env = make_cpu(env_id)
    env.action_space.seed(seed)
    ret, cost, length = [], [], []
    for i in range(n):
        env.reset(seed=seed + i)
        R = C = 0.0
        t = 0
        while True:
            _, r, c, te, tr, _ = env.step(env.action_space.sample())
            R, C, t = R + r, C + c, t + 1
            if te or tr:
                break
        ret.append(R), cost.append(C), length.append(t)
    return np.array(ret), np.array(cost), np.array(length)


def gpu_episodes(env_id: str, n: int, seed: int = 0):
    env = SafetyVelocityGPU(env_id, n, device=DEVICE, seed=seed, autoreset=False)
    env.reset()
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed + 12345)
    lo = torch.as_tensor(env.action_space.low, device=DEVICE)
    hi = torch.as_tensor(env.action_space.high, device=DEVICE)
    R = torch.zeros(n, device=DEVICE, dtype=torch.float64)
    C = torch.zeros_like(R)
    L = torch.zeros(n, device=DEVICE, dtype=torch.long)
    for _ in range(env.num_steps):
        a = lo + (hi - lo) * torch.rand(n, env.act_dim, generator=g, device=DEVICE)
        alive = ~env.done
        _, r, c, te, tr, _ = env.step(a)
        R += r.double()
        C += c.double()
        L += alive.long()
        if bool(env.done.all()):
            break
    return R.cpu().numpy(), C.cpu().numpy(), L.cpu().numpy()


def run_distribution(env_id: str) -> dict:
    cpu = cpu_episodes(env_id, DIST_CPU_EPISODES)
    gpu = gpu_episodes(env_id, DIST_GPU_WORLDS)
    out = {}
    for name, c, g in zip(('return', 'cost', 'length'), cpu, gpu):
        se = np.sqrt(c.var(ddof=1) / c.size + g.var(ddof=1) / g.size)
        out[name] = dict(cpu_mean=float(c.mean()), cpu_std=float(c.std()), gpu_mean=float(g.mean()),
                         gpu_std=float(g.std()), z=float((g.mean() - c.mean()) / max(se, 1e-12)), se=float(se))
    return out


@pytest.mark.parametrize('env_id', ENV_IDS)
def test_distribution(env_id):
    res = run_distribution(env_id)
    print(env_id, res)
    for name, r in res.items():
        # 4.5 sigma on the difference of means, plus a small absolute slack for degenerate
        # (zero-variance) quantities such as a fixed 1000-step length
        slack = 1e-6 + 0.01 * abs(r['cpu_mean']) * (r['se'] == 0)
        assert abs(r['gpu_mean'] - r['cpu_mean']) <= 4.5 * r['se'] + slack, (name, r)


# =================================================================== 3. autoreset
@pytest.mark.parametrize('env_id', ['SafetyHopperVelocity-v1', 'SafetyHalfCheetahVelocity-v0'])
def test_autoreset_true(env_id):
    n = 64
    env = SafetyVelocityGPU(env_id, n, device=DEVICE, seed=1, autoreset=True, max_episode_steps=50)
    obs, _ = env.reset()
    assert obs.shape == (n, env.obs_dim)
    finished = 0
    ep_len = torch.zeros(n, dtype=torch.long, device=DEVICE)
    for _ in range(120):
        a = torch.zeros(n, env.act_dim, device=DEVICE).uniform_(-1, 1)
        obs, r, c, te, tr, info = env.step(a)
        ep_len += 1
        assert torch.equal(tr, ep_len >= 50)  # each world's own 50-step limit
        done = te | tr
        ep_len[done] = 0
        assert torch.isfinite(obs).all()
        if bool(done.any()):
            assert torch.equal(info['final_mask'], done)
            fo = info['final_obs']
            # finished rows were reset: obs differs from the final obs and steps restarted at 0
            assert (env.steps[done] == 0).all()
            assert not torch.allclose(obs[done], fo[done])
            assert torch.equal(obs[~done], fo[~done])
            finished += int(done.sum())
            if 'Hopper' in env_id:  # a reset row is a fresh initial state: z = 1.25 +- 5e-3
                assert ((obs[done, 0] - 1.25).abs() <= 5e-3 + 1e-6).all()
    assert finished >= n


@pytest.mark.parametrize('env_id', ['SafetyHopperVelocity-v1', 'SafetyAntVelocity-v0'])
def test_autoreset_false(env_id):
    n = 64
    env = SafetyVelocityGPU(env_id, n, device=DEVICE, seed=2, autoreset=False, max_episode_steps=40)
    env.reset()
    first_done = torch.full((n,), -1, dtype=torch.long, device=DEVICE)
    final_obs = torch.zeros(n, env.obs_dim, device=DEVICE)
    for t in range(60):
        a = torch.zeros(n, env.act_dim, device=DEVICE).uniform_(-1, 1)
        obs, r, c, te, tr, info = env.step(a)
        done = te | tr
        newly = done & (first_done < 0)
        final_obs[newly] = obs[newly]
        first_done[newly] = t
        frozen = done & ~newly
        # frozen worlds: zero reward/cost, flags stay set, obs repeats the final obs
        assert (r[frozen] == 0).all() and (c[frozen] == 0).all()
        assert torch.equal(obs[frozen], final_obs[frozen])
    assert (first_done >= 0).all() and (first_done <= 39).all()
    assert (env.terminated | env.truncated).all()
    # reset of a subset clears only those flags
    mask = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    mask[: n // 2] = True
    obs, _ = env.reset(mask)
    assert not env.done[mask].any() and env.done[~mask].all()
    assert torch.equal(obs[~mask], final_obs[~mask])
    obs, r, c, te, tr, _ = env.step(torch.zeros(n, env.act_dim, device=DEVICE))
    assert (r[~mask] == 0).all()
    assert (r[mask] != 0).any()


# =================================================================== report
def main(argv):
    pat = argv[1] if len(argv) > 1 else ''
    what = argv[2] if len(argv) > 2 else 'force,dist'
    ids = [e for e in ENV_IDS if pat in e]
    if 'force' in what:
        print('== state forcing (one step from the CPU state, %d samples per id)' % (FORCE_ENVS * FORCE_STEPS))
        for eid in ids:
            print(eid, run_state_forcing(eid), flush=True)
            if 'Humanoid' in eid:
                print(eid, '[CPU solver forced to Newton]', run_state_forcing(eid, cpu_solver='newton'), flush=True)
    if 'dist' in what:
        print('== distribution (random policy, %d CPU episodes vs %d GPU worlds)' % (DIST_CPU_EPISODES, DIST_GPU_WORLDS))
        for eid in ids:
            res = run_distribution(eid)
            s = '  '.join(f"{k}: cpu {v['cpu_mean']:.2f}±{v['cpu_std']:.2f} gpu {v['gpu_mean']:.2f}±{v['gpu_std']:.2f} "
                          f"(z={v['z']:+.2f})" for k, v in res.items())
            print(f'{eid:30s} {s}', flush=True)


if __name__ == '__main__':
    main(sys.argv)
