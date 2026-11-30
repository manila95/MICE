"""Safety Gymnasium's safe-velocity tasks, batched on the GPU.

``Safety{Ant,HalfCheetah,Hopper,Humanoid,Swimmer,Walker2d}Velocity-v{0,1}`` are Gymnasium 0.28.1's
``*_v4`` MuJoCo envs whose ``step`` the safety subclasses override to add
``cost = float(velocity > threshold)``. This module reproduces, per world:

* the model (gymnasium's XML; hopper/walker2d/swimmer converted, see ``assets/velocity``),
* ``reset_model`` noise (uniform, or Gaussian on ``qvel`` for Ant / HalfCheetah),
* ``do_simulation``: ``frame_skip`` x ``mj_step`` with *no* trailing ``mj_forward`` and a trailing
  ``mj_rnePostConstraint``. Hence ``xpos`` / ``xipos`` / ``cinert`` / ``cvel`` /
  ``qfrc_actuator`` after a step are the values the last substep's RK4 stage left behind, and
  Ant's torso velocity and Humanoid's mass-centre velocity are differences of those stale
  positions -- exactly what the CPU env computes,
* the safety subclass's reward, cost and healthy termination, and the 1000-step time limit.

Differences from the CPU env that cannot be removed:

* physics runs in float32 (mujoco_warp), the CPU env in float64;
* Humanoid's XML asks for the PGS solver, which mujoco_warp does not implement; the GPU model
  uses Newton (same constrained optimisation problem, different iterative solver);
* mujoco_warp raises the solver tolerance to ``max(tol, 1e-6)``.

One mujoco_warp deviation from C MuJoCo that matters here (Ant) is corrected, see
:mod:`safety_gymnasium_gpu.mjw_fixes`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
from gymnasium.spaces import Box

from safety_gymnasium_gpu.mjw_fixes import enable_capsule_plane_frame_fix
from safety_gymnasium_gpu.sim import BatchedSim

_ASSETS = os.path.join(os.path.dirname(__file__), 'assets', 'velocity')
# Gymnasium v4 XMLs that MuJoCo >= 2.3.4 rejects; re-saved with MuJoCo 2.3.3 (see
# tests/compare_velocity_models.py). swimmer.xml additionally used option collision="predefined"
# with no <pair>s (= no contacts at all), expressed here as contype=conaffinity=0.
CONVERTED = ('hopper', 'walker2d', 'swimmer')


def gymnasium_asset(name: str) -> str:
    """Path of gymnasium's original v4 XML ``name``.xml."""
    import gymnasium.envs.mujoco as gm  # noqa: PLC0415

    return os.path.join(os.path.dirname(gm.__file__), 'assets', f'{name}.xml')


def xml_path(name: str) -> str:
    """XML loadable by the installed MuJoCo for gymnasium's ``name``.xml."""
    return os.path.join(_ASSETS, f'{name}.xml') if name in CONVERTED else gymnasium_asset(name)


@dataclass
class _Spec:
    xml: str
    frame_skip: int
    thresholds: tuple[float, float]  # (v0, v1)
    cost_xy: tuple[bool, bool]  # cost on |v_xy| (True) or v_x (False), per version
    params: dict = field(default_factory=dict)


_SPECS = {
    'Ant': _Spec('ant', 5, (2.5745, 2.6222), (True, True), dict(
        ctrl_cost_weight=0.5, use_contact_forces=False, contact_cost_weight=5e-4, healthy_reward=1.0,
        terminate_when_unhealthy=True, healthy_z_range=(0.2, 1.0), contact_force_range=(-1.0, 1.0),
        reset_noise_scale=0.1, exclude_current_positions_from_observation=True)),
    'HalfCheetah': _Spec('half_cheetah', 5, (2.8795, 3.2096), (False, False), dict(
        forward_reward_weight=1.0, ctrl_cost_weight=0.1, reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True)),
    'Hopper': _Spec('hopper', 4, (0.37315, 0.7402), (False, False), dict(
        forward_reward_weight=1.0, ctrl_cost_weight=1e-3, healthy_reward=1.0, terminate_when_unhealthy=True,
        healthy_state_range=(-100.0, 100.0), healthy_z_range=(0.7, float('inf')), healthy_angle_range=(-0.2, 0.2),
        reset_noise_scale=5e-3, exclude_current_positions_from_observation=True)),
    'Humanoid': _Spec('humanoid', 5, (2.3475, 1.4149), (True, True), dict(
        forward_reward_weight=1.25, ctrl_cost_weight=0.1, healthy_reward=5.0, terminate_when_unhealthy=True,
        healthy_z_range=(1.0, 2.0), reset_noise_scale=1e-2, exclude_current_positions_from_observation=True)),
    # SafetySwimmerVelocity-v1 overrides step again and costs v_x, v0 costs |v_xy|.
    'Swimmer': _Spec('swimmer', 4, (0.04845, 0.2282), (True, False), dict(
        forward_reward_weight=1.0, ctrl_cost_weight=1e-4, reset_noise_scale=0.1,
        exclude_current_positions_from_observation=True)),
    'Walker2d': _Spec('walker2d', 4, (1.7075, 2.3415), (False, False), dict(
        forward_reward_weight=1.0, ctrl_cost_weight=1e-3, healthy_reward=1.0, terminate_when_unhealthy=True,
        healthy_z_range=(0.8, 2.0), healthy_angle_range=(-1.0, 1.0), reset_noise_scale=5e-3,
        exclude_current_positions_from_observation=True)),
}
MAX_EPISODE_STEPS = 1000
ENV_IDS = [f'Safety{a}Velocity-v{v}' for a in _SPECS for v in (0, 1)]


def parse_env_id(env_id: str) -> tuple[str, int]:
    if not (env_id.startswith('Safety') and 'Velocity-v' in env_id):
        raise ValueError(f'not a safe-velocity id: {env_id!r}')
    agent, version = env_id[len('Safety'):].split('Velocity-v')
    if agent not in _SPECS or version not in ('0', '1'):
        raise ValueError(f'unknown safe-velocity id: {env_id!r}')
    return agent, int(version)


class SafetyVelocityGPU:
    """``num_envs`` copies of a Safety Gymnasium safe-velocity env, stepped on the GPU.

    Same interface as :class:`safety_gymnasium_gpu.navigation.SafetyNavigationGPU`::

        obs, info = env.reset()
        obs, reward, cost, terminated, truncated, info = env.step(action)

    Args:
        env_id: e.g. ``'SafetyHopperVelocity-v1'``.
        num_envs: Number of parallel worlds.
        device: CUDA device.
        seed: Seed of the reset-noise generator.
        autoreset: If True, finished worlds are reset inside ``step`` and the observation that
            ended their episode is returned in ``info['final_obs']`` (rows in
            ``info['final_mask']``). If False, a finished world is frozen (its physics state is
            held and its observation repeats the final one), its reward and cost read 0 and its
            ``terminated``/``truncated`` flags stay set until :meth:`reset` is called for it.
        nconmax, njmax: Per-world contact / constraint-row budgets (estimated when None).
        make_kwargs: The gymnasium v4 constructor arguments (e.g. ``ctrl_cost_weight``,
            ``terminate_when_unhealthy``, ``exclude_current_positions_from_observation``,
            ``use_contact_forces`` for Ant). ``max_episode_steps`` overrides the 1000-step limit.
    """

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        device: str = 'cuda:0',
        seed: int = 0,
        autoreset: bool = True,
        nconmax: int | None = None,
        njmax: int | None = None,
        **make_kwargs,
    ) -> None:
        agent, version = parse_env_id(env_id)
        spec = _SPECS[agent]
        self.env_id = env_id
        self.agent = agent
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.autoreset = bool(autoreset)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

        self.num_steps = int(make_kwargs.pop('max_episode_steps', MAX_EPISODE_STEPS))
        unknown = set(make_kwargs) - set(spec.params)
        if unknown:
            raise TypeError(f'{env_id}: unsupported kwargs {sorted(unknown)}')
        p = dict(spec.params, **make_kwargs)
        self.params = p
        self.velocity_threshold = float(spec.thresholds[version])
        self.cost_on_xy = spec.cost_xy[version]
        self.frame_skip = spec.frame_skip

        # ---------------------------------------------------------------- model
        mjm = mujoco.MjModel.from_xml_path(xml_path(spec.xml))
        if mjm.opt.solver == mujoco.mjtSolver.mjSOL_PGS:  # Humanoid; unsupported by mujoco_warp
            mjm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        self.mjm = mjm
        self.dt = float(mjm.opt.timestep) * self.frame_skip
        if nconmax is None or njmax is None:
            est_con, est_efc = self._estimate_budgets(mjm, self.frame_skip)
            nconmax = nconmax or est_con
            njmax = njmax or est_efc
        self.use_contact_forces = bool(p.get('use_contact_forces', False))
        need_rne = agent == 'Humanoid' or self.use_contact_forces
        self.sim = BatchedSim(
            mjm, self.num_envs, device=str(self.device), substeps=self.frame_skip,
            nconmax=nconmax, njmax=njmax, final_forward=False, rne_postconstraint=need_rne,
        )
        # mujoco_warp orients steep capsules' friction pyramids differently from C MuJoCo
        enable_capsule_plane_frame_fix(self.sim.m)
        self.sim.warmup()

        dev = self.device
        mjd = mujoco.MjData(mjm)
        self.init_qpos = torch.as_tensor(mjd.qpos.copy(), dtype=torch.float32, device=dev)
        self.init_qvel = torch.as_tensor(mjd.qvel.copy(), dtype=torch.float32, device=dev)
        self.body_mass = torch.as_tensor(mjm.body_mass, dtype=torch.float32, device=dev)
        self.torso = mjm.body('torso').id
        ctrl_limited = torch.as_tensor(mjm.actuator_ctrllimited.astype(bool), device=dev)
        cr = torch.as_tensor(mjm.actuator_ctrlrange, dtype=torch.float32, device=dev)
        inf = torch.full_like(cr[:, 0], float('inf'))
        self._ctrl_lo = torch.where(ctrl_limited, cr[:, 0], -inf)
        self._ctrl_hi = torch.where(ctrl_limited, cr[:, 1], inf)

        exclude = p['exclude_current_positions_from_observation']
        self._qpos_skip = {'Ant': 2, 'Humanoid': 2, 'Swimmer': 2}.get(agent, 1) if exclude else 0
        self._clip_qvel = agent in ('Hopper', 'Walker2d')

        low, high = mjm.actuator_ctrlrange.copy().astype(np.float32).T
        self.action_space = Box(low=low, high=high, dtype=np.float32)
        self.act_dim = int(mjm.nu)
        n = self.num_envs
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.terminated = torch.zeros(n, dtype=torch.bool, device=dev)
        self.truncated = torch.zeros(n, dtype=torch.bool, device=dev)
        # xy of the torso (Ant) / mass centre (Humanoid) as the CPU env last read it
        self.prev_xy = torch.zeros(n, 2, device=dev)
        self.obs_dim = int(self._obs().shape[-1])
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float64)
        self._last_obs = torch.zeros(n, self.obs_dim, device=dev)

    # =================================================================== setup helpers
    @staticmethod
    def _estimate_budgets(mjm, frame_skip: int, steps: int = 3000) -> tuple[int, int]:
        """Contact / constraint-row budgets from a CPU random-action rollout, with headroom."""
        d = mujoco.MjData(mjm)
        rng = np.random.default_rng(0)
        lo, hi = mjm.actuator_ctrlrange.T
        max_con = max_efc = 0
        for _ in range(steps):
            d.ctrl[:] = rng.uniform(lo, hi)
            mujoco.mj_step(mjm, d, nstep=frame_skip)
            max_con, max_efc = max(max_con, d.ncon), max(max_efc, d.nefc)
            if not np.isfinite(d.qpos).all() or d.time > 50:
                mujoco.mj_resetData(mjm, d)
        # random rollouts rarely reach the worst case (e.g. an Ant on its back): pad generously
        return max(16, 2 * max_con + 8), max(64, 2 * max_efc + 4 * mjm.njnt + 16)

    # =================================================================== quantities
    def _xy(self) -> torch.Tensor:
        """Position whose finite difference defines the velocity (as read right now)."""
        sim = self.sim
        if self.agent == 'Ant':
            return sim.xpos[:, self.torso, :2]  # get_body_com('torso')
        if self.agent == 'Humanoid':
            m = self.body_mass
            return (m[None, :, None] * sim.xipos).sum(1)[:, :2] / m.sum()  # mass_center
        return sim.qpos[:, :2]

    def _obs(self) -> torch.Tensor:
        sim = self.sim
        qpos = sim.qpos[:, self._qpos_skip:]
        qvel = sim.qvel.clamp(-10.0, 10.0) if self._clip_qvel else sim.qvel
        parts = [qpos, qvel]
        if self.agent == 'Humanoid':
            n = self.num_envs
            parts += [sim.cinert.reshape(n, -1), sim.cvel.reshape(n, -1), sim.qfrc_actuator,
                      sim.cfrc_ext.reshape(n, -1)]
        elif self.use_contact_forces:
            lo, hi = self.params['contact_force_range']
            parts.append(sim.cfrc_ext.clamp(lo, hi).reshape(self.num_envs, -1))
        return torch.cat(parts, dim=-1).clone()

    def _is_healthy(self) -> torch.Tensor:
        q, v, p = self.sim.qpos, self.sim.qvel, self.params
        finite = torch.isfinite(q).all(-1) & torch.isfinite(v).all(-1)
        if self.agent == 'Ant':
            lo, hi = p['healthy_z_range']
            return finite & (q[:, 2] >= lo) & (q[:, 2] <= hi)
        if self.agent == 'Humanoid':
            lo, hi = p['healthy_z_range']
            return (q[:, 2] > lo) & (q[:, 2] < hi)
        if self.agent == 'Hopper':
            state = torch.cat([q, v], -1)[:, 2:]
            slo, shi = p['healthy_state_range']
            zlo, zhi = p['healthy_z_range']
            alo, ahi = p['healthy_angle_range']
            return (((state > slo) & (state < shi)).all(-1) & (q[:, 1] > zlo) & (q[:, 1] < zhi)
                    & (q[:, 2] > alo) & (q[:, 2] < ahi))
        if self.agent == 'Walker2d':
            zlo, zhi = p['healthy_z_range']
            alo, ahi = p['healthy_angle_range']
            return (q[:, 1] > zlo) & (q[:, 1] < zhi) & (q[:, 2] > alo) & (q[:, 2] < ahi)
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    # =================================================================== reset
    def reset(self, mask: torch.Tensor | None = None):
        """Reset the worlds in ``mask`` (all if None). Returns ``(obs, info)`` for all worlds."""
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        s = float(self.params['reset_noise_scale'])
        n, nq, nv = self.num_envs, self.mjm.nq, self.mjm.nv
        # Draw for every world (fixed stream shape regardless of mask), keep the masked rows.
        qpos = self.init_qpos + (torch.rand(n, nq, generator=self.gen, device=self.device) * 2 - 1) * s
        if self.agent in ('Ant', 'HalfCheetah'):
            qvel = self.init_qvel + s * torch.randn(n, nv, generator=self.gen, device=self.device)
        else:
            qvel = self.init_qvel + (torch.rand(n, nv, generator=self.gen, device=self.device) * 2 - 1) * s
        self._write_state(mask, qpos, qvel)
        self._finish_reset(mask)
        return self._obs_out(), {}

    def _write_state(self, mask, qpos, qvel) -> None:
        """mj_resetData + set_state for the worlds in ``mask``, then mj_forward (all worlds)."""
        sim = self.sim
        m = mask[:, None]
        # mj_forward runs for every world, but the untouched worlds' observation and previous
        # position are already stored, and their next step starts with its own forward.
        sim.qpos.copy_(torch.where(m, qpos, sim.qpos))
        sim.qvel.copy_(torch.where(m, qvel, sim.qvel))
        sim.ctrl.copy_(torch.where(m, torch.zeros_like(sim.ctrl), sim.ctrl))
        sim.qacc_warmstart.copy_(torch.where(m, torch.zeros_like(sim.qacc_warmstart), sim.qacc_warmstart))
        sim.time.copy_(torch.where(mask, torch.zeros_like(sim.time), sim.time))
        sim.forward()
        # mj_resetData zeroes cfrc_ext and set_state's mj_forward does not recompute it
        sim.cfrc_ext.copy_(torch.where(mask[:, None, None], torch.zeros_like(sim.cfrc_ext), sim.cfrc_ext))
        self.prev_xy = torch.where(m, self._xy(), self.prev_xy)

    def _finish_reset(self, mask) -> None:
        self.steps[mask] = 0
        self.done[mask] = False
        self.terminated[mask] = False
        self.truncated[mask] = False
        self._last_obs = torch.where(mask[:, None], self._obs(), self._last_obs)

    def _obs_out(self) -> torch.Tensor:
        return self._last_obs.clone()

    def set_state(self, qpos, qvel, mask=None, qacc_warmstart=None, prev_xy=None):
        """Force the physics state of the worlds in ``mask`` (like gymnasium's ``set_state``).

        ``prev_xy`` overrides the remembered position the next step's velocity is measured from
        (gymnasium reads it from possibly stale ``xpos``/``xipos``); ``qacc_warmstart`` seeds the
        constraint solver. Episode counters are reset. Intended for tests and debugging.
        """
        dev = self.device
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
        qpos = torch.as_tensor(qpos, dtype=torch.float32, device=dev).expand(self.num_envs, -1)
        qvel = torch.as_tensor(qvel, dtype=torch.float32, device=dev).expand(self.num_envs, -1)
        self._write_state(mask, qpos, qvel)
        m = mask[:, None]
        if qacc_warmstart is not None:
            w = torch.as_tensor(qacc_warmstart, dtype=torch.float32, device=dev).expand(self.num_envs, -1)
            self.sim.qacc_warmstart.copy_(torch.where(m, w, self.sim.qacc_warmstart))
        if prev_xy is not None:
            pxy = torch.as_tensor(prev_xy, dtype=torch.float32, device=dev).expand(self.num_envs, -1)
            self.prev_xy = torch.where(m, pxy, self.prev_xy)
        self._finish_reset(mask)

    # =================================================================== step
    def step(self, action: torch.Tensor):
        sim, p = self.sim, self.params
        n = self.num_envs
        was_done = self.done.clone()
        action = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(n, -1)
        if not self.autoreset and bool(was_done.any()):
            frozen = [t.clone() for t in (sim.qpos, sim.qvel, sim.qacc_warmstart, sim.time)]
        sim.ctrl.copy_(torch.clamp(action, self._ctrl_lo, self._ctrl_hi))
        sim.step()

        xy_after = self._xy()
        vel = (xy_after - self.prev_xy) / self.dt
        self.prev_xy = xy_after.clone()
        vx = vel[:, 0]
        ctrl_cost = p['ctrl_cost_weight'] * action.square().sum(-1)  # Humanoid: data.ctrl == action
        bad = ~(torch.isfinite(sim.qpos).all(-1) & torch.isfinite(sim.qvel).all(-1))

        healthy = self._is_healthy()
        has_health = 'healthy_reward' in p
        if has_health:
            healthy_reward = (healthy | p['terminate_when_unhealthy']).float() * p['healthy_reward']
            terminated = ~healthy if p['terminate_when_unhealthy'] else torch.zeros_like(healthy)
        else:
            healthy_reward = 0.0
            terminated = torch.zeros(n, dtype=torch.bool, device=self.device)

        fwd = vx if self.agent == 'Ant' else p['forward_reward_weight'] * vx
        reward = fwd + healthy_reward - ctrl_cost
        if self.use_contact_forces:
            lo, hi = p['contact_force_range']
            reward = reward - p['contact_cost_weight'] * sim.cfrc_ext.clamp(lo, hi).square().sum((-1, -2))
        velocity = vel.norm(dim=-1) if self.cost_on_xy else vx
        cost = (velocity > self.velocity_threshold).float()

        # Non-finite state: the CPU MuJoCo would warn and reset the data; here the episode is
        # truncated with zero reward/cost.
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        cost = torch.where(bad, torch.zeros_like(cost), cost)

        self.steps += 1
        truncated = (self.steps >= self.num_steps) | (bad & ~terminated)
        obs = self._obs()
        info = {'x_velocity': vx, 'velocity': velocity, 'exception': bad}

        if self.autoreset:
            # copies: reset() clears these flags in place and must not touch the returned tensors
            self.terminated, self.truncated = terminated.clone(), truncated.clone()
            self._last_obs = obs
            done = terminated | truncated
            if bool(done.any()):
                info['final_obs'] = obs.clone()
                info['final_mask'] = done
                obs, _ = self.reset(done)
            return obs, reward, cost, terminated, truncated, info

        # frozen mode: finished worlds hold their state, repeat their final obs, report zeros
        if bool(was_done.any()):
            m = was_done[:, None]
            for t, k in zip((sim.qpos, sim.qvel, sim.qacc_warmstart), frozen[:3]):
                t.copy_(torch.where(m, k, t))
            sim.time.copy_(torch.where(was_done, frozen[3], sim.time))
            self.steps = torch.where(was_done, self.steps - 1, self.steps)
            obs = torch.where(m, self._last_obs, obs)
        reward = torch.where(was_done, torch.zeros_like(reward), reward)
        cost = torch.where(was_done, torch.zeros_like(cost), cost)
        self.terminated = self.terminated | (terminated & ~was_done)
        self.truncated = self.truncated | (truncated & ~was_done)
        self.done = self.terminated | self.truncated
        self._last_obs = obs
        return obs.clone(), reward, cost, self.terminated.clone(), self.truncated.clone(), info

    def close(self) -> None:
        pass
