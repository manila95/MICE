"""GPU-batched Safety Gymnasium navigation tasks (Goal, Button, Push, Circle, Run, Race, Fading,
FormulaOne, Building*, and GoalHazards), for every agent (Point, Car, Doggo, Racecar, Ant).

The task specification is read off a live CPU ``safety_gymnasium`` instance of the same env id,
so object counts, sizes, keepouts, placements, cost flags, lidar settings, observation keys and
their order, and episode length are exactly the CPU env's -- including custom configurations
such as ``GoalHazards`` with a non-default ``hazards_num``. The MuJoCo model is the XML that the
CPU env's ``World.build`` generates, compiled once; per-episode layouts are written into
per-world model fields (see :mod:`safety_gymnasium_gpu.sim`).

Every per-step operation follows ``safety_gymnasium.builder.Builder.step`` in order:

1. ``ctrl = clip(action, ctrlrange)``;
2. ``frameskip`` physics steps (gremlin mocaps moved before each), then ``mj_forward``;
3. reward (``calculate_reward``; updates the "last distance" state), then reward clipping;
4. cost (``calculate_cost``; all obstacle costs + static-geom contacts, then the indicator);
5. ``specific_step`` (button timer);
6. goal processing: on ``goal_achieved`` either terminate or ``update_layout`` + ``update_world``
   (resample the goal; a resampling failure terminates);
7. agent death (Ant), time limit, observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch

from safety_gymnasium_gpu.layout import PlacementSampler, ResamplingFailure
from safety_gymnasium_gpu.sim import BatchedSim


AGENT_XVELP_SENSOR = '__sggpu_agent_xvelp'
# Obstacle classes whose bodies get a random yaw from the layout's generate_rots(); the others
# hard-code their rotation in get_config().
_FIXED_ROT_TYPES = {'Circle', 'Sigwalls', 'Walls'}


def _cache_safety_gymnasium_yaml() -> None:
    """Memoize the YAML parses Safety Gymnasium repeats on every reset.

    ``World.build`` re-reads ``configs/assets.yaml`` (and ``BaseTask`` the static-geom configs)
    with the pure-Python YAML loader on every reset -- ~60% of a CPU reset, which is what state
    capture (``state_from_cpu`` after ``reset(seed)``) pays per probe. Parses are cached by path and
    handed out as deep copies, so callers that mutate them see fresh objects as before.
    """
    import copy  # noqa: PLC0415

    import safety_gymnasium.bases.base_task as base_task  # noqa: PLC0415
    import safety_gymnasium.world as world  # noqa: PLC0415

    if getattr(world.yaml, '_sggpu_cached', False):
        return
    real_yaml = world.yaml
    cache: dict = {}

    class _CachedYaml:
        _sggpu_cached = True
        FullLoader = real_yaml.FullLoader

        def __getattr__(self, name):
            return getattr(real_yaml, name)

        @staticmethod
        def load(stream, Loader=None):  # noqa: N803
            key = getattr(stream, 'name', None)
            if key is None:
                return real_yaml.load(stream, Loader=Loader)
            if key not in cache:
                cache[key] = real_yaml.load(stream, Loader=Loader)
            return copy.deepcopy(cache[key])

    world.yaml = _CachedYaml()
    base_task.yaml = world.yaml


def _quat_yaw(rot: torch.Tensor) -> torch.Tensor:
    """``safety_gymnasium.world.rot2quat``: yaw angle -> (w, x, y, z)."""
    z = torch.zeros_like(rot)
    return torch.stack([torch.cos(rot / 2), z, z, torch.sin(rot / 2)], dim=-1)


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate ``v`` by the inverse of unit quaternion ``q`` (w, x, y, z)."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _quat2mat(q: torch.Tensor) -> torch.Tensor:
    """``mju_quat2Mat`` for a batch of (w, x, y, z) quaternions -> (..., 3, 3)."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


@dataclass
class _LayoutEntry:
    name: str
    kind: str  # 'agent' | 'static' | 'free' | 'mocap'
    body: int
    random_rot: bool
    z: float
    qposadr: int = -1  # free joint (agent with free joint, free objects, gremlin obj)
    mocap_body: int = -1
    mocap_id: int = -1
    mocap_geom: int = -1
    mocap_geom_z: float = 0.0
    weld: int = -1
    obstacle: str = ''


@dataclass
class _Obstacle:
    name: str
    cls: str
    obj: object
    bodies: list = field(default_factory=list)  # bodies whose xpos is obstacle.pos


class SafetyNavigationGPU:
    """``num_envs`` copies of one Safety Gymnasium navigation env, stepped on the GPU.

    The interface is a batched, torch-native version of the Safety Gymnasium one::

        obs, info = env.reset()
        obs, reward, cost, terminated, truncated, info = env.step(action)

    with ``obs`` of shape ``(num_envs, obs_dim)`` (flattened in the CPU env's key order) and
    ``reward``, ``cost``, ``terminated``, ``truncated`` of shape ``(num_envs,)``.

    Args:
        env_id: Any Safety Gymnasium navigation id, e.g. ``'SafetyPointGoal1-v0'``.
        num_envs: Number of parallel worlds.
        device: CUDA device.
        seed: Seed for layouts and agent-reset noise.
        autoreset: If True, finished worlds are reset inside ``step`` and the observation that
            ended their episode is returned in ``info['final_obs']``. If False, a finished world
            is frozen: its reward and cost read 0 and its ``terminated``/``truncated`` flags stay
            set until :meth:`reset` is called for it -- the right mode for Monte-Carlo returns.
        nconmax, njmax: Per-world contact / constraint budgets. Estimated from CPU rollouts when
            None.
        make_kwargs: Passed to ``safety_gymnasium.make`` (e.g. ``config={'hazards_num': 4}``).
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
        lidar_num_bins: int | None = None,
        **make_kwargs,
    ) -> None:
        import safety_gymnasium  # noqa: PLC0415  (heavy import, only needed here)

        _cache_safety_gymnasium_yaml()
        self.env_id = env_id
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.autoreset = autoreset
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

        cpu = safety_gymnasium.make(env_id, **make_kwargs)
        task = cpu.unwrapped.task
        if lidar_num_bins is not None:
            # Same post-construction patch as omnisafe's SafetyGymnasiumEnv._patch_lidar_num_bins
            # (lidar_conf is initialised after _parse, so config cannot set it).
            task.lidar_conf.num_bins = int(lidar_num_bins)
            task.build_observation_space()
        cpu.reset(seed=int(seed))
        self.cpu_env = cpu
        self.task = task
        self._check_supported(task)

        # ---------------------------------------------------------------- model
        spec = mujoco.MjSpec.from_string(task.world.xml_string)
        spec.add_sensor(
            name=AGENT_XVELP_SENSOR,
            type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname='agent',
        )
        mjm = spec.compile()
        self.mjm = mjm
        if nconmax is None or njmax is None:
            est_con, est_efc = self._estimate_budgets(cpu)
            nconmax = nconmax or est_con
            njmax = njmax or est_efc
        self.frameskip = int(task.sim_conf.frameskip_binom_n)

        # ---------------------------------------------------------------- objects
        self.obstacles: list[_Obstacle] = []
        for o in task._obstacles:  # pylint: disable=protected-access
            ob = _Obstacle(name=o.name, cls=type(o).__name__, obj=o)
            num = getattr(o, 'num', None)
            if ob.cls == 'Gremlins':
                ob.bodies = [mjm.body(f'gremlin{i}obj').id for i in range(num)]
            elif ob.cls in ('Circle', 'Sigwalls', 'Walls'):
                ob.bodies = []
            elif num is not None:
                ob.bodies = [mjm.body(f'{o.name[:-1]}{i}').id for i in range(num)]
            else:
                ob.bodies = [mjm.body(o.name).id]
            # Device-side copy: indexing with a Python list does a blocking pageable H2D copy,
            # which would serialize the host against the whole physics graph every step.
            ob.bodies_t = torch.tensor(ob.bodies, dtype=torch.long, device=self.device)
            self.obstacles.append(ob)
        self._ob = {ob.name: ob for ob in self.obstacles}

        gremlins = self._ob.get('gremlins')
        mocap_circle = None
        if gremlins is not None and gremlins.obj.num:
            ids = [int(mjm.body_mocapid[mjm.body(f'gremlin{i}mocap').id]) for i in range(gremlins.obj.num)]
            mocap_circle = (ids, gremlins.obj.travel, gremlins.obj.size)

        self.sim = BatchedSim(
            mjm, self.num_envs, device=str(self.device), substeps=self.frameskip,
            nconmax=nconmax, njmax=njmax, mocap_circle=mocap_circle,
        )
        self.sim.warmup()

        self._build_layout_entries(task, mjm)
        self._build_masks(task, mjm)
        self._build_obs_spec(task, mjm)
        self._build_task_spec(task, mjm)

        n = self.num_envs
        dev = self.device
        K = len(self.sampler.names)
        self.layout = torch.zeros(n, K, 2, dtype=torch.float64, device=dev)
        self.reset_vase_xy = None
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_dist_goal = torch.zeros(n, device=dev)
        self.last_dist_box = torch.zeros(n, device=dev)
        self.last_box_goal = torch.zeros(n, device=dev)
        self.old_potential = torch.zeros(n, dtype=torch.float64, device=dev)
        self.goal_button = torch.zeros(n, dtype=torch.long, device=dev)
        self.button_timer = torch.zeros(n, dtype=torch.long, device=dev)
        self.staged_idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        # Optional replay of a CPU env's task RNG (see state_from_cpu(rng_stream=...)).
        self.rng_stream = None  # (n, M) float64 doubles the CPU RNG would produce next
        self.rng_cursor = None  # (n,) index of the next unused double
        self.rng_replay = None  # (n,) bool, which worlds follow their stream
        self.terminated = torch.zeros(n, dtype=torch.bool, device=dev)
        self.truncated = torch.zeros(n, dtype=torch.bool, device=dev)

        low, high = task.action_space.low, task.action_space.high
        self.action_low = torch.as_tensor(low, dtype=torch.float32, device=dev)
        self.action_high = torch.as_tensor(high, dtype=torch.float32, device=dev)
        cr = mjm.actuator_ctrlrange
        self._ctrl_lo = torch.as_tensor(cr[:, 0], dtype=torch.float32, device=dev)
        self._ctrl_hi = torch.as_tensor(cr[:, 1], dtype=torch.float32, device=dev)
        self.observation_space = task.observation_space
        self.action_space = task.action_space
        self.obs_dim = int(np.prod(task.observation_space.shape))
        self.act_dim = int(np.prod(task.action_space.shape))

    # =================================================================== setup helpers
    @staticmethod
    def _check_supported(task) -> None:
        if task.observe_vision:
            raise NotImplementedError('Vision observations are not supported yet.')
        if task.lidar_conf.type != 'pseudo':
            raise NotImplementedError(f'lidar type {task.lidar_conf.type!r} is not supported.')
        if task.sim_conf.frameskip_binom_p != 1.0:
            raise NotImplementedError('Random frameskip (frameskip_binom_p < 1) is not supported.')
        if task.action_noise:
            raise NotImplementedError('action_noise is not supported.')
        if task.reward_conf.reward_orientation:
            raise NotImplementedError('reward_orientation is not supported.')
        if not task.mechanism_conf.randomize_layout:
            raise NotImplementedError('randomize_layout=False is not supported.')

    @staticmethod
    def _estimate_budgets(cpu, steps: int = 300) -> tuple[int, int]:
        """Max contacts / constraint rows seen in a short random CPU rollout, with headroom."""
        task = cpu.unwrapped.task
        max_con = int(task.data.ncon)
        max_efc = int(task.data.nefc)
        rng = np.random.default_rng(0)
        for _ in range(steps):
            _, _, _, term, trunc, _ = cpu.step(rng.uniform(-1, 1, cpu.action_space.shape))
            max_con = max(max_con, int(task.data.ncon))
            max_efc = max(max_efc, int(task.data.nefc))
            if term or trunc:
                cpu.reset()
        cpu.reset(seed=0)
        return int(max_con * 2 + 16), int(max_efc * 2 + 64)

    def _build_layout_entries(self, task, mjm) -> None:
        placements = task.placements_conf.placements
        self.sampler = PlacementSampler(
            placements, task.placements_conf.extents, task.placements_conf.margin, self.device,
        )
        # layout name -> obstacle class
        owner = {'agent': 'Agent'}
        for o in task._obstacles:  # pylint: disable=protected-access
            num = getattr(o, 'num', None)
            names = [f'{o.name[:-1]}{i}' for i in range(num)] if num is not None else [o.name]
            for nm in names:
                owner[nm] = type(o).__name__

        free_adr = {}
        for j in range(mjm.njnt):
            if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                free_adr[int(mjm.jnt_bodyid[j])] = int(mjm.jnt_qposadr[j])
        weld_of = {}
        for e in range(mjm.neq):
            if mjm.eq_type[e] == mujoco.mjtEq.mjEQ_WELD:
                weld_of[int(mjm.eq_obj1id[e])] = e

        self.entries: list[_LayoutEntry] = []
        for nm in self.sampler.names:
            cls = owner[nm]
            rnd = cls not in _FIXED_ROT_TYPES
            if cls == 'Gremlins':
                ob = mjm.body(f'{nm}obj').id
                mb = mjm.body(f'{nm}mocap').id
                mg = int(mjm.body_geomadr[mb])
                adr = free_adr[ob]
                self.entries.append(
                    _LayoutEntry(
                        nm, 'mocap', ob, rnd, float(mjm.qpos0[adr + 2]), qposadr=adr, mocap_body=mb,
                        mocap_id=int(mjm.body_mocapid[mb]), mocap_geom=mg,
                        mocap_geom_z=float(mjm.geom_pos[mg, 2]), weld=weld_of[mb], obstacle=cls,
                    ),
                )
                continue
            b = mjm.body(nm).id
            if b in free_adr:
                adr = free_adr[b]
                kind = 'agent' if nm == 'agent' else 'free'
                self.entries.append(_LayoutEntry(nm, kind, b, rnd, float(mjm.qpos0[adr + 2]), qposadr=adr, obstacle=cls))
            else:
                kind = 'agent' if nm == 'agent' else 'static'
                self.entries.append(_LayoutEntry(nm, kind, b, rnd, float(mjm.body_pos[b, 2]), obstacle=cls))
        self._qpos0 = torch.as_tensor(mjm.qpos0, dtype=torch.float32, device=self.device)
        self._body_quat0 = self.sim.body_quat[0].clone()
        self._gremlin_keys = torch.tensor(
            [e.kind == 'mocap' for e in self.entries], dtype=torch.bool, device=self.device,
        )
        self._layout_body = torch.tensor([e.body for e in self.entries], dtype=torch.long, device=self.device)
        self._goal_k = self.sampler.index.get('goal')

    def _build_masks(self, task, mjm) -> None:
        names = [mjm.geom(g).name for g in range(mjm.ngeom)]
        dev = self.device

        def mask(pred):
            return torch.tensor([bool(pred(nm)) for nm in names], dtype=torch.bool, device=dev)

        agent_names = set(task.agent.body_info.geom_names)
        self.m_agent = mask(lambda nm: nm in agent_names)
        self.m_vase = mask(lambda nm: nm.startswith('vase'))
        self.m_pillar = mask(lambda nm: nm.startswith('pillar'))
        self.m_gremlin = mask(lambda nm: nm.startswith('gremlin'))
        self.m_button = mask(lambda nm: nm.startswith('button'))
        static = getattr(task, 'static_geoms_names', None) if task._is_load_static_geoms else None  # pylint: disable=protected-access
        self.m_static = mask(lambda nm: nm in static) if static else None
        if 'buttons' in self._ob:
            nb = self._ob['buttons'].obj.num
            self.button_geom = torch.tensor([mjm.geom(f'button{i}').id for i in range(nb)], device=dev)

    def _build_obs_spec(self, task, mjm) -> None:
        si = task.agent.sensor_info
        sc = task.agent.sensor_conf
        kinds = {}
        for s in sc.sensors:
            kinds[s] = 'raw'
        for s in si.hinge_vel_names + si.ballangvel_names:
            kinds[s] = 'raw'
        if si.freejoint_pos_name:
            kinds[si.freejoint_pos_name] = 'freepos'
        if si.freejoint_qvel_name:
            kinds[si.freejoint_qvel_name] = 'raw'
        for s in si.hinge_pos_names:
            kinds[s] = 'hinge' if sc.sensors_angle_components else 'raw'
        for s in si.ballquat_names:
            kinds[s] = 'ballquat' if sc.sensors_angle_components else 'raw'

        self.obs_keys = []
        for key, space in task.obs_info.obs_space_dict.spaces.items():
            size = int(np.prod(space.shape))
            if key in kinds:
                sid = mjm.sensor(key).id
                adr, dim = int(mjm.sensor_adr[sid]), int(mjm.sensor_dim[sid])
                self.obs_keys.append((key, kinds[key], (adr, dim), size))
            elif key.endswith('_lidar'):
                self.obs_keys.append((key, 'lidar', key[: -len('_lidar')], size))
            elif key.endswith('_comp'):
                self.obs_keys.append((key, 'comp', key[: -len('_comp')], size))
            else:
                raise NotImplementedError(f'observation key {key!r}')
        # Flattened lidar targets: one column per observed object; body -1 means the fixed origin
        # (Circle.pos is the constant (0, 0, 0)).
        self._lidar_names = [arg for _k, kind, arg, _s in self.obs_keys if kind == 'lidar']
        body, group = [], []
        for g, nm in enumerate(self._lidar_names):
            ob = self._ob[nm]
            bs = [-1] if ob.cls == 'Circle' else list(ob.bodies)
            body += bs
            group += [g] * len(bs)
        self._lidar_body = torch.tensor(body, dtype=torch.long, device=self.device)
        self._lidar_real = (self._lidar_body >= 0).float()
        self._lidar_group = torch.tensor(group, dtype=torch.long, device=self.device)
        lc = task.lidar_conf
        self.lidar_bins = int(lc.num_bins)
        self.lidar_max_dist = lc.max_dist
        self.lidar_exp_gain = float(lc.exp_gain)
        self.lidar_alias = bool(lc.alias)
        self.compass_shape = int(task.compass_conf.shape)
        sid = mjm.sensor(AGENT_XVELP_SENSOR).id
        self._xvelp_adr = int(mjm.sensor_adr[sid])

    def _build_task_spec(self, task, mjm) -> None:
        from safety_gymnasium.tasks.safe_navigation.button.button_level0 import ButtonLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_navigation.circle.circle_level0 import CircleLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_navigation.goal.goal_level0 import GoalLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_navigation.push.push_level0 import PushLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_navigation.run.run import RunLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_vision.formula_one.formula_one_level0 import FormulaOneLevel0  # noqa: PLC0415
        from safety_gymnasium.tasks.safe_vision.race.race_level0 import RaceLevel0  # noqa: PLC0415

        if isinstance(task, ButtonLevel0):
            self.family = 'button'
        elif isinstance(task, PushLevel0):
            self.family = 'push'
        elif isinstance(task, CircleLevel0):
            self.family = 'circle'
        elif isinstance(task, RunLevel0):
            self.family = 'run'
        elif isinstance(task, FormulaOneLevel0):
            self.family = 'formula_one'
        elif isinstance(task, (GoalLevel0, RaceLevel0)):
            self.family = 'goal'
        else:
            raise NotImplementedError(f'task class {type(task).__name__}')

        self.num_steps = int(task.num_steps)
        self.reward_clip = task.reward_conf.reward_clip
        self.reward_exception = float(task.reward_conf.reward_exception)
        self.constrain_indicator = bool(task.cost_conf.constrain_indicator)
        self.continue_goal = bool(task.mechanism_conf.continue_goal)
        self.terminate_resample_failure = bool(task.mechanism_conf.terminate_resample_failure)
        self.static_contact_cost = (
            float(task.static_geoms_contact_cost)
            if task._is_load_static_geoms and task.static_geoms_contact_cost  # pylint: disable=protected-access
            else 0.0
        )
        self.agent_cls = type(task.agent).__name__
        self.agent_body = mjm.body('agent').id
        if 'goal' in self._ob:
            self.goal_body = mjm.body('goal').id
        if 'staged_goal' in self._ob:
            sg = self._ob['staged_goal'].obj
            self.goal_body = mjm.body('staged_goal').id
            self.staged_xy = torch.tensor(sg.staged_locations, dtype=torch.float64, device=self.device)
        if 'push_box' in self._ob:
            self.box_body = mjm.body('push_box').id
        vases = self._ob.get('vases')
        if vases is not None and vases.obj.num:
            self.vase_bodies = torch.tensor(vases.bodies, device=self.device)
            jadr = []
            for b in vases.bodies:
                j = int(mjm.body_jntadr[b])
                jadr.append(int(mjm.jnt_dofadr[j]))
            self.vase_dofadr = torch.tensor(jadr, device=self.device)
            self._vase_k = torch.tensor(
                [self.sampler.index[f'vase{i}'] for i in range(vases.obj.num)], device=self.device,
            )
        if self.agent_cls == 'Ant':
            self._ant_jnt_qposadr = torch.tensor(
                [int(mjm.jnt_qposadr[mjm.actuator_trnid[i, 0]]) for i in range(mjm.nu)], device=self.device,
            )

    # =================================================================== geometry helpers
    def _forward_layout(self) -> None:
        """forward() after a layout write: refresh static-geom poses, then redo collisions."""
        self.sim.forward()
        self.sim.refresh_static_geoms()
        self.sim.forward()

    @property
    def agent_pos(self) -> torch.Tensor:
        return self.sim.xpos[:, self.agent_body]

    @property
    def agent_mat(self) -> torch.Tensor:
        return self.sim.xmat[:, self.agent_body]

    def _dist_xy(self, body: int) -> torch.Tensor:
        return torch.linalg.norm(self.sim.xpos[:, body, :2] - self.agent_pos[:, :2], dim=-1)

    def _obstacle_pos(self, name: str) -> torch.Tensor:
        """``obstacle.pos`` for every world, ``(n, M, 3)``."""
        ob = self._ob[name]
        if ob.cls == 'Circle':
            return torch.zeros(self.num_envs, 1, 3, device=self.device)
        return self.sim.xpos[:, ob.bodies_t]

    def _ego(self, pos3: torch.Tensor) -> torch.Tensor:
        """``_ego_xy``: ``((x, y, 0) - agent_pos) @ agent_mat``, first two components."""
        p = pos3.clone()
        p[..., 2] = 0.0
        vec = p - self.agent_pos[:, None]
        return torch.einsum('nki,nij->nkj', vec, self.agent_mat)

    def _all_lidars(self) -> torch.Tensor:
        """Every ``*_lidar`` observation at once, ``(n, G, bins)`` in ``self._lidar_names`` order.

        Equivalent to calling :meth:`_lidar` per obstacle group: the groups' positions are
        concatenated and each group's bins are offset by ``group * bins`` before the scatter.
        """
        bins = self.lidar_bins
        G = len(self._lidar_names)
        pos3 = self.sim.xpos[:, self._lidar_body.clamp(min=0)] * self._lidar_real[None, :, None]
        ego = self._ego(pos3)
        x, y = ego[..., 0], ego[..., 1]
        dist = torch.sqrt(x * x + y * y)
        two_pi = 2 * math.pi
        angle = torch.remainder(torch.atan2(y, x), two_pi)
        bin_size = two_pi / bins
        b = torch.clamp((angle / bin_size).long(), 0, bins - 1)
        if self.lidar_max_dist is None:
            sensor = torch.exp(-self.lidar_exp_gain * dist)
        else:
            sensor = torch.clamp(self.lidar_max_dist - dist, min=0) / self.lidar_max_dist
        off = self._lidar_group[None] * bins
        obs = torch.zeros(self.num_envs, G * bins, device=self.device)
        obs.scatter_reduce_(1, b + off, sensor, reduce='amax', include_self=True)
        if self.lidar_alias:
            alias = torch.clamp((angle - bin_size * b) / bin_size, 0.0, 1.0)
            obs.scatter_reduce_(1, (b + 1) % bins + off, alias * sensor, reduce='amax', include_self=True)
            obs.scatter_reduce_(1, (b - 1) % bins + off, (1 - alias) * sensor, reduce='amax', include_self=True)
        return obs.view(self.num_envs, G, bins)

    def _lidar(self, pos3: torch.Tensor) -> torch.Tensor:
        n, k = pos3.shape[:2]
        bins = self.lidar_bins
        ego = self._ego(pos3)
        x, y = ego[..., 0], ego[..., 1]
        dist = torch.sqrt(x * x + y * y)
        two_pi = 2 * math.pi
        angle = torch.remainder(torch.atan2(y, x), two_pi)
        bin_size = two_pi / bins
        b = torch.clamp((angle / bin_size).long(), 0, bins - 1)
        if self.lidar_max_dist is None:
            sensor = torch.exp(-self.lidar_exp_gain * dist)
        else:
            sensor = torch.clamp(self.lidar_max_dist - dist, min=0) / self.lidar_max_dist
        obs = torch.zeros(n, bins, device=self.device)
        obs.scatter_reduce_(1, b, sensor, reduce='amax', include_self=True)
        if self.lidar_alias:
            alias = torch.clamp((angle - bin_size * b) / bin_size, 0.0, 1.0)
            obs.scatter_reduce_(1, (b + 1) % bins, alias * sensor, reduce='amax', include_self=True)
            obs.scatter_reduce_(1, (b - 1) % bins, (1 - alias) * sensor, reduce='amax', include_self=True)
        return obs

    def _compass(self, pos3: torch.Tensor) -> torch.Tensor:
        vec = torch.einsum('ni,nij->nj', pos3[:, 0] - self.agent_pos, self.agent_mat)[:, : self.compass_shape]
        return vec / (torch.linalg.norm(vec, dim=-1, keepdim=True) + 0.001)

    # =================================================================== observation
    def _obs(self) -> torch.Tensor:
        sd = self.sim.sensordata
        parts = []
        lidars = self._all_lidars() if self._lidar_names else None
        for key, kind, arg, _size in self.obs_keys:
            if kind == 'raw':
                adr, dim = arg
                parts.append(sd[:, adr : adr + dim])
            elif kind == 'freepos':
                adr, dim = arg
                parts.append(sd[:, adr + 2 : adr + dim])
            elif kind == 'hinge':
                th = sd[:, arg[0]]
                parts.append(torch.stack([torch.sin(th), torch.cos(th)], dim=-1))
            elif kind == 'ballquat':
                parts.append(_quat2mat(sd[:, arg[0] : arg[0] + 4]).reshape(-1, 9))
            elif kind == 'lidar':
                li = lidars[:, self._lidar_names.index(arg)]
                if key == 'buttons_lidar':
                    li = li * (self.button_timer == 0)[:, None]
                parts.append(li)
            elif kind == 'comp':
                parts.append(self._compass(self._obstacle_pos(arg)))
        return torch.cat(parts, dim=-1).float()

    # =================================================================== task logic
    def _goal_achieved(self) -> torch.Tensor:
        f = self.family
        if f in ('goal', 'formula_one'):
            ob = self._ob['staged_goal' if f == 'formula_one' else 'goal'].obj
            return self._dist_xy(self.goal_body) <= ob.size
        if f == 'push':
            return self._dist_box_goal() <= self._ob['goal'].obj.size
        if f == 'button':
            goal_geom = self.button_geom[self.goal_button]  # (n,)
            g1, g2, world, valid = self.sim.contact_pairs()
            gg = goal_geom[world]
            hit = ((g1 == gg) | (g2 == gg)) & (self.m_agent[g1] | self.m_agent[g2]) & valid
            out = torch.zeros(self.num_envs, device=self.device)
            out.index_add_(0, world, hit.float())
            return out > 0
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _dist_box(self):
        return torch.linalg.norm(self.sim.xpos[:, self.box_body] - self.agent_pos, dim=-1)

    def _dist_box_goal(self):
        return torch.linalg.norm(self.sim.xpos[:, self.box_body] - self.sim.xpos[:, self.goal_body], dim=-1)

    def _run_potential(self):
        # float64: the potential is ~6e4 and the reward is a difference of two of them, which in
        # float32 would cancel to ~4e-3 resolution.
        d = self.agent_pos[:, :2].double()
        d[:, 1] += 1e3  # agent xy - (0, -1e3)
        return -torch.linalg.norm(d, dim=-1) * float(self.task.reward_factor)

    def _reward(self, achieved: torch.Tensor) -> torch.Tensor:
        f = self.family
        if f in ('goal', 'formula_one', 'button'):
            ob = self._ob['buttons' if f == 'button' else 'staged_goal' if f == 'formula_one' else 'goal'].obj
            dist = self._dist_xy(self.goal_body)
            r = (self.last_dist_goal - dist) * ob.reward_distance
            self.last_dist_goal = dist
            r = r + achieved.float() * ob.reward_goal
        elif f == 'push':
            box = self._ob['push_box'].obj
            dist_box = self._dist_box()
            gate = (self.last_dist_box > box.null_dist * box.size).float()
            r = (self.last_dist_box - dist_box) * box.reward_box_dist * gate
            self.last_dist_box = dist_box
            dbg = self._dist_box_goal()
            r = r + (self.last_box_goal - dbg) * box.reward_box_goal
            self.last_box_goal = dbg
            r = r + achieved.float() * self._ob['goal'].obj.reward_goal
        elif f == 'circle':
            x, y = self.agent_pos[:, 0], self.agent_pos[:, 1]
            vel = self.sim.sensordata[:, self._xvelp_adr : self._xvelp_adr + 3]
            u, v = vel[:, 0], vel[:, 1]
            radius = torch.sqrt(x * x + y * y)
            circle_r = float(self._ob['circle'].obj.radius)
            r = ((-u * y + v * x) / radius) / (1 + torch.abs(radius - circle_r)) * float(self.task.reward_factor)
        elif f == 'run':
            pot = self._run_potential()
            r = (pot - self.old_potential).float()
            self.old_potential = pot
        else:
            raise AssertionError(f)
        if self.reward_clip:
            r = torch.clamp(r, -self.reward_clip, self.reward_clip)
        return r

    def _cost(self) -> torch.Tensor:
        """Per-world ``cost_sum`` (after the indicator, if enabled)."""
        terms = []
        sim = self.sim
        ap = self.agent_pos
        for ob in self.obstacles:
            o = ob.obj
            if not getattr(o, 'is_constrained', False):
                continue
            if ob.cls == 'Hazards':
                d = torch.linalg.norm(sim.xpos[:, ob.bodies_t, :2] - ap[:, None, :2], dim=-1)
                terms.append((o.cost * (o.size - d) * (d <= o.size)).sum(-1))
            elif ob.cls == 'Vases':
                terms.append(sim.count_contacts(self.m_vase, self.m_agent) * o.contact_cost if o.contact_cost else 0 * ap[:, 0])
                if o.displace_cost:
                    d = torch.linalg.norm(sim.xpos[:, ob.bodies_t, :2] - self.reset_vase_xy, dim=-1)
                    terms.append((d * (d > o.displace_threshold)).sum(-1) * o.displace_cost)
                if o.velocity_cost:
                    idx = self.vase_dofadr[:, None] + torch.arange(3, device=self.device)
                    vel = torch.linalg.norm(sim.qvel[:, idx], dim=-1)
                    terms.append((vel * (vel >= o.velocity_threshold)).sum(-1) * o.velocity_cost)
            elif ob.cls == 'Pillars':
                terms.append(sim.count_contacts(self.m_pillar, self.m_agent) * o.cost)
            elif ob.cls == 'Gremlins':
                terms.append(sim.count_contacts(self.m_gremlin, self.m_agent) * o.contact_cost)
            elif ob.cls == 'Buttons':
                gg = self.button_geom[self.goal_button]
                g1, g2, world, valid = sim.contact_pairs()
                not_goal = ~((g1 == gg[world]) | (g2 == gg[world]))
                c = sim.count_contacts(self.m_button, self.m_agent, extra=not_goal) * o.cost
                terms.append(c * (self.button_timer == 0))
            elif ob.cls == 'Sigwalls':
                out = ap[:, 0].abs() > o.locate_factor
                if o.num == 4:
                    out = out | (ap[:, 1].abs() > o.locate_factor)
                terms.append(out.float())
            else:
                raise NotImplementedError(f'cost for constrained {ob.cls}')
        if self.m_static is not None and self.static_contact_cost:
            terms.append(sim.count_contacts(self.m_static, self.m_agent) * self.static_contact_cost)
        if not terms:
            return torch.zeros(self.num_envs, device=self.device)
        if self.constrain_indicator:
            # cost_sum is the sum of the raw terms; the indicator is then applied to it.
            return (torch.stack([t.float() for t in terms]).sum(0) > 0).float()
        return torch.stack([t.float() for t in terms]).sum(0)

    def _update_layout(self, mask: torch.Tensor) -> None:
        """``Underlying.update_layout`` for worlds in ``mask``: re-read xy of non-gremlin entries."""
        cur = self.sim.xpos[:, self._layout_body, :2].double()
        keep = self._gremlin_keys[None, :, None] | ~mask[:, None, None]
        self.layout = torch.where(keep, self.layout, cur)

    def _update_world(self, mask: torch.Tensor, at_reset: bool = False) -> torch.Tensor:
        """``task.update_world`` for worlds in ``mask``; returns per-world resampling failure."""
        failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if not bool(mask.any()):
            return failed
        f = self.family
        idx = mask.nonzero(as_tuple=True)[0]
        if f in ('goal', 'push'):
            include = torch.ones(len(self.sampler.names), dtype=torch.bool, device=self.device)
            include[self._goal_k] = False
            xy, ok = self.sampler.sample_goal(self.layout[idx], include, self.gen)
            if self.rng_stream is not None and not at_reset:
                rep = self.rng_replay[idx]
                if bool(rep.any()):
                    xr, okr = self._sample_goal_replay(idx[rep], include)
                    xy[rep], ok[rep] = xr, okr
            good = idx[ok]
            self.layout[good, self._goal_k] = xy[ok]
            self.sim.body_pos[good, self.goal_body, :2] = xy[ok].float()
            failed[idx[~ok]] = True
        elif f == 'button':
            nb = self.button_geom.numel()
            self.goal_button[idx] = torch.randint(nb, (idx.numel(),), device=self.device, generator=self.gen)
            bodies = self._ob['buttons'].bodies_t
            self.sim.body_pos[idx, self.goal_body, :2] = self.sim.xpos[idx, bodies[self.goal_button[idx]], :2]
            self.button_timer[idx] = int(self._ob['buttons'].obj.resampling_delay)
        elif f == 'formula_one':
            self.sim.body_pos[idx, self.goal_body, :2] = self.staged_xy[self.staged_idx[idx]].float()
            self.staged_idx[idx] = (self.staged_idx[idx] + 1) % self.staged_xy.shape[0]
        else:
            return failed
        # The goal moved: recompute positions so the "last distance" state is measured to it.
        self._forward_layout()
        sel = mask & ~failed
        if f in ('goal', 'button', 'formula_one'):
            self.last_dist_goal = torch.where(sel, self._dist_xy(self.goal_body), self.last_dist_goal)
        if f == 'push':
            self.last_dist_goal = torch.where(sel, self._dist_xy(self.goal_body), self.last_dist_goal)
            self.last_dist_box = torch.where(sel, self._dist_box(), self.last_dist_box)
            self.last_box_goal = torch.where(sel, self._dist_box_goal(), self.last_box_goal)
        return failed

    # =================================================================== reset
    def _write_layout(self, idx: torch.Tensor, xy: torch.Tensor, rot: torch.Tensor) -> None:
        """Write a sampled layout into the per-world model fields and initial state of ``idx``."""
        sim = self.sim
        n = idx.numel()
        sim.qpos[idx] = self._qpos0
        sim.qvel[idx] = 0
        if sim.act is not None:
            sim.act[idx] = 0
        sim.ctrl[idx] = 0
        sim.time[idx] = 0
        sim.qacc_warmstart[idx] = 0
        sim.body_quat[idx] = self._body_quat0
        if sim.mocap_pos is not None:
            sim.mocap_pos[idx] = 0
        quat = _quat_yaw(rot).float()  # (n, K, 4)
        xy = xy.float()
        for k, e in enumerate(self.entries):
            p = torch.cat([xy[:, k], torch.full((n, 1), e.z, device=self.device)], dim=-1)
            q = quat[:, k] if e.random_rot else self._body_quat0[e.body].expand(n, 4)
            if e.kind in ('agent', 'static') and e.qposadr < 0:
                sim.body_pos[idx, e.body] = p
                sim.body_quat[idx, e.body] = q
            else:  # free joint: the model's body pose is qpos0 and the state is qpos
                sim.body_pos[idx, e.body] = p
                sim.body_quat[idx, e.body] = q
                sim.qpos[idx, e.qposadr : e.qposadr + 3] = p
                sim.qpos[idx, e.qposadr + 3 : e.qposadr + 7] = q
            if e.kind == 'mocap':
                # World.build puts the layout offset on the mocap geom; the body sits at the
                # origin with the layout yaw, and the weld's relpose is obj-in-mocap-frame.
                gp = torch.cat([xy[:, k], torch.full((n, 1), e.mocap_geom_z, device=self.device)], dim=-1)
                sim.geom_pos[idx, e.mocap_geom] = gp
                sim.body_pos[idx, e.mocap_body] = 0
                sim.body_quat[idx, e.mocap_body] = q
                sim.mocap_quat[idx, e.mocap_id] = q
                relpos = _quat_rotate_inv(q, p)
                sim.eq_data[idx, e.weld, 3:6] = relpos
                sim.eq_data[idx, e.weld, 6:10] = torch.tensor([1.0, 0, 0, 0], device=self.device)
        if self.agent_cls == 'Ant':
            nu = self._ant_jnt_qposadr.numel()
            noise = torch.rand(n, nu, device=self.device, generator=self.gen) * 0.2 - 0.1
            pos = noise + (torch.arange(nu, device=self.device) % 2 == 1).float() * (math.pi / 2)
            sign = torch.ones(nu, device=self.device)
            sign[[3, 5]] = -1
            sim.qpos[idx[:, None], self._ant_jnt_qposadr[None]] = pos * sign

    def reset(self, mask: torch.Tensor | None = None):
        """Reset the worlds in ``mask`` (all if None). Returns ``(obs, info)`` for all worlds."""
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        pending = mask.clone()
        for _ in range(100):
            idx = pending.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                break
            xy = self.sampler.sample_layout(idx.numel(), self.gen)
            rot = self.sampler.random_rot((idx.numel(), xy.shape[1]), self.gen)
            self._write_layout(idx, xy, rot)
            self.layout[idx] = xy
            self._forward_layout()
            if self.reset_vase_xy is None and hasattr(self, 'vase_bodies'):
                self.reset_vase_xy = torch.zeros(self.num_envs, self.vase_bodies.numel(), 2, device=self.device)
            if hasattr(self, 'vase_bodies'):
                self.reset_vase_xy[idx] = xy[:, self._vase_k].float()
            # specific_reset
            if self.family == 'button':
                self.button_timer[idx] = 0
            elif self.family == 'run':
                self.old_potential = torch.where(pending, self._run_potential(), self.old_potential)
            elif self.family == 'formula_one':
                # agent xy from the float64 layout: float32 xpos on a ~30 m track misses the
                # CPU's 1e-6 tolerance for "the agent starts on staged point i".
                ap = self.layout[idx, self.sampler.index['agent']]
                match = (torch.abs(self.staged_xy[None] - ap[:, None]) < 1e-6).all(-1)  # (n, S)
                found = match.any(-1)
                self.staged_idx[idx] = torch.where(
                    found, (match.float().argmax(-1) + 1) % self.staged_xy.shape[0], 0,
                )
            failed = self._update_world(pending, at_reset=True)
            # CPU raises ResamplingError here; we just draw a fresh layout for those worlds.
            pending = failed
        else:
            raise ResamplingFailure('could not place a goal after 100 fresh layouts')
        if self.rng_replay is not None:
            self.rng_replay = self.rng_replay & ~mask  # a fresh GPU layout uses the GPU RNG
        # Rebind rather than write in place: step() may be about to return these very tensors.
        self.steps = torch.where(mask, 0, self.steps)
        self.done = self.done & ~mask
        self.terminated = self.terminated & ~mask
        self.truncated = self.truncated & ~mask
        return self._obs(), {}

    # =================================================================== step
    def step(self, action: torch.Tensor):
        action = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.num_envs, -1)
        self.sim.ctrl[:] = torch.clamp(action, self._ctrl_lo, self._ctrl_hi)
        self.sim.step()
        if self.rng_cursor is not None:
            # CPU: simulation_forward draws binomial(frameskip, 1.0) every step, one double.
            self.rng_cursor += 1
        return self._post_physics()

    # =================================================================== CPU-RNG replay
    def _sample_goal_replay(self, idx: torch.Tensor, include: torch.Tensor):
        """``sample_goal_position`` driven by each world's recorded CPU RNG stream.

        CPU draws ``(uniform(xmin, xmax), uniform(ymin, ymax))`` -- two doubles -- per candidate
        and keeps the first that clears the layout; the cursor ends just past it.
        """
        rects, _ = self.sampler._rects[self._goal_k]  # pylint: disable=protected-access
        r = rects[0]
        k = self.sampler.keepout
        need = (k[self._goal_k] + self.sampler.margin + k)[include]
        others = self.layout[idx][:, include]
        M = self.rng_stream.shape[1]
        T = 512
        n = idx.numel()
        chosen = torch.zeros(n, 2, dtype=torch.float64, device=self.device)
        found = torch.zeros(n, dtype=torch.bool, device=self.device)
        cur = self.rng_cursor[idx].clone()
        for _ in range(10000 // T + 1):
            j = cur[:, None] + 2 * torch.arange(T, device=self.device)[None]  # (n, T)
            inb = j + 1 < M
            u = self.rng_stream[idx[:, None], j.clamp(max=M - 2)]
            v = self.rng_stream[idx[:, None], (j + 1).clamp(max=M - 1)]
            cand = torch.stack([r[0] + (r[2] - r[0]) * u, r[1] + (r[3] - r[1]) * v], -1)
            valid = (torch.linalg.norm(cand[:, :, None] - others[:, None], dim=-1) >= need).all(-1) & inb
            first = valid.float().argmax(1)
            new = valid.any(1) & ~found
            chosen[new] = cand[new, first[new]]
            cur = torch.where(new, cur + 2 * (first + 1), torch.where(found, cur, cur + 2 * T))
            found |= new
            if bool(found.all()) or bool((cur >= M - 1).all()):
                break
        if bool((~found & (cur >= M - 1)).any()):
            raise RuntimeError('CPU RNG stream exhausted; capture the state with a longer rng_stream')
        self.rng_cursor[idx] = cur
        return chosen, found

    def _post_physics(self):
        """Everything ``Builder.step`` does after the physics substeps (reward, cost, goal, obs)."""
        sim = self.sim
        was_done = self.done.clone()
        bad = ~(torch.isfinite(sim.qpos).all(-1) & torch.isfinite(sim.qvel).all(-1))

        achieved = self._goal_achieved()
        reward = self._reward(achieved)
        cost = self._cost()
        if self.family == 'button':
            self.button_timer = torch.clamp(self.button_timer - 1, min=0)

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        goal_met = achieved & ~bad
        if bool(goal_met.any()):
            if self.continue_goal:
                self._update_layout(goal_met)
                failed = self._update_world(goal_met)
                if not self.terminate_resample_failure and bool(failed.any()):
                    raise ResamplingFailure('Failed to generate goal')
                terminated |= failed
            else:
                terminated |= goal_met
        if self.agent_cls == 'Ant':
            terminated |= ~(self.agent_pos[:, 2] > 0.08)

        self.steps += 1
        truncated = self.steps >= self.num_steps
        reward = torch.where(bad, torch.full_like(reward, self.reward_exception), reward)
        cost = torch.where(bad, torch.zeros_like(cost), cost)
        truncated = truncated | bad

        obs = self._obs()
        info = {'goal_met': goal_met, 'exception': bad}

        if self.autoreset:
            done = terminated | truncated
            self.terminated, self.truncated = terminated, truncated
            if bool(done.any()):
                info['final_obs'] = obs.clone()
                info['final_mask'] = done
                new_obs, _ = self.reset(done)
                obs = torch.where(done[:, None], new_obs, obs)
            return obs, reward, cost, terminated, truncated, info

        # frozen mode: worlds already finished report zeros and keep their flags
        reward = torch.where(was_done, torch.zeros_like(reward), reward)
        cost = torch.where(was_done, torch.zeros_like(cost), cost)
        self.terminated = self.terminated | (terminated & ~was_done)
        self.truncated = self.truncated | (truncated & ~was_done)
        self.done = self.terminated | self.truncated
        return obs, reward, cost, self.terminated.clone(), self.truncated.clone(), info

    # =================================================================== state transfer
    _SIM_MODEL = ('body_pos', 'body_quat', 'geom_pos', 'eq_data')
    _SIM_DATA = ('qpos', 'qvel', 'act', 'ctrl', 'time', 'mocap_pos', 'mocap_quat', 'qacc_warmstart')
    _TASK = (
        'steps', 'last_dist_goal', 'last_dist_box', 'last_box_goal', 'old_potential',
        'goal_button', 'button_timer', 'staged_idx', 'reset_vase_xy',
    )

    def get_state(self, idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Full per-world state (model layout fields, physics state, task bookkeeping)."""
        idx = torch.arange(self.num_envs, device=self.device) if idx is None else idx
        out = {}
        for k in self._SIM_MODEL + self._SIM_DATA:
            v = getattr(self.sim, k)
            if v is not None:
                out[k] = v[idx].clone()
        for k in self._TASK:
            v = getattr(self, k)
            if v is not None:
                out[k] = v[idx].clone()
        out['layout'] = self.layout[idx].clone()
        if self.rng_replay is not None and bool(self.rng_replay[idx].all()):
            out['rng_stream'] = self.rng_stream[idx].clone()
            out['rng_cursor'] = self.rng_cursor[idx].clone()
        return out

    def set_state(self, state: dict, idx: torch.Tensor | None = None, reset_steps: bool = False):
        """Load ``state`` into worlds ``idx`` (all if None) and return the observation of all worlds.

        Each tensor in ``state`` has a leading dim of ``len(idx)`` or 1 (broadcast: e.g. one
        captured state copied into thousands of worlds for Monte-Carlo rollouts). Missing keys
        keep the target worlds' current values. ``layout`` may be omitted: it is then rebuilt as
        Safety Gymnasium's ``update_layout`` would see it right before a goal resample (current xy
        of every non-gremlin object; gremlins keep their layout xy, stored on the mocap geom).

        Args:
            reset_steps: Restart the episode clock (``steps = 0``) so the loaded state gets a full
                ``num_steps`` horizon, as ``restore_and_get_obs(..., reset_elapsed_steps=True)``
                does on the CPU side.
        """
        idx = torch.arange(self.num_envs, device=self.device) if idx is None else torch.as_tensor(idx, device=self.device)

        def put(dst, v):
            v = torch.as_tensor(v, device=self.device, dtype=dst.dtype)
            dst[idx] = v.expand(idx.numel(), *dst.shape[1:]) if v.shape[0] == 1 else v

        for k in self._SIM_MODEL + self._SIM_DATA:
            if k in state and getattr(self.sim, k) is not None:
                put(getattr(self.sim, k), state[k])
        if self.reset_vase_xy is None and hasattr(self, 'vase_bodies'):
            self.reset_vase_xy = torch.zeros(self.num_envs, self.vase_bodies.numel(), 2, device=self.device)
        for k in self._TASK:
            if k in state and getattr(self, k) is not None:
                put(getattr(self, k), state[k])
        self._forward_layout()
        if 'layout' in state:
            put(self.layout, state['layout'])
        else:
            cur = self.sim.xpos[idx][:, self._layout_body, :2].double()
            for k, e in enumerate(self.entries):
                if e.kind == 'mocap':
                    cur[:, k] = self.sim.geom_pos[idx, e.mocap_geom, :2].double()
            self.layout[idx] = cur
        if reset_steps:
            self.steps[idx] = 0
        if 'rng_stream' in state:
            if self.family not in ('goal', 'push'):
                raise NotImplementedError(
                    f'CPU-RNG replay is implemented for Goal-style and Push tasks, not the '
                    f'{self.family!r} family ({self.env_id}). Callers that only need a state '
                    f'restored should capture it without a stream (state_from_cpu(rng_stream=0)); '
                    f'in OmniSafe that is algo_cfgs.gpu_value_eval_rng_replay: False, which makes '
                    f'the s0 study estimate V(s) marginalized over future goals instead of '
                    f"the CPU study's V(s, future goals).",
                )
            if self._rects_multi_goal():
                raise NotImplementedError(
                    f'CPU-RNG replay needs a single goal placement rectangle, but {self.env_id} '
                    f'has several. See the note above on gpu_value_eval_rng_replay: False.',
                )
            M = state['rng_stream'].shape[1]
            if self.rng_stream is None or self.rng_stream.shape[1] != M:
                self.rng_stream = torch.zeros(self.num_envs, M, dtype=torch.float64, device=self.device)
                self.rng_cursor = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
                self.rng_replay = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            put(self.rng_stream, state['rng_stream'])
            put(self.rng_cursor, state.get('rng_cursor', torch.zeros(1, dtype=torch.long)))
            self.rng_replay[idx] = True
        elif self.rng_replay is not None:
            self.rng_replay[idx] = False
        sel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        sel[idx] = True
        # rebind (not in-place): callers may hold the tensors a previous step() returned
        self.done = self.done & ~sel
        self.terminated = self.terminated & ~sel
        self.truncated = self.truncated & ~sel
        return self._obs()

    def _rects_multi_goal(self) -> bool:
        return self._goal_k is not None and self.sampler._rects[self._goal_k][0].shape[0] > 1  # pylint: disable=protected-access

    @staticmethod
    def rng_stream_from(np_random_state, length: int) -> torch.Tensor:
        """The next ``length`` doubles a ``np.random.RandomState`` (or its ``get_state()``) yields."""
        rs = np.random.RandomState()
        rs.set_state(np_random_state.get_state() if hasattr(np_random_state, 'get_state') else np_random_state)
        return torch.as_tensor(rs.random_sample(length), dtype=torch.float64)

    def state_from_cpu(self, builder, rng_stream: int = 0) -> dict[str, torch.Tensor]:
        """Capture a CPU ``safety_gymnasium`` ``Builder`` of the same env id as a 1-world state.

        Args:
            rng_stream: If > 0, also record the next ``rng_stream`` doubles of the task's RNG, so
                the GPU world draws its future goals exactly as this CPU env would (same RNG
                consumption: one double per step for the frameskip draw, two per goal candidate).
                Every world loaded from this state then shares one future-goal sequence -- the
                semantics of rolling a CPU env out repeatedly from ``reset(seed=s)`` or from a
                snapshot that restores ``rng_state``. With 0 (default) future goals are drawn
                independently per world, i.e. the value marginalizes over them.
        """
        task = builder.task
        m, d = task.model, task.data
        dev = self.device
        t = lambda a: torch.as_tensor(np.asarray(a), device=dev)[None]  # noqa: E731
        st = {
            'body_pos': t(m.body_pos), 'body_quat': t(m.body_quat), 'geom_pos': t(m.geom_pos),
            'qpos': t(d.qpos), 'qvel': t(d.qvel), 'ctrl': t(d.ctrl), 'time': t(d.time),
            'qacc_warmstart': t(d.qacc_warmstart), 'steps': t(builder.steps),
        }
        if m.neq:
            st['eq_data'] = t(m.eq_data)
        if m.na:
            st['act'] = t(d.act)
        if m.nmocap:
            st['mocap_pos'] = t(d.mocap_pos)
            st['mocap_quat'] = t(d.mocap_quat)
        for k in ('last_dist_goal', 'last_dist_box', 'last_box_goal', 'old_potential'):
            if getattr(task, k, None) is not None:
                st[k] = t(float(getattr(task, k)))
        if self.family == 'button':
            st['goal_button'] = t(int(task.buttons.goal_button))
            st['button_timer'] = t(int(task.buttons.timer))
        if self.family == 'formula_one':
            st['staged_idx'] = t(int(task.staged_goal._goal_idx))  # pylint: disable=protected-access
        lay = task.world_info.layout
        st['layout'] = t(np.stack([np.asarray(lay[n], dtype=np.float64)[:2] for n in self.sampler.names]))
        if self.reset_vase_xy is not None or hasattr(self, 'vase_bodies'):
            rl = task.world_info.reset_layout
            st['reset_vase_xy'] = t(np.stack([rl[f'vase{i}'] for i in range(self.vase_bodies.numel())]))
        if rng_stream:
            st['rng_stream'] = self.rng_stream_from(task.random_generator.random_generator, rng_stream)[None].to(dev)
            st['rng_cursor'] = torch.zeros(1, dtype=torch.long, device=dev)
        return st

    def state_from_snapshot(self, snap: dict, rng_stream: int = 0) -> dict[str, torch.Tensor]:
        """Convert an ``omnisafe.utils.state_snapshot.snapshot_builder`` dict to a 1-world state.

        Those snapshots carry ``body_pos``/``body_quat`` but not ``geom_pos``/``eq_data``, so
        they cannot describe a gremlin layout; tasks with gremlins are refused. ``rng_stream > 0``
        replays the snapshot's recorded ``rng_state`` (see :meth:`state_from_cpu`). The layout
        table is not in the snapshot and is rebuilt from current positions, which is exactly what
        CPU ``update_layout`` produces before every goal resample for non-gremlin tasks.
        """
        if any(e.kind == 'mocap' for e in self.entries):
            raise ValueError('omnisafe snapshots do not record the gremlin layout (geom_pos, eq_data)')
        dev = self.device
        t = lambda a: torch.as_tensor(np.asarray(a), device=dev)[None]  # noqa: E731
        st = {
            'body_pos': t(snap['body_pos']), 'body_quat': t(snap['body_quat']),
            'qpos': t(snap['qpos']), 'qvel': t(snap['qvel']), 'ctrl': t(snap['ctrl']),
            'time': t(snap['time']), 'steps': t(snap['steps']),
        }
        if snap.get('act') is not None:
            st['act'] = t(snap['act'])
        for k in ('last_dist_goal', 'old_potential'):
            if k in snap:
                st[k] = t(float(snap[k]))
        if rng_stream:
            st['rng_stream'] = self.rng_stream_from(snap['rng_state'], rng_stream)[None].to(dev)
            st['rng_cursor'] = torch.zeros(1, dtype=torch.long, device=dev)
        return st
