"""Batched MuJoCo simulation on the GPU via mujoco_warp, exposed as zero-copy torch tensors.

Every Safety Gymnasium world is one compiled MuJoCo model whose *structure* is fixed per task
(same bodies, geoms, joints, sensors) and whose *layout* -- where the hazards, vases, goal and
agent sit -- is baked into model fields at compile time (``World.build`` regenerates the XML on
every reset). Here the structure is compiled once and the layout-dependent model fields are
batched per world, so a reset is a tensor write rather than an XML recompile:

* ``body_pos`` / ``body_quat`` -- static objects (hazards, pillars, buttons, goal, sigwalls) and
  the agent root of agents without a free joint (Point).
* ``geom_pos`` -- the mocap gremlins keep their layout offset on the geom, not the body.
* ``eq_data`` -- the gremlin welds' relative pose, which the compiler derives from that offset.

Comparing models compiled from two different layouts (every float array of ``MjModel``) shows
the only other layout-dependent fields are inertial frames and ``body_invweight0`` of massless
or jointless bodies, which no dynamics computation reads; see ``tests/test_model_fields.py``.
"""

from __future__ import annotations

import contextlib

import mujoco
import numpy as np
import torch
import warp as wp

import mujoco_warp as mjw
from safety_gymnasium_gpu.mjw_fixes import enable_capsule_plane_frame_fix, install_contact_margin_fix


install_contact_margin_fix()  # before any collision kernel compiles; see mjw_fixes


BATCHED_MODEL_FIELDS = ('body_pos', 'body_quat', 'geom_pos', 'eq_data')


def _tile_model_field(m, name: str, nworld: int) -> None:
    arr = getattr(m, name)
    host = arr.numpy()
    if host.shape[0] == nworld:
        return
    tiled = np.ascontiguousarray(np.repeat(host[:1], nworld, axis=0))
    setattr(m, name, wp.array(tiled, dtype=arr.dtype, device=arr.device))


class BatchedSim:
    """``nworld`` copies of one MuJoCo model stepped in lockstep on one GPU.

    All state lives in mujoco_warp arrays; the attributes below are torch *views* of them, so an
    in-place torch write (``sim.qpos[idx] = ...``) is seen by the next physics call and vice versa.
    Never rebind them (``sim.qpos = ...``) -- that would detach the view.

    Args:
        mjm: Compiled host model (defines structure and the default layout).
        nworld: Number of parallel worlds.
        device: Device string, e.g. ``'cuda:0'``. ``'cpu'`` also works (mujoco_warp
            compiles the same kernels for the CPU), without streams or graph capture.
        substeps: Physics steps per environment step (Safety Gymnasium's ``frameskip``).
        nconmax: Contacts budgeted per world (total pool is ``nconmax * nworld``).
        njmax: Constraint rows budgeted per world.
        mocap_circle: Optional ``(mocap_ids, travel, z)`` -- before every physics step, move the
            listed mocap bodies to ``travel * (sin t, cos t, 0) + (0, 0, z)`` where ``t`` is each
            world's simulation time. This is Safety Gymnasium's gremlin motion
            (``Gremlins.move``), which must run between substeps and therefore lives inside the
            captured graph.
        final_forward: If True (default, Safety Gymnasium navigation), ``step`` ends with an
            ``mj_forward`` so derived quantities describe the post-integration state. If False,
            ``step`` matches Gymnasium's ``MujocoEnv.do_simulation`` (plain ``mj_step``): derived
            quantities (``xpos``, ``xipos``, ``cinert``, ``cvel``, ``qfrc_actuator``, ...) are left
            as the last substep's integrator evaluated them.
        rne_postconstraint: If True, ``step`` ends with ``mj_rnePostConstraint`` (fills
            ``cfrc_ext`` / ``cacc`` / ``cfrc_int``), as Gymnasium's ``do_simulation`` does.
    """

    def __init__(
        self,
        mjm: mujoco.MjModel,
        nworld: int,
        device: str = 'cuda:0',
        substeps: int = 1,
        nconmax: int | None = None,
        njmax: int | None = None,
        mocap_circle: tuple[list[int], float, float] | None = None,
        final_forward: bool = True,
        rne_postconstraint: bool = False,
    ) -> None:
        self.mjm = mjm
        self.nworld = int(nworld)
        self.device = torch.device(device)
        self.substeps = int(substeps)
        self.final_forward = bool(final_forward)
        self.rne_postconstraint = bool(rne_postconstraint)
        wp.config.quiet = True
        wp.init()
        self.wp_device = wp.get_device(str(self.device))
        self._is_cuda = self.wp_device.is_cuda
        # Warp runs on its own (capturable) stream; torch's legacy default stream cannot be graph
        # captured. Every launch waits on the caller's torch stream and the torch stream then
        # waits on warp, so torch writes before a launch and reads after it are ordered.
        # Streams and graph capture are CUDA-only concepts: on the CPU device warp launches
        # synchronously on the calling thread, so there is nothing to order and _capture/_launch
        # degrade to calling the body directly.
        if self._is_cuda:
            torch.cuda.set_device(self.device)
            self._stream = wp.Stream(self.wp_device)
        else:
            self._stream = None

        with wp.ScopedDevice(self.wp_device), self._scoped_stream():
            mjd = mujoco.MjData(mjm)
            mujoco.mj_forward(mjm, mjd)
            self.m = mjw.put_model(mjm)
            # Always on: makes steep capsule-plane contact frames match C MuJoCo (see mjw_fixes).
            enable_capsule_plane_frame_fix(self.m)
            for name in BATCHED_MODEL_FIELDS:
                if getattr(mjm, name).size:
                    _tile_model_field(self.m, name, self.nworld)
            kwargs = {}
            if nconmax is not None:
                kwargs['nconmax'] = int(nconmax)
            if njmax is not None:
                kwargs['njmax'] = int(njmax)
            self.d = mjw.put_data(mjm, mjd, nworld=self.nworld, **kwargs)

        t = wp.to_torch
        m, d = self.m, self.d
        # model (per-world)
        self.body_pos = t(m.body_pos)
        self.body_quat = t(m.body_quat)
        self.geom_pos = t(m.geom_pos) if mjm.ngeom else None
        self.eq_data = t(m.eq_data) if mjm.neq else None
        # data
        self.qpos = t(d.qpos)
        self.qvel = t(d.qvel)
        self.act = t(d.act) if mjm.na else None
        self.ctrl = t(d.ctrl)
        self.time = t(d.time)
        self.qacc_warmstart = t(d.qacc_warmstart)
        self.mocap_pos = t(d.mocap_pos) if mjm.nmocap else None
        self.mocap_quat = t(d.mocap_quat) if mjm.nmocap else None
        self.xpos = t(d.xpos)
        self.xquat = t(d.xquat)
        self.xmat = t(d.xmat)  # (nworld, nbody, 3, 3)
        self.xipos = t(d.xipos)
        self.cinert = t(d.cinert)  # (nworld, nbody, 10)
        self.cvel = t(d.cvel)  # (nworld, nbody, 6)
        self.qfrc_actuator = t(d.qfrc_actuator)
        self.cfrc_ext = t(d.cfrc_ext)  # (nworld, nbody, 6)
        self.sensordata = t(d.sensordata)
        self.contact_geom = t(d.contact.geom)  # (naconmax, 2)
        self.contact_worldid = t(d.contact.worldid)  # (naconmax,)
        self.nacon = t(d.nacon)  # (1,)
        self.naconmax = int(d.naconmax)
        self._contact_slot = torch.arange(self.naconmax, device=self.device)

        self._mocap = None
        if mocap_circle is not None and len(mocap_circle[0]):
            ids, travel, z = mocap_circle
            self._mocap = (
                wp.array(np.asarray(ids, dtype=np.int32), dtype=wp.int32, device=self.wp_device),
                float(travel),
                float(z),
            )

        self._graph_step = None
        self._graph_forward = None

        # mujoco_warp computes the world pose of *static* geoms (attached to the world, not under
        # a mocap body) once, in put_data, and its kinematics skips them afterwards. Moving a
        # static body through the batched body_pos/body_quat therefore leaves its collision
        # geometry behind; refresh_static_geoms() redoes that one-time computation.
        bodyid = mjm.geom_bodyid
        static = (mjm.body_weldid[bodyid] == 0) & (mjm.body_mocapid[mjm.body_rootid[bodyid]] == -1)
        self._static_geom = torch.as_tensor(np.nonzero(static)[0], dtype=torch.long, device=self.device)
        self._static_body = torch.as_tensor(bodyid[static], dtype=torch.long, device=self.device)
        self._geom_quat = t(m.geom_quat)  # (1 or nworld, ngeom, 4)
        self.geom_xpos = t(d.geom_xpos)
        self.geom_xmat = t(d.geom_xmat)  # (nworld, ngeom, 3, 3)

    def refresh_static_geoms(self) -> None:
        """Recompute world poses of static geoms from the current (per-world) body poses.

        Call after a forward() that followed a write to body_pos / body_quat / geom_pos, then
        forward() again so collisions see the moved geoms.
        """
        if self._static_geom.numel() == 0:
            return
        g, b = self._static_geom, self._static_body
        xq = self.xquat[:, b]  # (n, G, 4)
        gp = self.geom_pos[:, g] if self.geom_pos.shape[0] > 1 else self.geom_pos[0, g][None]
        gq = self._geom_quat[:, g] if self._geom_quat.shape[0] > 1 else self._geom_quat[0, g][None]
        self.geom_xpos[:, g] = self.xpos[:, b] + _rot_vec_quat(gp, xq)
        self.geom_xmat[:, g] = _quat_to_mat(_mul_quat(xq, gq.expand_as(xq)))

    # ------------------------------------------------------------------ physics
    def _launch_mocap(self) -> None:
        ids, travel, z = self._mocap
        wp.launch(
            _mocap_circle_kernel,
            dim=(self.nworld, ids.shape[0]),
            inputs=[self.d.time, ids, travel, z],
            outputs=[self.d.mocap_pos],
            device=self.wp_device,
        )

    def _step_body(self) -> None:
        for _ in range(self.substeps):
            if self._mocap is not None:
                self._launch_mocap()
            mjw.step(self.m, self.d)
        # Safety Gymnasium calls mj_forward after the substeps so that positions, contacts and
        # sensors describe the post-integration state (mj_step leaves them one step stale).
        # Gymnasium's MujocoEnv.do_simulation does not (final_forward=False) but does call
        # mj_rnePostConstraint.
        if self.final_forward:
            mjw.forward(self.m, self.d)
        if self.rne_postconstraint:
            mjw.rne_postconstraint(self.m, self.d)

    def _scoped_stream(self):
        """wp.ScopedStream on CUDA; a no-op on CPU, which has no streams."""
        return wp.ScopedStream(self._stream) if self._is_cuda else contextlib.nullcontext()

    def _capture(self, fn):
        if not self._is_cuda:
            # No CUDA graphs on CPU. Run the body once to trigger JIT compilation (so the first
            # real step is not also a compile) and hand back the callable itself as the "graph";
            # _launch then just calls it. Like the capture path, this advances the state, which is
            # why warmup() runs before any state is set.
            with wp.ScopedDevice(self.wp_device):
                fn()
            return fn
        torch_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        self._stream.wait_stream(torch_stream)
        with wp.ScopedDevice(self.wp_device), wp.ScopedStream(self._stream):
            fn()  # compile kernels / warm up outside the capture
            with wp.ScopedCapture(device=self.wp_device, stream=self._stream) as cap:
                fn()
        torch_stream.wait_stream(self._stream)
        return cap.graph

    def _launch(self, graph) -> None:
        if not self._is_cuda:
            with wp.ScopedDevice(self.wp_device):
                graph()
            return
        torch_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        self._stream.wait_stream(torch_stream)
        wp.capture_launch(graph, stream=self._stream)
        torch_stream.wait_stream(self._stream)

    def step(self) -> None:
        """Advance every world by ``substeps`` physics steps, then recompute derived quantities."""
        if self._graph_step is None:
            # Capturing runs the body once eagerly (to compile kernels), which advances the state;
            # warmup() is therefore called by the env before any state is set.
            self._graph_step = self._capture(self._step_body)
        self._launch(self._graph_step)

    def forward(self) -> None:
        """Recompute positions, contacts and sensors from (qpos, qvel, act, ctrl, mocap)."""
        if self._graph_forward is None:
            self._graph_forward = self._capture(lambda: mjw.forward(self.m, self.d))
        self._launch(self._graph_forward)

    def warmup(self) -> None:
        """Compile and capture both graphs. Mutates the state; call before setting any state."""
        self.step()
        self.forward()

    # ------------------------------------------------------------------ contacts
    def contact_pairs(self):
        """Return ``(geom1, geom2, worldid, valid)`` over the whole contact pool (no host sync)."""
        valid = self._contact_slot < self.nacon[0]
        world = self.contact_worldid.long().clamp_(0, self.nworld - 1)
        g = self.contact_geom.long().clamp(min=0)
        return g[:, 0], g[:, 1], world, valid

    def count_contacts(self, any_a: torch.Tensor, any_b: torch.Tensor, extra: torch.Tensor | None = None):
        """Per-world count of contacts where one geom is in set A and one geom is in set B.

        Mirrors Safety Gymnasium's test ``any(n in A for n in names) and any(n in B for n in names)``
        over the two geom names of a contact (so a single geom in both sets suffices).

        Args:
            any_a, any_b: ``(ngeom,)`` bool masks.
            extra: Optional ``(naconmax,)`` bool, AND-ed into the per-contact condition.
        """
        g1, g2, world, valid = self.contact_pairs()
        hit = (any_a[g1] | any_a[g2]) & (any_b[g1] | any_b[g2]) & valid
        if extra is not None:
            hit = hit & extra
        out = torch.zeros(self.nworld, device=self.device)
        out.index_add_(0, world, hit.float())
        return out

    def contact_overflow(self) -> bool:
        """Whether the contact pool filled up (host sync; call sparingly)."""
        return int(self.nacon[0].item()) >= self.naconmax


def _mul_quat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (w, x, y, z) quaternions (mju_mulQuat)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of a unit (w, x, y, z) quaternion, shape (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def _rot_vec_quat(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``v`` by unit quaternions ``q`` (broadcasting)."""
    return torch.einsum('...ij,...j->...i', _quat_to_mat(q), v.expand(*q.shape[:-1], 3))


@wp.kernel
def _mocap_circle_kernel(
    time: wp.array(dtype=float),
    ids: wp.array(dtype=wp.int32),
    travel: float,
    z: float,
    mocap_pos: wp.array2d(dtype=wp.vec3),
):
    w, k = wp.tid()
    phase = time[w]
    mocap_pos[w, ids[k]] = wp.vec3(wp.sin(phase) * travel, wp.cos(phase) * travel, z)
