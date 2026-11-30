"""Opt-in corrections where mujoco_warp 3.6.0 deviates from C MuJoCo 3.6.0.

Plane-capsule contact frame
---------------------------
Both C MuJoCo (``mjc_PlaneCapsule``) and mujoco_warp (``plane_capsule``) align the contact's first
tangent with the capsule axis projected onto the plane, ``b = normalize(axis - n (n . axis))``.
mujoco_warp however falls back to a fixed tangent ((0,1,0) for a horizontal plane) whenever
``|axis - n (n . axis)| < 0.5`` -- i.e. for any capsule steeper than 60 degrees -- while C MuJoCo
keeps the projected axis down to a zero projection (then (1,0,0)). With pyramidal friction cones the
tangent frame orients the friction pyramid, so the two disagree on the contact forces of steep
capsules (Ant's ankles: one-step qacc errors of ~50% on contact steps).

:func:`enable_capsule_plane_frame_fix` marks a ``mujoco_warp.Model``; for marked models the
collision pipeline is followed by a kernel that rewrites those frames the C way. The hook is
installed once (it wraps ``collision_driver.collision``, which ``fwd_position`` looks up at call
time) and is a no-op for unmarked models, so other users of mujoco_warp in the process are
unaffected.
"""

from __future__ import annotations

import warp as wp

from mujoco_warp._src import collision_driver
from mujoco_warp._src.types import GeomType

_FLAG = '_sgg_capsule_plane_frame_fix'
_installed = False


@wp.kernel
def _capsule_plane_frame_kernel(
    geom_type: wp.array(dtype=int),
    geom_xmat: wp.array2d(dtype=wp.mat33),
    nacon: wp.array(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_worldid: wp.array(dtype=int),
    contact_frame: wp.array(dtype=wp.mat33),
):
    j = wp.tid()
    if j >= nacon[0]:
        return
    g = contact_geom[j]
    t0 = geom_type[g[0]]
    t1 = geom_type[g[1]]
    cap = int(-1)
    if t0 == int(GeomType.PLANE.value) and t1 == int(GeomType.CAPSULE.value):
        cap = g[1]
    elif t1 == int(GeomType.PLANE.value) and t0 == int(GeomType.CAPSULE.value):
        cap = g[0]
    if cap < 0:
        return
    r = geom_xmat[contact_worldid[j], cap]
    axis = wp.vec3(r[0, 2], r[1, 2], r[2, 2])
    f = contact_frame[j]
    n = wp.vec3(f[0, 0], f[0, 1], f[0, 2])
    b = axis - n * wp.dot(n, axis)
    bn = wp.length(b)
    if bn >= 0.5:
        return  # mujoco_warp already used the projected axis
    if bn > 1.0e-15:
        b = b / bn
    else:
        b = wp.vec3(1.0, 0.0, 0.0)
    c = wp.cross(n, b)
    contact_frame[j] = wp.mat33(n[0], n[1], n[2], b[0], b[1], b[2], c[0], c[1], c[2])


def _install() -> None:
    global _installed
    if _installed:
        return
    original = collision_driver.collision

    def collision(m, d):
        original(m, d)
        if getattr(m, _FLAG, False) and d.naconmax > 0:
            wp.launch(
                _capsule_plane_frame_kernel,
                dim=d.naconmax,
                inputs=[m.geom_type, d.geom_xmat, d.nacon, d.contact.geom, d.contact.worldid],
                outputs=[d.contact.frame],
            )

    collision.__wrapped__ = original
    collision_driver.collision = collision
    _installed = True


_margin_fix_installed = False


def install_contact_margin_fix() -> None:
    """Keep contacts at exactly ``dist == margin``, as C MuJoCo does.

    C MuJoCo has two separate tests. Its narrow-phase functions record a contact whenever
    ``dist <= margin`` (``mjc_PlaneSphere`` drops one only if ``dist > margin``), so geoms touching
    at exactly zero distance appear in ``d.contact``; a recorded contact becomes a *constraint* only
    if ``dist < margin - gap`` (strict; otherwise it is marked excluded). mujoco_warp's constraint
    kernels already match the second test, but its ``write_contact`` applies a strict
    ``dist < margin`` to the contact list itself, so touching contacts vanish from it. Safety
    Gymnasium reads costs (vase/pillar/button/gremlin contact) and button presses off that list,
    and spawns every agent exactly touching the floor -- so the list must follow C's ``<=``.

    ``write_contact`` is a ``wp.func`` imported by name into the collision modules; it is rebuilt
    from its own source with ``<`` -> ``<=`` and rebound everywhere it is referenced. Warp hashes
    function source, so dependent kernels recompile with the fix. Must run before the first
    collision kernel is compiled; idempotent; applies to the whole process.

    Not fixable in float32: whether a geom resting at a geometric distance of exactly 0 gets a
    *constraint* depends on float64 rounding (CPU Car spawns with wheel distances of -7e-18, so
    they are constrained; float32 computes 0.0, so they are not until the car settles a step later).
    """
    global _margin_fix_installed
    if _margin_fix_installed:
        return
    from mujoco_warp._src import (  # noqa: PLC0415
        collision_convex,
        collision_core,
        collision_primitive,
        collision_sdf,
        constraint,
    )

    del constraint  # see the docstring: the constraint test already matches C and is left alone
    fixed = _rebuild(collision_core, collision_core.write_contact, [('active = dist_in < margin_in', 'active = dist_in <= margin_in')])
    for mod in (collision_core, collision_primitive, collision_convex, collision_sdf):
        mod.write_contact = fixed
    _margin_fix_installed = True


def _rebuild(module, obj, replacements):
    """Re-create a ``wp.func``/``wp.kernel`` from its source with text replacements.

    Warp re-reads a function's source through inspect/linecache when it generates code, so the
    patched source is written to a real file and executed in ``module``'s namespace.
    """
    import hashlib  # noqa: PLC0415
    import inspect  # noqa: PLC0415
    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    src = inspect.getsource(obj.func)
    for old, new in replacements:
        if src.count(old) != 1:
            raise RuntimeError(f'mujoco_warp {obj.func.__name__} changed; re-check mjw_fixes ({old!r})')
        src = src.replace(old, new)
    cache = os.path.join(tempfile.gettempdir(), f'sgg_mjw_fix_{os.getuid()}')
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f'{obj.func.__name__}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.py')
    if not os.path.exists(path):
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(src)
    ns = dict(vars(module))
    exec(compile(src, path, 'exec'), ns)  # noqa: S102
    return ns[obj.func.__name__]


def enable_capsule_plane_frame_fix(m) -> None:
    """Use C MuJoCo's plane-capsule contact frames for ``m`` (a ``mujoco_warp.Model``).

    Must be called before the model's step/forward graphs are captured.
    """
    _install()
    setattr(m, _FLAG, True)
