"""Convert / check the velocity-task XMLs.

Gymnasium's v4 hopper.xml and walker2d.xml use ``<compiler coordinate="global">`` and swimmer.xml
uses ``<option collision="predefined">``; MuJoCo >= 2.3.4 rejects both. ``--convert`` re-saves
them with MuJoCo 2.3.3 (``mj_saveLastXML``), then

* rewrites every joint ``range`` at full precision (the saver prints 6 significant digits, an
  error of ~4e-6 rad on the degree->radian limits),
* for swimmer, drops ``collision="predefined"`` (that model has no ``<pair>``s, so 2.3.3 generates
  no contacts at all) and sets ``contype=conaffinity=0`` on all geoms instead.

Without ``--convert`` it checks that the files used under the current MuJoCo compile to the same
model as the originals under MuJoCo 2.3.3. Run as::

    python tests/compare_velocity_models.py [--convert]

It dumps the original models with the ``omnisafe`` env's python (mujoco 2.3.3, read-only use),
loads the files from ``safety_gymnasium_gpu.velocity.xml_path`` under the current mujoco, and
prints the max abs difference per field. Not a pytest test: it needs the second interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

OLD_PYTHON = os.environ.get('MUJOCO233_PYTHON', '/home/kaustubh/anaconda3/envs/omnisafe/bin/python')
NAMES = ['ant', 'half_cheetah', 'hopper', 'humanoid', 'swimmer', 'walker2d']
FIELDS = [
    'qpos0', 'qpos_spring', 'body_parentid', 'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'body_mass',
    'body_inertia', 'jnt_type', 'jnt_bodyid', 'jnt_pos', 'jnt_axis', 'jnt_range', 'jnt_limited', 'jnt_stiffness',
    'jnt_solref', 'jnt_solimp', 'dof_damping', 'dof_armature', 'dof_frictionloss', 'geom_type', 'geom_bodyid',
    'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap',
    'geom_condim', 'geom_contype', 'geom_conaffinity', 'actuator_trntype', 'actuator_trnid', 'actuator_gear',
    'actuator_ctrlrange', 'actuator_ctrllimited', 'actuator_gainprm', 'actuator_biasprm', 'actuator_dyntype',
    'actuator_gaintype', 'actuator_biastype',
]
OPT = ['timestep', 'gravity', 'density', 'viscosity', 'wind', 'integrator', 'solver', 'iterations', 'tolerance',
       'cone', 'impratio', 'disableflags', 'enableflags']

DUMP = r'''
import json, sys, mujoco, numpy as np
path, fields, opt, out = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4]
m = mujoco.MjModel.from_xml_path(path)
res = {f: np.asarray(getattr(m, f)).tolist() for f in fields}
res.update({'opt.' + o: np.asarray(getattr(m.opt, o)).tolist() for o in opt})
res['opt.collision'] = int(getattr(m.opt, 'collision', 0)); res['npair'] = int(m.npair)
json.dump(res, open(out, 'w'))
'''


def _dump_old(path: str) -> dict:
    with tempfile.NamedTemporaryFile(suffix='.json') as tmp:
        subprocess.run([OLD_PYTHON, '-c', DUMP, path, json.dumps(FIELDS), json.dumps(OPT), tmp.name], check=True)
        return json.load(open(tmp.name))


def convert() -> None:
    import xml.etree.ElementTree as ET  # noqa: PLC0415

    from safety_gymnasium_gpu.velocity import CONVERTED, gymnasium_asset, xml_path  # noqa: PLC0415

    for name in CONVERTED:
        orig, out = gymnasium_asset(name), xml_path(name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save = 'import mujoco, sys; mujoco.mj_saveLastXML(sys.argv[2], mujoco.MjModel.from_xml_path(sys.argv[1]))'
        subprocess.run([OLD_PYTHON, '-c', save, orig, out], check=True)
        old = _dump_old(orig)
        tree = ET.parse(out)
        root = tree.getroot()
        assert root.find('compiler').get('angle') == 'radian'
        joints = [j for j in root.iter('joint') if j.get('name') is not None]
        names = _old_joint_names(orig)
        for j in joints:
            k = names.index(j.get('name'))
            if j.get('range') is not None:
                j.set('range', ' '.join(repr(float(v)) for v in old['jnt_range'][k]))
        if name == 'swimmer':
            opt = root.find('option')
            assert opt.get('collision') == 'predefined' and old['npair'] == 0
            del opt.attrib['collision']
            for g in root.iter('geom'):
                g.attrib.pop('contype', None)
                g.attrib.pop('conaffinity', None)
            root.find('default').find('geom').set('contype', '0')
            root.find('default').find('geom').set('conaffinity', '0')
        tree.write(out)
        print('wrote', out)


def _old_joint_names(path: str) -> list[str]:
    code = ('import mujoco, sys, json; m = mujoco.MjModel.from_xml_path(sys.argv[1]); '
            'print(json.dumps([m.joint(i).name for i in range(m.njnt)]))')
    out = subprocess.run([OLD_PYTHON, '-c', code, path], check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _inertia_tensor(quat, diag) -> np.ndarray:
    """Body-frame inertia tensors; ``body_iquat`` alone is ambiguous for degenerate moments."""
    out = []
    for q, d in zip(np.asarray(quat, float), np.asarray(diag, float)):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, q)
        r = r.reshape(3, 3)
        out.append(r @ np.diag(d) @ r.T)
    return np.array(out)


def main() -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    if '--convert' in sys.argv:
        convert()
    from safety_gymnasium_gpu.velocity import gymnasium_asset, xml_path  # noqa: PLC0415

    ok = True
    for name in NAMES:
        orig = gymnasium_asset(name)
        old = _dump_old(orig)
        m = mujoco.MjModel.from_xml_path(xml_path(name))
        worst = 0.0
        bad = []
        for f in FIELDS + ['opt.' + o for o in OPT]:
            new = np.asarray(getattr(m.opt, f[4:]) if f.startswith('opt.') else getattr(m, f), dtype=float)
            ref = np.asarray(old[f], dtype=float)
            if ref.shape != new.shape:
                bad.append(f'{f}: shape {ref.shape} vs {new.shape}')
                continue
            err = float(np.max(np.abs(ref - new))) if ref.size else 0.0
            if f != 'body_iquat':
                worst = max(worst, err)
            if err > 1e-6:
                bad.append(f'{f}: max|diff|={err:.3g}')
        # compare the inertia tensor instead of its (non-unique) principal frame
        tens_err = float(np.abs(_inertia_tensor(old['body_iquat'], old['body_inertia'])
                                - _inertia_tensor(m.body_iquat, m.body_inertia)).max())
        bad = [b for b in bad if not b.startswith('body_iquat')]
        if tens_err > 1e-9:
            bad.append(f'inertia tensor: max|diff|={tens_err:.3g}')
        same_file = os.path.realpath(xml_path(name)) == os.path.realpath(orig)
        print(f'{name:13s} file={"original" if same_file else "converted"} collision(2.3.3)={old["opt.collision"]} '
              f'npair={old["npair"]} max|diff| (excl. body_iquat)={worst:.3g} inertia-tensor max|diff|={tens_err:.3g}')
        for b in bad:
            print('    DIFF', b)
        expected = name == 'swimmer' and all(b.startswith(('geom_contype', 'geom_conaffinity')) for b in bad)
        ok &= (not bad) or expected
    print('OK' if ok else 'MISMATCH')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
