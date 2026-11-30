"""Render a GIF of several GPU worlds side by side.

The GPU env has no renderer yet, so each frame copies every world's state -- including its
per-world layout (body_pos/body_quat/geom_pos/eq_data) -- into a CPU MjModel/MjData of the very
same compiled model and renders that offscreen. What you see is exactly what the GPU simulated.

    MUJOCO_GL=egl python render_gif.py --env-id SafetyPointGoal1-v0 --num-envs 5 \
        --ckpt CKPT --out worlds.gif
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import safety_gymnasium_gpu as sgg  # noqa: E402
from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy  # noqa: E402


def load_world(env, w, model, data):
    sim = env.sim
    model.body_pos[:] = sim.body_pos[w].double().cpu().numpy()
    model.body_quat[:] = sim.body_quat[w].double().cpu().numpy()
    model.geom_pos[:] = sim.geom_pos[w].double().cpu().numpy()
    if model.neq:
        model.eq_data[:] = sim.eq_data[w].double().cpu().numpy()
    data.qpos[:] = sim.qpos[w].double().cpu().numpy()
    data.qvel[:] = sim.qvel[w].double().cpu().numpy()
    if model.nmocap:
        data.mocap_pos[:] = sim.mocap_pos[w].double().cpu().numpy()
        data.mocap_quat[:] = sim.mocap_quat[w].double().cpu().numpy()
    mujoco.mj_forward(model, data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-id', default='SafetyPointGoal1-v0')
    p.add_argument('--num-envs', type=int, default=5)
    p.add_argument('--ckpt', default=None, help='omnisafe checkpoint; random actions if omitted')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--every', type=int, default=2, help='render every k-th step')
    p.add_argument('--size', type=int, default=320)
    p.add_argument('--camera', default='fixedfar')
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    n = a.num_envs
    env = sgg.make(a.env_id, num_envs=n, device=a.device, seed=a.seed, autoreset=True)
    obs, _ = env.reset()
    if a.ckpt:
        pol = OmnisafeGaussianPolicy(a.ckpt, env.action_space.low, env.action_space.high, device=a.device)
        gen = torch.Generator(device=a.device).manual_seed(a.seed)
        act = lambda o: pol(o, gen)  # noqa: E731
    else:
        act = lambda o: torch.rand(n, env.act_dim, device=a.device) * 2 - 1  # noqa: E731

    model = copy.deepcopy(env.mjm)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.size)
    model.vis.global_.offheight = max(model.vis.global_.offheight, a.size)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, a.size, a.size)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1  # Safety Gymnasium renders every geom group

    ret = np.zeros(n)
    cost = np.zeros(n)
    frames = []
    for t in range(a.steps):
        obs, r, c, te, tr, info = env.step(act(obs))
        r, c = r.cpu().numpy(), c.cpu().numpy()
        ret += r
        cost += c
        if t % a.every == 0:
            tiles = []
            for w in range(n):
                load_world(env, w, model, data)
                renderer.update_scene(data, camera=a.camera, scene_option=opt)
                img = Image.fromarray(renderer.render())
                d = ImageDraw.Draw(img)
                if c[w] > 0:  # red border while the step incurs cost
                    d.rectangle([0, 0, a.size - 1, a.size - 1], outline=(220, 30, 30), width=6)
                d.rectangle([0, 0, a.size, 20], fill=(0, 0, 0))
                d.text((6, 4), f'world {w}  return {ret[w]:6.2f}  cost {cost[w]:4.0f}', fill=(255, 255, 255))
                tiles.append(np.asarray(img))
            frame = np.concatenate(tiles, axis=1)
            head = Image.new('RGB', (frame.shape[1], 22), (20, 20, 20))
            ImageDraw.Draw(head).text(
                (8, 5), f'{a.env_id} - {n} worlds stepped in parallel on {a.device} - step {t + 1}', fill=(255, 255, 255),
            )
            frames.append(np.concatenate([np.asarray(head), frame], axis=0))
        done = (te | tr).cpu().numpy()
        ret[done] = 0
        cost[done] = 0
    imageio.mimsave(a.out, frames, duration=1000 / a.fps, loop=0)
    print(f'wrote {a.out}: {len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]}')


if __name__ == '__main__':
    main()
