# safety_gymnasium_gpu

GPU-parallel Safety Gymnasium: thousands of copies of a Safety Gymnasium env stepped in lockstep
on one GPU, for fast Monte-Carlo value evaluation. Physics is [mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
(MuJoCo on the GPU); task logic (layouts, lidar, reward, cost, goal resampling) is batched torch.

## Install

Needs its own env: mujoco_warp requires MuJoCo 3.x, while the training env pins `mujoco==2.3.3`.

```bash
conda create -n safety_gpu python=3.10      # safety-gymnasium's dataclasses reject python>=3.11
conda activate safety_gpu
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install mujoco==3.6.0 mujoco-warp==3.6.0 warp-lang==1.14.0 gymnasium==0.28.1 \
    xmltodict pyyaml imageio pettingzoo==1.23.1 pygame
pip install --no-deps gymnasium-robotics==1.2.2
git clone -b hazard-count-task git@github.com:montrealrobotics/safety-gymnasium.git
pip install --no-deps -e safety-gymnasium
pip install --no-deps -e envs/safety_gymnasium_gpu
```

`warp-lang` must stay at 1.14.0: mujoco_warp 3.6.0's kernels fail to compile under 1.19.

Not upstream Farama safety-gymnasium: the branch above (`hazard-count-task`, 9a2a1e7) adds
`GoalHazards1`, which `env_cfgs.hazards_num` needs and which upstream does not have. Note there is
a second checkout of the same fork at `envs/safety-gymnasium` in this repo, on `main` -- that one
is NOT what the parity tests run against.

Verified working set, if a looser pin ever drifts: torch 2.11.0+cu128, numpy 2.2.6, mujoco 3.6.0,
mujoco-warp 3.6.0, warp-lang 1.14.0, gymnasium 0.28.1, gymnasium-robotics 1.2.2, pettingzoo
1.23.1, safety-gymnasium 1.0.1.dev13+g9a2a1e7, python 3.10.

## Use

```python
import torch, safety_gymnasium_gpu as sgg

env = sgg.make('SafetyPointGoal1-v0', num_envs=16384, device='cuda:0', seed=0)
obs, info = env.reset()                                    # (16384, 60), CPU obs key order
obs, reward, cost, terminated, truncated, info = env.step(action)   # all torch, (16384, ...)
```

- `autoreset=True` (default): finished worlds reset inside `step`; `info['final_obs']` /
  `info['final_mask']` hold the observation that ended them.
- `autoreset=False`: a finished world freezes (reward/cost 0, flags stay set) until
  `env.reset(mask)` -- the mode for Monte-Carlo returns.
- Any `safety_gymnasium.make` kwarg passes through, e.g.
  `sgg.make('SafetyPointGoalHazards1-v0', ..., config={'hazards_num': 4})`.

### Monte-Carlo values from CPU states

```python
from safety_gymnasium_gpu.mc import OmnisafeGaussianPolicy, mc_returns, stack_states

env = sgg.make('SafetyPointGoal1-v0', num_envs=24 * 512, autoreset=False)
cpu = env.cpu_env                      # a CPU env of the same id, built by the GPU env
states = []
for s in probe_seeds:                  # the same layouts the CPU pipeline probes
    cpu.reset(seed=s)
    states.append(env.state_from_cpu(cpu.unwrapped))          # or env.state_from_snapshot(snap)
pol = OmnisafeGaussianPolicy(ckpt_path, env.action_space.low, env.action_space.high)
res = mc_returns(env, pol, stack_states(states), repeats=512, gamma_r=0.99, gamma_c=0.99)
res.mean_r, res.mean_c, res.var_r, res.var_c                   # (P,) per probe state
```

`state_from_snapshot` accepts the dicts of `omnisafe.utils.state_snapshot.snapshot_builder`, so
intermediate on-policy states captured during training can be evaluated the same way.

**Which value is estimated -- read this.** After `reset(seed=s)` the CPU task RNG is seeded too,
so every CPU repeat from that layout sees the *same sequence of future goal positions* (the
snapshot restore also restores `rng_state` for this reason). A CPU same-seed MC estimate is
therefore `V(s, future goals)`, conditioned on information the agent cannot observe. By default
the GPU env draws future goals independently per rollout, i.e. it estimates `V(s)` marginalized
over them -- the quantity an observation-based critic can actually represent. To reproduce the
CPU pipeline's estimand exactly, record the CPU RNG stream with the state:

```python
env.state_from_cpu(cpu.unwrapped, rng_stream=8192)    # Goal-style and Push tasks
env.state_from_snapshot(snap, rng_stream=8192)
```

and each world replays that stream exactly as the CPU env would (one double per step for the
frameskip draw, two per goal candidate). On PointGoal1 with a trained CPO policy (24 probe
layouts), CPU same-seed values and GPU marginal values differ significantly on 15/24 layouts
(max |z| 10); with replay, 2/24 at |z|>2 (max 3.9), i.e. consistent.

## Coverage

| family | ids | status |
|---|---|---|
| navigation | Goal, Button, Push, Circle, Run, Race, FadingEasy/Hard, FormulaOne, BuildingGoal/Button/Push, GoalHazards x levels x {Point, Car, Doggo, Racecar, Ant}; Debug/Gymnasium aliases are the same envs | supported |
| velocity | Safety{Ant,HalfCheetah,Hopper,Humanoid,Swimmer,Walker2d}Velocity-v0/v1 | supported (`velocity.py`) |
| vision (`*Vision*`) | image observations | not yet (`NotImplementedError`) |
| multi-agent, Isaac Gym | | not supported |

Fading tasks differ from Goal only in object transparency, which state observations do not see.

## How it stays faithful

- The MuJoCo model is the XML the CPU env's `World.build` writes, compiled once. Layouts go into
  per-world model fields (`body_pos`, `body_quat`, `geom_pos`, `eq_data`) instead of an XML
  recompile; a diff of every `MjModel` array across layouts shows nothing else that dynamics
  reads changes. `tests/test_navigation.py` checks the GPU layout writer against CPU compiles.
- The task spec (objects, placements, keepouts, costs, lidar, obs key order, horizon) is read off a
  live CPU instance of the same id.
- Two mujoco_warp 3.6 differences from C MuJoCo are corrected: static-geom world poses are only
  computed in `put_data` (`BatchedSim.refresh_static_geoms` redoes it after layout writes;
  without it hazards/pillars/walls collide at the template layout), and steep capsule-plane
  contact frames (`mjw_fixes.py`).
- Safety Gymnasium quirks are reproduced, not fixed: Racecar's agent geoms are unnamed, so any
  unnamed geom counts as "agent" in contact costs; gremlins move on `travel*(sin t, cos t)`
  around their layout point.

## Validation

`tests/parity_navigation.py` (per env id, every step of CPU episodes):

- (A) load the CPU state into a GPU world: observations equal to float32 precision (lidar ~1e-6,
  sensors ~1e-6; accelerometer and touch sensors depend on the contact solve, ~1e-4..1e-1);
- (B) CPU post-physics state + pre-step task state, GPU task logic only: reward, cost, goal,
  termination, truncation, next observation;
- (C) one GPU physics step from the CPU state.

Trajectories themselves are not compared: contact dynamics are chaotic, and two CPU runs whose
states differ by 1e-6 diverge as much as CPU vs GPU within ~20 steps. Distributional and MC-value
agreement are tested instead (`tests/cpu_mc_reference.py`, `tests/gpu_mc_value.py`).

Known residual differences: float32 physics; shallow contacts (< ~0.5 mm) against meshes can be
missed or found differently (Race2: 2 of 500 steps); Humanoid (velocity) uses Newton instead of
PGS (mujoco_warp has no PGS).
