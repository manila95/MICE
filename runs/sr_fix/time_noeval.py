"""Wall-clock per epoch for SACLag at the tuned PointGoal1 defaults with ALL evaluation off.

There are THREE separate evaluations and all of them have to go:
  * mc_value_study    -- the 17-probe x 10-repeat Monte-Carlo study (170k env steps per study);
  * test_estimate     -- the value_eval rollouts, value_eval_episodes=20 complete episodes each,
                         on the same early/late step schedule (~39 evaluations over 3M);
  * eval_episodes     -- already 0 in the tuned PointGoal1 block.
What is left is pure rollout + gradient updates, which is what a headline "3M steps takes X"
should quote. Run one at a time on an idle box: these numbers do not survive contention (we measured a
9-way parallel launch costing 1.7x on its own).

    python time_noeval.py <epochs> <cpu|cuda:0> [gpu]   # 'gpu' = batched mujoco_warp simulator
"""
import sys, time

W = '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca'
sys.path.insert(0, W)
import omnisafe

assert omnisafe.__file__.startswith(W), omnisafe.__file__

epochs, device = int(sys.argv[1]), sys.argv[2]
gpu_sim = len(sys.argv) > 3 and sys.argv[3] == 'gpu'
SPE = 2000

cfgs = {
    'train_cfgs': {'total_steps': epochs * SPE, 'device': device, 'torch_threads': 16},
    'logger_cfgs': {'use_wandb': False, 'log_dir': '/tmp/claude-1007/'
                    '-home-kaustubh-projects-calibration-rl-MICE/'
                    'a2b5253f-6d7a-424f-ac92-994a1656ae02/scratchpad/timing'},
    'algo_cfgs': {'mc_value_study': False, 'test_estimate': False},
}
if gpu_sim:
    cfgs['env_cfgs'] = {'class_name': 'SafetyGymnasiumGPUEnv'}

t0 = time.perf_counter()
omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=0, custom_cfgs=cfgs).learn()
dt = time.perf_counter() - t0
label = ('GPU-sim ' if gpu_sim else 'CPU-sim ') + device
print(f'TIMING {label:16} {epochs} epochs in {dt:7.1f}s = {dt/epochs:5.2f} s/epoch '
      f'-> 3M steps (1500 epochs) = {dt/epochs*1500/3600:5.2f} h', flush=True)
