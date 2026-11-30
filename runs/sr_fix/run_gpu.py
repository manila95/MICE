"""SACLag on the batched GPU Safety-Gymnasium, otherwise the tuned PointGoal1 defaults.

Matched to runs/sr_vs_base/base3m so the two are comparable: same cost_limit 10, same
vector_env_nums 5, same update_cycle 2 (UTD 0.1), same mc_value_study_repeats 10, same 3M steps,
same seeds. The ONLY intended difference is the simulator and the device:

  * training steps run on mujoco_warp (float32) instead of MuJoCo (float64);
  * the MC value study runs all probes x repeats = 170 layouts as one batched GPU wave instead of
    mc_value_study_vector_envs=5 episodes at a time.

repeats stays at 10 deliberately. The parity run showed 10 is badly under-powered for the cost
stream (per-probe sd up to 8.7 on a mean of 3.1), and the GPU makes 48 nearly free -- but raising
it here would make these cost correlations incomparable with every arm already measured.
"""
import sys

W = '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca'
sys.path.insert(0, W)
import omnisafe

assert omnisafe.__file__.startswith(W), omnisafe.__file__

seed, steps, device = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]

omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=seed, custom_cfgs={
    'train_cfgs': {'total_steps': steps, 'device': device, 'torch_threads': 16},
    'logger_cfgs': {'use_wandb': False,
                    'log_dir': '/home/kaustubh/projects/calibration_rl/MICE/runs/gpu_base'},
    'algo_cfgs': {'mc_value_study': True},
    'env_cfgs': {'class_name': 'SafetyGymnasiumGPUEnv'},
}).learn()
print('GPU_ARM_DONE', seed, flush=True)
