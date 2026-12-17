"""Record a SACLag run for the critic benchmark (omnisafe/utils/critic_bench.py).

The default SACLag config for the task, on the batched GPU env, with bench_record on.
Usage: record.py SEED TOTAL_STEPS DEVICE LOG_DIR [ENV_ID]
"""
import sys

import omnisafe

seed, steps, device, log_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
env_id = sys.argv[5] if len(sys.argv) > 5 else 'SafetyPointGoal1-v0'
omnisafe.Agent('SACLag', env_id, seed=seed, custom_cfgs={
    'train_cfgs': {'total_steps': steps, 'device': device, 'torch_threads': 8},
    'logger_cfgs': {'use_wandb': False, 'log_dir': log_dir},
    'algo_cfgs': {'bench_record': True, 'gpu_value_eval_max_worlds': 32768},
    'env_cfgs': {'class_name': 'SafetyGymnasiumGPUEnv'},
}).learn()
print('BENCH_RECORD_DONE', seed, flush=True)
