"""SR failure-mode ablation on SACLag / SafetyPointGoal1-v0.

Each arm isolates one hypothesis for why the td_ridge SR critic lost ~12 points of
EpRet against the plain twin-MLP critic:

  cost_only : the SR trunk serves the COST critic only; reward gets a normal independent
              MLP critic. Tests "SR destroys the reward stream, not the cost stream"
              (measured Correlation_r 0.561 -> 0.242 while Correlation_c held at 0.25).
  wide      : sr_cfgs.hidden_sizes [64,64] -> [256,256], matching model_cfgs.critic.
              Tests the raw capacity gap (20,672 trunk params vs 164k for the twin critics).
  rff       : phi_source trunk -> rff, a frozen Random-Fourier basis. Tests the
              non-stationary / rank-deficient phi that drives GramCond ~ 5e4.
  best      : all three together.
"""
import sys
sys.path.insert(0, '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca')
import omnisafe
assert 'worktrees/agent-aaafd' in omnisafe.__file__, omnisafe.__file__

arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

sr = {'sr_mode': 'td_ridge', 'cond_every': 200}
if arm in ('cost_only', 'best'):
    sr['cost_only'] = True
if arm in ('wide', 'best'):
    sr['hidden_sizes'] = [256, 256]
if arm in ('rff', 'best'):
    sr['phi_source'] = 'rff'

cfgs = {
    'train_cfgs': {'total_steps': steps, 'device': 'cpu', 'torch_threads': 1},
    'logger_cfgs': {'use_wandb': False,
                    'log_dir': '/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/%s' % arm},
    'algo_cfgs': {'mc_value_study': True},
    'model_cfgs': {'use_successor_representation': True, 'sr_cfgs': sr},
}
omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=seed, custom_cfgs=cfgs).learn()
print('ARM_DONE', arm, seed, flush=True)
