"""SR failure-mode ablation (phi-objective arms) on SACLag / SafetyPointGoal1-v0.

Companion to run.py. Each arm isolates one hypothesis for why the td_ridge SR critic lost
~12 points of EpRet against the plain twin-MLP critic:

  cost_only  : SR trunk serves the COST critic only; reward gets a normal independent MLP
               critic. Tests "SR damages the reward stream, not the cost stream" -- measured
               Correlation_r 0.561 -> 0.242 while Correlation_c held at 0.25.
  phi_reward : phi_objective 'reward' at the ORIGINAL [64,64]/64 width, so the fix is isolated
               from any capacity change. Tests whether training phi to predict the immediate
               reward undoes the rank collapse (PhiEffRank 1.5 of 64) that leaves the ridge
               unable to fit the reward it is supposed to factorize.
  best       : cost_only + [256,256] trunk + phi_reward together.
"""
import sys
sys.path.insert(0, '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca')
import omnisafe
assert 'worktrees/agent-aaafd' in omnisafe.__file__, omnisafe.__file__

arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

sr = {'sr_mode': 'td_ridge', 'cond_every': 200}
if arm in ('cost_only', 'best'):
    sr['cost_only'] = True
if arm in ('phi_reward', 'best'):
    sr['phi_objective'] = 'reward'
    sr['phi_loss_coef'] = 1.0
if arm == 'best':
    sr['hidden_sizes'] = [256, 256]

omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=seed, custom_cfgs={
    'train_cfgs': {'total_steps': steps, 'device': 'cpu', 'torch_threads': 1},
    'logger_cfgs': {'use_wandb': False,
                    'log_dir': '/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/%s' % arm},
    'algo_cfgs': {'mc_value_study': True},
    'model_cfgs': {'use_successor_representation': True, 'sr_cfgs': sr},
}).learn()
print('ARM_DONE', arm, seed, flush=True)
