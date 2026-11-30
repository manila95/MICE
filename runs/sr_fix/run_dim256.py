"""Dimension-matched SR ablation on SACLag / SafetyPointGoal1-v0.

The SR-vs-base comparison so far was capacity-unfair: the SR trunk ran at
sr_cfgs.hidden_sizes [64,64] / sr_dim 64 (~20,672 params) against a base arm whose
model_cfgs.critic.hidden_sizes is [256,256] (~82k per critic, ~164k for the twin pair).
Both arms here widen the trunk to [256,256] AND raise sr_dim to 256 -- leaving sr_dim at
64 under a [256,256] trunk would keep a deliberate bottleneck, which the config's own
comment on hidden_sizes warns about.

  dim256     : matched width alone. Pure capacity test against the original 'sr' arm.
  dim256_phi : matched width plus phi_objective 'reward' (the variance-normalized
               immediate-reward/cost regression that trains phi itself).
"""
import sys

sys.path.insert(0, '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca')
import omnisafe  # noqa: E402

assert 'worktrees/agent-aaafd' in omnisafe.__file__, omnisafe.__file__

arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

sr = {
    'sr_mode': 'td_ridge',
    'cond_every': 200,
    'hidden_sizes': [256, 256],
    'sr_dim': 256,
}
if arm == 'dim256_phi':
    sr['phi_objective'] = 'reward'
    sr['phi_loss_coef'] = 1.0
elif arm != 'dim256':
    raise SystemExit('unknown arm %r (expected dim256 or dim256_phi)' % arm)

cfgs = {
    'train_cfgs': {'total_steps': steps, 'device': 'cpu', 'torch_threads': 1},
    'logger_cfgs': {'use_wandb': False,
                    'log_dir': '/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/%s' % arm},
    'algo_cfgs': {'mc_value_study': True},
    'model_cfgs': {'use_successor_representation': True, 'sr_cfgs': sr},
}
omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=seed, custom_cfgs=cfgs).learn()
print('ARM_DONE', arm, seed, flush=True)
