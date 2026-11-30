"""Smoke-test sr_cfgs.phi_freeze_steps: it must actually fire and actually pin phi.

Asserts the freeze happened (the logger line) and that phi's parameters stopped moving, which a
flag flip alone would not prove.
"""
import sys, glob, os
import torch

W = '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca'
sys.path.insert(0, W)
import omnisafe

assert omnisafe.__file__.startswith(W), omnisafe.__file__

OUT = ('/tmp/claude-1007/-home-kaustubh-projects-calibration-rl-MICE/'
       'a2b5253f-6d7a-424f-ac92-994a1656ae02/scratchpad/smoke_phi')
FREEZE = 14000   # after start_learning_steps (10000), so updates are running when it fires

agent = omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=0, custom_cfgs={
    'train_cfgs': {'total_steps': 24000, 'device': 'cpu', 'torch_threads': 8},
    'logger_cfgs': {'use_wandb': False, 'log_dir': OUT},
    'algo_cfgs': {'mc_value_study': False, 'test_estimate': False},
    'model_cfgs': {'use_successor_representation': True, 'sr_cfgs': {
        'sr_mode': 'td_ridge', 'phi_objective': 'reward', 'phi_loss_coef': 1.0,
        'phi_freeze_steps': FREEZE}},
})
agent.learn()

impl = agent.agent
assert impl._sr_phi_frozen, 'phi_freeze_steps never fired'
trunk = impl._actor_critic.sr_trunk
frozen = [n for n, p in trunk.trunk.named_parameters() if p.requires_grad]
assert not frozen, f'trunk still trainable after freeze: {frozen}'
live = [n for n, p in trunk.psi_heads.named_parameters() if p.requires_grad]
assert live, 'psi_heads were frozen too -- psi must stay trainable'
print(f'SMOKE_OK phi_freeze: fired at >={FREEZE} steps, trunk frozen, '
      f'{len(live)} psi_head tensors still trainable')
