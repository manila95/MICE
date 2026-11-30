"""Second round of SR fixes, chosen from what the MC value study and the literature indicate.

Three arms, all config-only (no changes under omnisafe/):

  kappa_cost  The MC study showed the cost read-out swinging -30..+34 on fixed probes while
              GramCond sat at 4e4-2e5 against ridge_kappa 1e-3. _ridge_solve's own docstring
              records a train-minus-val RidgeR2 gap of 1.19 for cost against 0.05 for reward
              on this env -- the cost read-out is overfitting a near-singular Gram. Give the
              cost stream its own, much larger shrinkage and leave reward's alone.

  frozen_sep  Chua et al. (NeurIPS 2024) prove a constant phi with psi = phi/(1-gamma) is a
              zero-loss solution of the SF-TD recursion, which is the only loss touching our
              trunk. A phi frozen at initialization cannot reach it: collapse is impossible by
              construction. 'separate' is a deep random basis (nonlinear, so no affine rank
              cap), with orthogonal init to improve how much of sr_dim it actually spans.

  rff_tuned   The same stationarity idea with a named kernel instead of an arbitrary draw.
              phi_rff_bandwidth drives W ~ N(0, 1/bandwidth); at the shipped 1.0 on this
              62-dim input the cos argument swings over ~1.7 periods, which is a memorization
              basis -- measured rank 61.2/64 at R^2 -0.077. The median pairwise distance of
              [obs, act] here is 10.54, so that is the median-heuristic bandwidth.

phi_objective stays 'none' for the two frozen arms: a frozen phi has no trainable parameters,
and the config validator rejects the combination rather than silently no-opping.
"""
import sys

sys.path.insert(0, '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca')
import omnisafe

assert 'worktrees/agent-aaafd' in omnisafe.__file__, omnisafe.__file__

arm, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

# sr_mode MUST be set explicitly: the YAML default for this env is 'shared_trunk', which is a
# different architecture entirely (one trunk, two linear heads, trained by the ordinary value
# loss) and logs none of the td_ridge diagnostics. cond_every matches run_phi.py so the SVD-based
# rank/conditioning diagnostics are sampled at the same cadence as the arms being compared to.
sr: dict = {'sr_mode': 'td_ridge', 'cond_every': 200}

if arm == 'kappa_cost':
    sr['phi_objective'] = 'reward'
    sr['phi_loss_coef'] = 1.0
    sr['ridge_kappa_cost'] = 1.0          # 1000x the reward read-out's 1e-3
elif arm == 'frozen_sep':
    sr['phi_source'] = 'separate'
    sr['phi_orthogonal_init'] = True
elif arm == 'phi_freeze':
    # Learn phi, then pin it: Barreto et al. (2017) / SafeDSR's t_freeze, on our own SR rather
    # than on a substituted basis. phi's effective rank peaks at 6.2 near 50-70k steps and then
    # decays to ~2.4; 60k freezes it at the peak. Freezing phi also freezes the trunk, so psi
    # becomes a linear map of fixed features -- the classical SR setting.
    sr['phi_objective'] = 'reward'
    sr['phi_loss_coef'] = 1.0
    sr['phi_freeze_steps'] = 60000
elif arm == 'sep_costonly':
    # The missing cell of the 2x2. base/`best` rank REWARD best (Spearman .588/.577) because a
    # plain MLP reward critic is untouched by the SR; frozen_sep ranks COST best (probe AUC .766)
    # because an untrained nonlinear basis cannot collapse. cost_only:true keeps the plain MLP
    # reward critic AND puts the frozen basis on the cost stream only, so each stream uses the
    # representation that actually ranks it. Nothing else in the ablation combines them.
    sr['cost_only'] = True
    sr['phi_source'] = 'separate'
    sr['phi_orthogonal_init'] = True
elif arm == 'sep_costonly_k':
    # As sep_costonly, plus kappa_cost's cost-readout shrinkage. The three fixes target three 
    # independent defects: reward critic (cost_only), cost BASIS (separate), cost READOUT (kappa).
    sr['cost_only'] = True
    sr['phi_source'] = 'separate'
    sr['phi_orthogonal_init'] = True
    sr['ridge_kappa_cost'] = 1.0
elif arm == 'rff_tuned':
    sr['phi_source'] = 'rff'
    sr['phi_rff_bandwidth'] = 10.54       # median pairwise distance of [obs, act], measured
else:
    raise SystemExit(f'unknown arm {arm!r}')

omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=seed, custom_cfgs={
    'train_cfgs': {'total_steps': steps, 'device': 'cpu', 'torch_threads': 1},
    'logger_cfgs': {'use_wandb': False,
                    'log_dir': '/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/%s' % arm},
    'algo_cfgs': {'mc_value_study': True},
    'model_cfgs': {'use_successor_representation': True, 'sr_cfgs': sr},
}).learn()
print('ARM_DONE', arm, seed, flush=True)
