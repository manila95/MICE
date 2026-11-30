"""Smoke-test each SACLag x Safety-Gymnasium path end to end, with the value study ON.

    python smoke.py cpu        # CPU env, CPU study          (needs the omnisafe env)
    python smoke.py gpu        # GPU env, GPU study          (needs the safety_gpu env)
    python smoke.py cpu_gpueval# CPU env, GPU study          (needs the safety_gpu env)

12 epochs = 24k steps. The first scheduled study at 10k steps is SKIPPED -- _eval_value_function
returns early while (epoch+1)*steps_per_epoch <= start_learning_steps (10000), i.e. while the
agent is still taking uniform-random warm-up actions -- so the first study that actually runs is
the 20k one at epoch 9. A 6-epoch run passes without ever entering the code under test.
Asserts that the study ran and produced finite correlations, not merely that nothing crashed.
"""
import glob, os, pickle, sys

W = '/home/kaustubh/projects/calibration_rl/MICE/.claude/worktrees/agent-aaafd980cbb5bc5ca'
sys.path.insert(0, W)
import omnisafe

assert omnisafe.__file__.startswith(W), omnisafe.__file__

mode = sys.argv[1]
OUT = ('/tmp/claude-1007/-home-kaustubh-projects-calibration-rl-MICE/'
       'a2b5253f-6d7a-424f-ac92-994a1656ae02/scratchpad/smoke_' + mode)

cfgs = {
    'train_cfgs': {'total_steps': 24000, 'torch_threads': 8,
                   'device': 'cuda:0' if mode == 'gpu' else 'cpu'},
    'logger_cfgs': {'use_wandb': False, 'log_dir': OUT},
    'algo_cfgs': {'mc_value_study': True},
}
if mode == 'gpu':
    cfgs['env_cfgs'] = {'class_name': 'SafetyGymnasiumGPUEnv'}
elif mode == 'cpu_gpueval':
    cfgs['algo_cfgs']['gpu_value_eval'] = True

omnisafe.Agent('SACLag', 'SafetyPointGoal1-v0', seed=0, custom_cfgs=cfgs).learn()

dumps = sorted(glob.glob(os.path.join(OUT, '**', 'mc_eval_data', 'epoch_*.pkl'), recursive=True))
assert dumps, f'{mode}: NO MC value study ran -- nothing was exercised'
with open(dumps[-1], 'rb') as fh:
    raw = pickle.load(fh)['mc_study']['raw']
for s in ('r', 'c'):
    pred, true = raw[s]['pred'], raw[s]['mc_mean']
    assert len(pred) == len(true) > 0, f'{mode}/{s}: empty study'
    assert all(p == p for p in pred), f'{mode}/{s}: NaN in predictions'
    assert all(t == t for t in true), f'{mode}/{s}: NaN in MC means'
print(f'SMOKE_OK {mode}: {len(dumps)} studies, {len(raw["r"]["pred"])} probes, finite')
