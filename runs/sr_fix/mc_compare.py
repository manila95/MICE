"""Compare the Monte-Carlo value-function study across the SR ablation arms.

The study holds 17 probe layouts fixed by seed and re-rolls the stochastic policy from each
10 times, so the reference is a sample mean with a reported variance rather than one draw.
The probe seeds are identical across every arm and epoch, so the arms are scored on the same
states.

Three questions, in order:
  bias      -- MeanPred vs MeanTrue: is the critic's scale right?
  ranking   -- Correlation(pred, true): can it order states even if the scale is off?
  blame     -- Correlation(target, true) vs Correlation(pred, target): is the bootstrapped
               TD target itself wrong, or is the critic failing to fit a target that is fine?
"""
from __future__ import annotations
import csv, glob, os, statistics, sys

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
ARMS = [('base', RUNS + '/sr_vs_base/base'), ('sr', RUNS + '/sr_vs_base/sr'),
        ('phi_reward', RUNS + '/sr_fix/phi_reward'), ('best', RUNS + '/sr_fix/best'),
        ('dim256_phi', RUNS + '/sr_fix/dim256_phi')]


def seeds(root):
    return sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv')))


def at_epoch(rows, ep, key):
    for r in rows:
        if r.get('Train/Epoch') and int(float(r['Train/Epoch'])) == ep:
            v = r.get(key)
            if v not in (None, '', 'nan', 'None'):
                try:
                    return float(v)
                except ValueError:
                    return float('nan')
    return float('nan')


def mean(xs):
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else float('nan')


EP = int(sys.argv[1]) if len(sys.argv) > 1 else 499
data = {n: [list(csv.DictReader(open(p))) for p in seeds(r)] for n, r in ARMS}

for stream, label in (('r', 'REWARD'), ('c', 'COST')):
    print(f'\n{"="*96}\n{label} critic vs Monte-Carlo truth  (epoch {EP}, 17 probes x 10 repeats, '
          f'mean over 3 seeds)\n{"="*96}')
    print(f'{"arm":<12} {"MeanTrue":>9} {"MeanPred":>9} {"bias":>8} {"bias%":>7} '
          f'{"MCsd":>7} {"Corr":>7} {"Corr(tgt,true)":>15} {"Corr(pred,tgt)":>15}')
    print('-' * 96)
    for name, rowsets in data.items():
        g = lambda k: mean([at_epoch(rs, EP, f'MCStudy/{k}_{stream}') for rs in rowsets])
        true, pred = g('MeanTrue'), g('MeanPred')
        err, var = g('EstimationError'), g('MeanVar')
        corr, ctt, cpt = g('Correlation'), g('Correlation_target_true'), g('Correlation_pred_target')
        sd = var ** 0.5 if var == var and var >= 0 else float('nan')
        pct = 100 * err / abs(true) if true == true and abs(true) > 1e-9 else float('nan')
        print(f'{name:<12} {true:9.3f} {pred:9.3f} {err:8.3f} {pct:6.0f}% {sd:7.3f} '
              f'{corr:7.3f} {ctt:15.3f} {cpt:15.3f}')
