"""Pearson vs Spearman vs Kendall for the MC probe study.

The logged MCStudy/Correlation_* is PEARSON (value_eval.py:818 uses torch.corrcoef). On a cost
target where most probes are exactly zero, Pearson is the wrong summary: it is driven by the few
large values and says nothing about whether the critic ORDERS states correctly.

Spearman is reported with the caveat that it ties every zero-cost probe at one rank, so it is
largely testing whether the critic separates the costly probes from the free ones. Kendall tau-b
is the tie-corrected version and is the one to trust here. AUC asks that separation question
directly: P(pred ranks a costly probe above a free one).
"""
from __future__ import annotations
import glob, os, pickle, statistics, sys
import numpy as np
from scipy import stats

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
ARMS = [('base', RUNS + '/sr_vs_base/base'), ('sr', RUNS + '/sr_vs_base/sr'),
        ('phi_reward', RUNS + '/sr_fix/phi_reward'), ('best', RUNS + '/sr_fix/best'),
        ('kappa_cost', RUNS + '/sr_fix/kappa_cost'), ('phi_freeze', RUNS + '/sr_fix/phi_freeze'),
        ('frozen_sep', RUNS + '/sr_fix/frozen_sep'), ('rff_tuned', RUNS + '/sr_fix/rff_tuned')]
MIN_EPOCH = int(sys.argv[1]) if len(sys.argv) > 1 else 240


def auc(pred, true):
    """P(pred higher on a costly probe than on a free one); 0.5 = chance. None if degenerate."""
    pos, neg = pred[true > 0], pred[true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def collect(root):
    """Per-seed lists of (pearson, spearman, kendall, auc, zero_frac) for the cost stream."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        seed = os.path.basename(d)[:8]
        rows = []
        for f in sorted(glob.glob(os.path.join(d, 'mc_eval_data', 'epoch_*.pkl'))):
            ep = int(os.path.basename(f).split('_')[1].split('.')[0])
            if ep < MIN_EPOCH:
                continue
            with open(f, 'rb') as fh:
                raw = pickle.load(fh)['mc_study'].get('raw')
            if not raw:
                continue
            rec = {}
            for s in ('r', 'c'):
                pred = np.asarray(raw[s]['pred'], float)
                true = np.asarray(raw[s]['mc_mean'], float)
                if pred.std() == 0 or true.std() == 0:
                    continue
                rec[s] = (
                    stats.pearsonr(pred, true)[0],
                    stats.spearmanr(pred, true)[0],
                    stats.kendalltau(pred, true, variant='b')[0],
                    auc(pred, true) if s == 'c' else None,
                    float((true == 0).mean()) if s == 'c' else None,
                )
            if rec:
                rows.append((ep, rec))
        if rows:
            out[seed] = rows
    return out


for stream, label in (('c', 'COST'), ('r', 'REWARD')):
    print(f'===== {label}: probe-level rank agreement, epochs >= {MIN_EPOCH} =====')
    hdr = f'{"arm":<11} {"seed":<9} {"n":>3} {"Pearson":>8} {"Spearman":>9} {"Kendall":>8}'
    if stream == 'c':
        hdr += f' {"AUC":>6} {"zero%":>6}'
    print(hdr)
    for name, root in ARMS:
        data = collect(root)
        agg = {k: [] for k in ('p', 's', 'k', 'a', 'z')}
        for seed, rows in data.items():
            vals = [rec[stream] for _, rec in rows if stream in rec]
            if not vals:
                continue
            p = statistics.mean(v[0] for v in vals)
            sp = statistics.mean(v[1] for v in vals)
            kd = statistics.mean(v[2] for v in vals)
            line = f'{name:<11} {seed:<9} {len(vals):3} {p:8.3f} {sp:9.3f} {kd:8.3f}'
            if stream == 'c':
                au = [v[3] for v in vals if v[3] is not None]
                zr = [v[4] for v in vals if v[4] is not None]
                a = statistics.mean(au) if au else float('nan')
                z = statistics.mean(zr) if zr else float('nan')
                line += f' {a:6.3f} {100*z:5.0f}%'
                agg['a'].append(a); agg['z'].append(z)
            print(line)
            agg['p'].append(p); agg['s'].append(sp); agg['k'].append(kd)
        if agg['p']:
            line = (f'{name:<11} {"MEAN":<9} {"":>3} {statistics.mean(agg["p"]):8.3f} '
                    f'{statistics.mean(agg["s"]):9.3f} {statistics.mean(agg["k"]):8.3f}')
            if stream == 'c' and agg['a']:
                line += f' {statistics.mean(agg["a"]):6.3f} {100*statistics.mean(agg["z"]):5.0f}%'
            print(line)
        print()
