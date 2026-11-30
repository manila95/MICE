"""Critic-vs-Monte-Carlo correlation: the original SR critic against the plain twin-MLP base.

Top row: the per-eval correlation over training. Each eval scores 17 probe states, where
|r| < 0.482 is not distinguishable from zero at 95% -- that band is drawn, because most of
these points sit inside it and a line plot alone would invite reading noise as a trend.

Bottom row: the underlying scatter at the four late evals pooled, which is what the
correlation is computed from.
"""
from __future__ import annotations
import csv, glob, os
import numpy as np
import pickle
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
ARMS = [('base', RUNS + '/sr_vs_base/base', '#257de0'),
        ('sr', RUNS + '/sr_vs_base/sr', '#f47230')]
LATE = ['epoch_00349.pkl', 'epoch_00399.pkl', 'epoch_00449.pkl', 'epoch_00499.pkl']
NULL = 0.482           # critical |r| for n=17 at p=0.05, two-tailed
TEXT, MUTED = '#1a1a1a', '#6b6b6b'


def traj(root, key):
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv'))):
        xs, ys = [], []
        for r in csv.DictReader(open(f)):
            v = r.get(key)
            if v not in (None, '', 'nan', 'None'):
                try:
                    xs.append(int(float(r['Train/Epoch'])) * 2000)
                    ys.append(float(v))
                except (ValueError, TypeError):
                    pass
        out.append((np.array(xs), np.array(ys)))
    return out


def late(root, stream):
    T, P = [], []
    for sd in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        for e in LATE:
            f = os.path.join(sd, 'mc_eval_data', e)
            if os.path.exists(f):
                d = pickle.load(open(f, 'rb'))['mc_study']['raw'][stream]
                T.append(np.asarray(d['mc_mean'], float))
                P.append(np.asarray(d['pred'], float))
    return np.concatenate(T), np.concatenate(P)


fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), dpi=190)
fig.subplots_adjust(hspace=0.36, wspace=0.21)

for col, (stream, label) in enumerate((('r', 'reward'), ('c', 'cost'))):
    ax = axes[0][col]
    ax.axhspan(-NULL, NULL, color=MUTED, alpha=0.10, zorder=0)
    ax.axhline(0, color=MUTED, lw=1.0, zorder=1)
    ax.text(0.015, 0.025, f'|r| < {NULL:.2f}: not distinguishable from zero (n=17)',
            transform=ax.transAxes, fontsize=8, color=MUTED)
    for name, root, colour in ARMS:
        for i, (xs, ys) in enumerate(traj(root, f'MCStudy/Correlation_{stream}')):
            ax.plot(xs, ys, color=colour, lw=1.6, alpha=0.8, marker='o', ms=3.0,
                    label=name if i == 0 else None)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel('environment steps', fontsize=9.5, color=TEXT)
    ax.set_ylabel(f'corr(prediction, MC truth)', fontsize=9.5, color=TEXT)
    ax.set_title(f'{label.capitalize()} critic — ranking quality over training',
                 fontsize=11, color=TEXT, loc='left', pad=8)
    ax.legend(frameon=False, fontsize=9, loc='lower right', labelcolor=TEXT, ncol=2)

    ax = axes[1][col]
    txt = []
    for name, root, colour in ARMS:
        T, P = late(root, stream)
        ax.scatter(T, P, s=22, color=colour, alpha=0.55, edgecolors='none', label=name)
        r = stats.pearsonr(T, P)[0]
        per = []
        for sd in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
            t, p = [], []
            for e in LATE:
                f = os.path.join(sd, 'mc_eval_data', e)
                if os.path.exists(f):
                    d = pickle.load(open(f, 'rb'))['mc_study']['raw'][stream]
                    t.append(np.asarray(d['mc_mean'], float))
                    p.append(np.asarray(d['pred'], float))
            per.append(stats.pearsonr(np.concatenate(t), np.concatenate(p))[0])
        txt.append(f'{name}: pooled r={r:+.2f}   per-seed [{min(per):+.2f}, {max(per):+.2f}]')
    xlo, xhi = T.min(), np.percentile(np.concatenate([late(r_, stream)[0] for _, r_, _ in ARMS]), 99)
    ylo = np.percentile(np.concatenate([late(r_, stream)[1] for _, r_, _ in ARMS]), 1)
    yhi = np.percentile(np.concatenate([late(r_, stream)[1] for _, r_, _ in ARMS]), 99)
    d0, d1 = min(xlo, ylo), max(xhi, yhi)
    ax.plot([d0, d1], [d0, d1], color=MUTED, ls='--', lw=1.1, zorder=0)
    ax.set_xlim(xlo - 0.07 * (xhi - xlo), xhi + 0.07 * (xhi - xlo))
    ax.set_ylim(ylo - 0.07 * (yhi - ylo), yhi + 0.07 * (yhi - ylo))
    ax.text(0.015, 0.955, '\n'.join(txt), transform=ax.transAxes, fontsize=8.5,
            color=TEXT, va='top', linespacing=1.5)
    ax.set_xlabel(f'Monte-Carlo {label} return', fontsize=9.5, color=TEXT)
    ax.set_ylabel('critic prediction', fontsize=9.5, color=TEXT)
    ax.set_title(f'{label.capitalize()} critic — the four late evals pooled (dashed = perfect)',
                 fontsize=11, color=TEXT, loc='left', pad=8)

for row in axes:
    for ax in row:
        ax.grid(alpha=0.16, lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#d4d4d4')
        ax.tick_params(colors=MUTED, labelsize=8.5)

fig.suptitle('SR critic vs plain twin-MLP base: can either rank states against Monte-Carlo truth?',
             fontsize=12.5, color=TEXT, x=0.5, y=0.985)
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_vs_base_correlation.{ext}',
                bbox_inches='tight', facecolor='white')
print('wrote figs/sr_vs_base_correlation.{png,pdf}')
