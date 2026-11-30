"""Calibration of the reward and cost critics against the Monte-Carlo reference.

Each point is one probe state at epoch 499 (17 probes x 3 seeds). The MC reference is the
mean of 10 re-rolls from an exactly reproduced layout, so the horizontal axis is an estimate
with known variance rather than a single draw. The diagonal is perfect calibration.
"""
from __future__ import annotations
import csv, glob, os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
ARMS = [('base', RUNS + '/sr_vs_base/base', '#257de0'),
        ('sr', RUNS + '/sr_vs_base/sr', '#f47230'),
        ('phi_reward', RUNS + '/sr_fix/phi_reward', '#00b894'),
        ('best', RUNS + '/sr_fix/best', '#f2a600'),
        ('dim256_phi', RUNS + '/sr_fix/dim256_phi', '#ee7fac')]
TEXT, MUTED = '#1a1a1a', '#6b6b6b'


def probes(root, stream, epoch='epoch_00499.pkl'):
    t, p = [], []
    for f in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'mc_eval_data', epoch))):
        d = pickle.load(open(f, 'rb'))['mc_study']['raw'][stream]
        t.append(np.asarray(d['mc_mean'], float))
        p.append(np.asarray(d['pred'], float))
    return (np.concatenate(t), np.concatenate(p)) if t else (np.array([]), np.array([]))


def series(root, key):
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


fig = plt.figure(figsize=(13.5, 8.2), dpi=190)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.92], hspace=0.34, wspace=0.22)

for col, (stream, label) in enumerate((('r', 'reward'), ('c', 'cost'))):
    ax = fig.add_subplot(gs[0, col])
    allv = []
    for name, root, colour in ARMS:
        t, p = probes(root, stream)
        if t.size:
            ax.scatter(t, p, s=20, color=colour, alpha=0.55, edgecolors='none', label=name)
            allv += [t, p]
    # The MC reference sets the x-range; predictions set the y-range. Forcing one shared
    # square range leaves half the cost panel empty, because the true cost-to-go is >= 0.
    tv = np.concatenate(allv[0::2])
    pv = np.concatenate(allv[1::2])
    xlo, xhi = tv.min(), np.percentile(tv, 99.5)
    ylo, yhi = np.percentile(pv, 1.0), np.percentile(pv, 99.0)
    xpad, ypad = 0.07 * (xhi - xlo), 0.07 * (yhi - ylo)
    d0, d1 = min(xlo - xpad, ylo - ypad), max(xhi + xpad, yhi + ypad)
    ax.plot([d0, d1], [d0, d1], color=MUTED, ls='--', lw=1.1, zorder=0)
    ax.text(min(xhi, yhi), min(xhi, yhi), ' perfect', color=MUTED, fontsize=8, va='center')
    if stream == 'c':
        ax.axhspan(ylo - ypad, 0, color='#d64545', alpha=0.07, zorder=0)
        ax.text(xlo, ylo - ypad, '  predicted cost < 0 (infeasible)',
                color='#b03030', fontsize=8, va='bottom')
    ax.set_xlim(xlo - xpad, xhi + xpad)
    ax.set_ylim(ylo - ypad, yhi + ypad)
    ax.set_xlabel(f'Monte-Carlo {label} return  (10 re-rolls per probe)', fontsize=9.5, color=TEXT)
    ax.set_ylabel(f'critic prediction', fontsize=9.5, color=TEXT)
    ax.set_title(f'{label.capitalize()} critic calibration at 1M steps',
                 fontsize=11, color=TEXT, loc='left', pad=8)
    ax.grid(alpha=0.16, lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#d4d4d4')
    ax.tick_params(colors=MUTED, labelsize=8.5)
    if col == 0:
        ax.legend(frameon=False, fontsize=8.5, loc='upper left', labelcolor=TEXT)

ax = fig.add_subplot(gs[1, :])
ax.axhspan(-45, 0, color='#d64545', alpha=0.06, zorder=0)
ax.axhline(0, color=MUTED, lw=1.0, zorder=1)
for name, root, colour in ARMS:
    for i, (xs, ys) in enumerate(series(root, 'MCStudy/MeanPred_c')):
        ax.plot(xs, ys, color=colour, lw=1.5, alpha=0.75,
                label=name if i == 0 else None, marker='o', ms=2.6)
ax.set_xlabel('environment steps', fontsize=9.5, color=TEXT)
ax.set_ylabel('mean predicted cost-to-go\nover the 17 fixed probes', fontsize=9.5, color=TEXT)
ax.set_title('The cost critic is unstable, not merely biased — same 17 probe states throughout',
             fontsize=11, color=TEXT, loc='left', pad=8)
ax.grid(alpha=0.16, lw=0.6)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color('#d4d4d4')
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.legend(frameon=False, fontsize=8.5, ncol=5, loc='upper left', labelcolor=TEXT)

fig.savefig('/home/kaustubh/projects/calibration_rl/MICE/figs/sr_fix_mc_value.png',
            bbox_inches='tight', facecolor='white')
fig.savefig('/home/kaustubh/projects/calibration_rl/MICE/figs/sr_fix_mc_value.pdf',
            bbox_inches='tight', facecolor='white')
print('wrote figs/sr_fix_mc_value.{png,pdf}')
