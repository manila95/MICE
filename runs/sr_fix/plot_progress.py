"""Plot SR-ablation training progress so far.

Trailing (not centred) moving averages: a centred window pads at the ends, which distorts
exactly the most recent epochs this plot exists to show. One measure per panel -- never two
y-scales on one axis.

Colour follows the arm, in fixed categorical order, and stays identical across all four panels
and both figures, so a reader who learns a colour once keeps it everywhere.

Two figures are written: the full 1M-step view, in which the new arms are necessarily a sliver
against the completed references, and a zoom to the new arms' current extent, which is the one
to read while they are still running.
"""
from __future__ import annotations

import csv
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
FIGS = '/home/kaustubh/projects/calibration_rl/MICE/figs'
STEPS_PER_EPOCH = 2000
MA = 10                      # trailing window; the new arms only have ~25 epochs so far

# Fixed categorical order -- slots 1..7 of the validated palette.
ARMS = [
    ('base',       RUNS + '/sr_vs_base/base',   '#257de0'),
    ('sr',         RUNS + '/sr_vs_base/sr',     '#f47230'),
    ('phi_reward', RUNS + '/sr_fix/phi_reward', '#00b894'),
    ('best',       RUNS + '/sr_fix/best',       '#f2a600'),
    ('dim256_phi', RUNS + '/sr_fix/dim256_phi', '#ee7fac'),
]
PANELS = [
    ('Metrics/EpRet',            'Episode return',          False),
    ('Metrics/EpCost',           'Episode cost',            False),
    ('Misc/PhiEffRank',          'phi effective rank',      False),
    ('Misc/RidgeResidualReward', 'Ridge residual, reward',  True),
]
TEXT, MUTED = '#1a1a1a', '#6b6b6b'


def series(path: str, key: str) -> np.ndarray:
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        try:
            out.append(float(row.get(key)))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.asarray(out, dtype=float)


def trailing(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        chunk = chunk[~np.isnan(chunk)]
        if len(chunk):
            out[i] = chunk.mean()
    return out


def build(xmax, tag: str, subtitle: str) -> int:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.patch.set_facecolor('white')
    handles: dict = {}
    newest = 0

    for ax, (key, title, logy) in zip(axes.ravel(), PANELS):
        for name, root, colour in ARMS:
            paths = sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv')))
            if not paths:
                continue
            curves = [trailing(series(p, key), MA) for p in paths]
            if all(np.all(np.isnan(c)) for c in curves):
                continue
            width = min(len(c) for c in curves)
            stack = np.vstack([c[:width] for c in curves])
            x = (np.arange(width) + 1) * STEPS_PER_EPOCH
            with np.errstate(invalid='ignore'):
                mean = np.nanmean(stack, 0)
                lo, hi = np.nanmin(stack, 0), np.nanmax(stack, 0)
            if name not in ('base', 'sr'):
                newest = max(newest, width * STEPS_PER_EPOCH)
            ax.fill_between(x, lo, hi, color=colour, alpha=0.13, linewidth=0)
            line, = ax.plot(x, mean, color=colour, linewidth=2.0, label=name)
            handles.setdefault(name, line)

        if key == 'Metrics/EpCost':
            ax.axhline(10.0, color=MUTED, linewidth=1.2, linestyle=':')
            ax.annotate('cost limit 10', xy=(0.015, 10), xycoords=('axes fraction', 'data'),
                        ha='left', va='bottom', fontsize=8.5, color=MUTED,
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.9))
        if logy:
            ax.set_yscale('log')
        if xmax is None and newest:
            ax.axvline(newest, color=MUTED, linewidth=1.0, linestyle='--', alpha=0.65)
        if xmax is not None:
            ax.set_xlim(0, xmax)

        ax.set_title(title, fontsize=11.5, color=TEXT, loc='left', pad=8)
        ax.set_xlabel('environment steps', fontsize=9, color=MUTED)
        ax.grid(True, alpha=0.16, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#d4d4d4')
        ax.tick_params(colors=MUTED, labelsize=8.5)

    order = [n for n, _, _ in ARMS if n in handles]
    fig.legend([handles[n] for n in order], order, loc='upper center', ncol=len(order),
               frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.985), labelcolor=TEXT)
    fig.suptitle(
        f'SR ablation progress — SACLag / SafetyPointGoal1-v0, 3 seeds, trailing MA{MA}',
        fontsize=12.5, color=TEXT, y=1.0, x=0.012, ha='left')
    fig.text(0.012, 0.005, subtitle, fontsize=8.3, color=MUTED, ha='left')
    fig.tight_layout(rect=(0, 0.022, 1, 0.945))
    for ext in ('png', 'pdf'):
        fig.savefig(f'{FIGS}/sr_fix_{tag}.{ext}', dpi=160, bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)
    return newest


FULL = ('Band = min–max across 3 seeds. Dashed line = how far the new arms have run; base '
        'and sr are completed 1M-step references. base/sr predate the PhiEffRank diagnostic, '
        'so they are absent from that panel.')
ZOOM = ('Zoomed to the new arms’ current extent. Band = min–max across 3 seeds; base '
        'and sr are the completed 1M-step references shown over the same early window. Returns '
        'at this horizon are not yet meaningful — read the two diagnostic panels.')

if __name__ == '__main__':
    reached = build(None, 'progress', FULL)
    build(reached, 'progress_zoom', ZOOM)
    print(f'wrote {FIGS}/sr_fix_progress.{{png,pdf}} and sr_fix_progress_zoom.{{png,pdf}}')
    print(f'new arms have reached {reached:,} env steps')
