"""Training curves for frozen_sep, against base and kappa_cost as references.

frozen_sep replaces the learned phi with an UNTRAINED MLP (phi_source='separate':
62->64->64->64, tanh, orthogonal init) frozen at initialization. This is deliberately not
phi_source='random', which pins hidden_sizes=[] for a single random affine projection -- the
nonlinearity is what lets this basis escape the affine rank cap, so the two are different
experimental conditions and only this one was run.
Its interest is that it ranks cost better than any other arm (pooled probe AUC 0.740, 3/3 seeds
above base) while NOT being the best arm on constraint satisfaction -- so the curves worth
showing are the policy outcome AND the critic diagnostics side by side.

Colour follows the entity, matching figs/sr_fix_frontier.png: frozen_sep aqua, kappa_cost blue,
base grey. Three categorical slots, validated all-pairs (worst CVD dE 12.6, normal-vision 23.0);
the orange/aqua contrast WARN is discharged by the axis titles and the legend text, which name
every series in text rather than by colour alone.

Per-seed traces are drawn thin behind the seed mean. The base-vs-sr result turned on seeds not
overlapping, which a mean+band cannot show, so the individual seeds stay visible.
"""
from __future__ import annotations
import csv, glob, os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
SUBJECT = ('frozen_sep', RUNS + '/sr_fix/frozen_sep', '#00b894')
REFS = [('kappa_cost', RUNS + '/sr_fix/kappa_cost', '#257de0'),
        ('base', RUNS + '/sr_vs_base/base', '#8a8a8a')]
MA, LIMIT, TEXT, MUTED = 15, 10.0, '#1a1a1a', '#6b6b6b'
STEPS_PER_EPOCH = 2000


def series(path, key):
    xs, ys = [], []
    with open(path) as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            v = row.get(key)
            if v in (None, '', 'nan', 'None'):
                continue
            try:
                ys.append(float(v)); xs.append((i + 1) * STEPS_PER_EPOCH)
            except ValueError:
                pass
    return np.array(xs), np.array(ys)


def smooth(y, n=MA):
    if len(y) < 2:
        return y
    n = min(n, len(y))
    # Trailing mean: a centred window pads at the ends and distorts exactly the final epochs
    # the verdict is read off.
    out = np.empty_like(y, dtype=float)
    csum = np.concatenate([[0.0], np.cumsum(y, dtype=float)])
    for i in range(len(y)):
        lo = max(0, i + 1 - n)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def auc_curve(root):
    """Per-seed (steps, cost AUC) from the saved probe dumps. 0.5 = chance."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        xs, ys = [], []
        for f in sorted(glob.glob(os.path.join(d, 'mc_eval_data', 'epoch_*.pkl'))):
            with open(f, 'rb') as fh:
                blob = pickle.load(fh)
            raw = blob['mc_study'].get('raw')
            if not raw:
                continue
            pred = np.asarray(raw['c']['pred'], float)
            true = np.asarray(raw['c']['mc_mean'], float)
            pos, neg = pred[true > 0], pred[true == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            a = ((pos[:, None] > neg[None, :]).sum()
                 + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
            xs.append(blob['total_env_steps']); ys.append(a)
        if xs:
            out.append((np.array(xs), np.array(ys)))
    return out


PANELS = [
    ('Metrics/EpRet', 'episodic return', None, False),
    ('Metrics/EpCost', 'episodic cost', LIMIT, False),
    ('Metrics/LagrangeMultiplier', 'Lagrange multiplier $\\lambda$', 0.5, False),
    ('Misc/PhiEffRank', r'$\phi$ effective rank', None, False),
    ('Misc/RidgeResidualCost', 'ridge residual (cost)', None, False),
    ('__auc__', 'cost ranking: probe AUC', 0.5, False),
]

fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), dpi=200)
for ax, (key, title, hline, logy) in zip(axes.ravel(), PANELS):
    for name, root, colour in [SUBJECT] + REFS:
        subject = name == SUBJECT[0]
        if key == '__auc__':
            curves = auc_curve(root)
        else:
            curves = [series(p, key) for p in
                      sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv')))]
            curves = [(x, smooth(y)) for x, y in curves if len(x)]
        curves = [c for c in curves if len(c[0])]
        if not curves:
            continue
        if subject:
            for x, y in curves:
                ax.plot(x, y, color=colour, lw=0.8, alpha=0.33, zorder=2)
        n = min(len(y) for _, y in curves)
        mean = np.mean([y[:n] for _, y in curves], axis=0)
        ax.plot(curves[0][0][:n], mean, color=colour, lw=2.4 if subject else 1.5,
                alpha=1.0 if subject else 0.75, zorder=4 if subject else 3)
    if hline is not None:
        ax.axhline(hline, color=MUTED, ls='--', lw=1.0, zorder=1)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc='left', pad=6)
    ax.grid(alpha=0.16, lw=0.6)
    ax.set_xlabel('environment steps', fontsize=8.5, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)

axes.ravel()[1].annotate(f'cost limit {LIMIT:.0f}', (0.02, LIMIT), xycoords=('axes fraction', 'data'),
                         fontsize=8, color=MUTED, va='bottom')
axes.ravel()[2].annotate('cap 0.5', (0.02, 0.5), xycoords=('axes fraction', 'data'),
                         fontsize=8, color=MUTED, va='bottom')
axes.ravel()[5].annotate('chance', (0.02, 0.5), xycoords=('axes fraction', 'data'),
                         fontsize=8, color=MUTED, va='bottom')

# NB: 'separate' is an untrained MLP (62->64->64->64, tanh, orthogonal init), NOT the
# phi_source='random' setting, which is a single random AFFINE projection with no hidden layer.
# Calling this one "random" would name a different experimental condition that was never run.
fig.suptitle('frozen_sep: phi = normalize(MLP(s,a)) with an untrained 62-64-64-64 tanh net, '
             'frozen at init — SafetyPointGoal1-v0, 3 seeds, trailing MA15\n'
             'thin lines = individual seeds of frozen_sep; thick = seed mean',
             fontsize=12, color=TEXT, x=0.012, ha='left', y=0.995)
fig.legend(handles=[Line2D([], [], color=c, lw=2.4 if n == 'frozen_sep' else 1.5, label=n)
                    for n, _, c in [SUBJECT] + REFS],
           loc='upper right', ncol=3, frameon=False, fontsize=9.5,
           labelcolor=TEXT, bbox_to_anchor=(0.995, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_frozen_sep_curves.{ext}',
                bbox_inches='tight', facecolor='white')
print('wrote figs/sr_frozen_sep_curves.{png,pdf}')
