"""The 3M hybrid arms against a matched base, on both the policy axis and the critic axis.

Six panels, because the policy result and the critic result point different ways and showing
only one of them would misrepresent the run:

  Row 1 (policy)  EpRet, EpCost, lambda.
  Row 2 (critic)  reward Spearman, cost AUC, and -- the panel that keeps the AUC panel honest --
                  the fraction of probes whose true cost-to-go is exactly zero. AUC is
                  P(costly probe scored above a free one); when a policy is so infeasible that
                  almost no probe is free, the AUC is computed against one or two negatives and
                  is noise. sep_costonly_k sits there, so its rising AUC is NOT a result.

Critic metrics come from the per-probe raw arrays in mc_eval_data/*.pkl, averaged over seeds
within non-overlapping epoch windows; policy metrics are a trailing MA over progress.csv.
"""
from __future__ import annotations
import csv, glob, os, pickle, statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
# Validated categorical slots (CVD dE 12.6, normal-vision 23.0 all-pairs); contrast WARN is
# discharged by the direct labels in the legend, not dismissed.
ARMS = [('base3m',         RUNS + '/sr_vs_base/base3m',    '#257de0'),
        ('sep_costonly',   RUNS + '/sr_fix/sep_costonly',  '#f47230'),
        ('sep_costonly_k', RUNS + '/sr_fix/sep_costonly_k', '#00b894')]
STEPS_PER_EPOCH = 2000
W = 25                                   # trailing MA for policy panels
WINDOWS = [(240, 520), (520, 800), (800, 1080), (1080, 1360), (1360, 1500)]


def auc(pred, true):
    pos, neg = pred[true > 0], pred[true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def policy(root, key):
    """Seed-mean trailing MA of one progress.csv column, plus the per-seed curves."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        rows = list(csv.DictReader(open(os.path.join(d, 'progress.csv'))))
        v = np.array([float(r[key]) for r in rows])
        ma = np.array([v[max(0, i - W):i + 1].mean() for i in range(len(v))])
        out.append(ma)
    n = min(len(x) for x in out)
    return np.stack([x[:n] for x in out])


def critic(root):
    """Per-window (reward Spearman, cost AUC, zero-probe fraction), averaged over seeds."""
    per = {w: {'s': [], 'a': [], 'z': []} for w in WINDOWS}
    for d in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        for f in sorted(glob.glob(os.path.join(d, 'mc_eval_data', 'epoch_*.pkl'))):
            ep = int(os.path.basename(f).split('_')[1].split('.')[0])
            win = next((w for w in WINDOWS if w[0] <= ep <= w[1]), None)
            if win is None:
                continue
            raw = pickle.load(open(f, 'rb'))['mc_study'].get('raw')
            if not raw:
                continue
            pr, tr = np.asarray(raw['r']['pred'], float), np.asarray(raw['r']['mc_mean'], float)
            pc, tc = np.asarray(raw['c']['pred'], float), np.asarray(raw['c']['mc_mean'], float)
            if pr.std() and tr.std():
                per[win]['s'].append(stats.spearmanr(pr, tr)[0])
            per[win]['z'].append(float((tc == 0).mean()))
            a = auc(pc, tc) if pc.std() else None
            if a is not None:
                per[win]['a'].append(a)
    mid = [(lo + hi) / 2 * STEPS_PER_EPOCH / 1e6 for lo, hi in WINDOWS]
    pick = lambda k: [statistics.mean(per[w][k]) if per[w][k] else np.nan for w in WINDOWS]
    return mid, pick('s'), pick('a'), pick('z')


fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
for name, root, col in ARMS:
    for j, (key, a) in enumerate((('Metrics/EpRet', ax[0, 0]),
                                  ('Metrics/EpCost', ax[0, 1]),
                                  ('Metrics/LagrangeMultiplier', ax[0, 2]))):
        cur = policy(root, key)
        x = np.arange(cur.shape[1]) * STEPS_PER_EPOCH / 1e6
        for s in cur:
            a.plot(x, s, color=col, lw=0.7, alpha=0.3)
        a.plot(x, cur.mean(0), color=col, lw=2, label=name)
    mid, sp, au, zr = critic(root)
    ax[1, 0].plot(mid, sp, color=col, lw=2, marker='o', ms=6, label=name)
    ax[1, 1].plot(mid, au, color=col, lw=2, marker='o', ms=6, label=name)
    ax[1, 2].plot(mid, zr, color=col, lw=2, marker='o', ms=6, label=name)

ax[0, 0].set_title('Episode return')
ax[0, 1].set_title('Episode cost')
ax[0, 1].axhline(10, color='#8a8a8a', ls='--', lw=1.5)
ax[0, 1].text(0.02, 10, ' cost limit', color='#8a8a8a', va='bottom', fontsize=9)
ax[0, 1].set_yscale('log')
ax[0, 2].set_title(r'Lagrange multiplier $\lambda$')
ax[0, 2].axhline(0.5, color='#8a8a8a', ls='--', lw=1.5)
ax[0, 2].text(0.02, 0.5, ' cap', color='#8a8a8a', va='bottom', fontsize=9)
ax[1, 0].set_title('Reward critic: probe Spearman\n(higher = ranks states better)')
ax[1, 1].set_title('Cost critic: probe AUC\n(0.5 = cannot tell costly from free)')
ax[1, 1].axhline(0.5, color='#8a8a8a', ls='--', lw=1.5)
ax[1, 1].text(0.3, 0.5, ' chance', color='#8a8a8a', va='bottom', fontsize=9)
ax[1, 2].set_title('Fraction of probes with ZERO true cost\n(the AUC panel is unreliable as this falls)')

for a in ax.flat:
    a.set_xlabel('env steps (M)')
    a.grid(alpha=0.25, lw=0.6)
    a.spines[['top', 'right']].set_visible(False)
    a.legend(frameon=False, fontsize=9, loc='best')
fig.suptitle('SACLag on SafetyPointGoal1-v0, 3 seeds, 3M steps — the frozen-basis cost critic '
             '(sep_costonly) vs a plain twin-MLP baseline\n'
             'thin lines = individual seeds; thick = seed mean; policy panels trailing MA25',
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.2)
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_3m_curves.{ext}', dpi=150)
print('wrote figs/sr_3m_curves.{png,pdf}')
