"""Critic scoring on the GPU env vs the CPU env: Pearson, Spearman, estimation error, MAE.

All four are recomputed from the per-probe arrays in mc_eval_data/*.pkl rather than read off
progress.csv, because only Pearson and the estimation error are logged -- and because computing
all four from one source guarantees they describe the same evaluations.

Definitions, matching omnisafe's where one exists:
  Pearson / Spearman  corr(pred, mc_mean) over the 17 probes of ONE evaluation. Pearson is the
                      logged MCStudy/Correlation_*; Spearman is the rank version, which on the
                      cost stream is the more honest summary because most probes sit at or near
                      zero cost-to-go and Pearson is then driven by a couple of large values.
  EstimationError     mean(mc_mean - pred): SIGNED, so it shows bias direction. >0 = critic
                      under-predicts. This is omnisafe's definition, not |error|.
  MAE                 mean(|pred - mc_mean|): magnitude of error regardless of sign, which a
                      signed mean can hide when over- and under-predictions cancel.

A correlation over 17 probes needs |r| > 0.482 to clear p=0.05, so that band is drawn.
"""
from __future__ import annotations
import glob, os, pickle, statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
CPU, GPU = '#257de0', '#f47230'
ARMS = [('CPU Safety-Gymnasium', RUNS + '/sr_vs_base/base3m', CPU),
        ('GPU Safety-Gymnasium', RUNS + '/gpu_base', GPU)]
SPE, NULL_BAND, NBINS = 2000, 0.482, 14


def collect(root):
    """-> {stream: {metric: [(Msteps, value), ...]}} pooled over seeds."""
    out = {s: {k: [] for k in ('pearson', 'spearman', 'err', 'mae')} for s in ('r', 'c')}
    for d in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*'))):
        for f in sorted(glob.glob(os.path.join(d, 'mc_eval_data', 'epoch_*.pkl'))):
            ep = int(os.path.basename(f).split('_')[1].split('.')[0])
            with open(f, 'rb') as fh:
                raw = pickle.load(fh)['mc_study'].get('raw')
            if not raw:
                continue
            x = (ep + 1) * SPE / 1e6
            for s in ('r', 'c'):
                pred = np.asarray(raw[s]['pred'], float)
                true = np.asarray(raw[s]['mc_mean'], float)
                if pred.size < 3:
                    continue
                out[s]['err'].append((x, float(np.mean(true - pred))))
                out[s]['mae'].append((x, float(np.mean(np.abs(pred - true)))))
                # A correlation is undefined when either side is constant; skip rather than
                # letting nan propagate into the bin mean.
                if pred.std() > 0 and true.std() > 0:
                    out[s]['pearson'].append((x, float(stats.pearsonr(pred, true)[0])))
                    out[s]['spearman'].append((x, float(stats.spearmanr(pred, true)[0])))
    return out


def binned(pairs, hi):
    if not pairs:
        return [], []
    xs = np.array([p[0] for p in pairs]); ys = np.array([p[1] for p in pairs])
    edges = np.linspace(0, hi, NBINS + 1)
    idx = np.digitize(xs, edges)
    bx, by = [], []
    for i in range(1, NBINS + 1):
        m = idx == i
        if m.any():
            bx.append(xs[m].mean()); by.append(ys[m].mean())
    return bx, by


data = {label: collect(root) for label, root, _ in ARMS}
hi = max((p[0] for d in data.values() for s in d.values() for v in s.values() for p in v),
         default=3.0)

COLS = [('pearson', 'Pearson correlation'), ('spearman', 'Spearman correlation'),
        ('err', 'Estimation error  (MC $-$ pred, signed)'), ('mae', 'MAE  $|$pred $-$ MC$|$')]
fig, ax = plt.subplots(2, 4, figsize=(19, 8.2))
for row, (stream, sname) in enumerate((('r', 'REWARD critic'), ('c', 'COST critic'))):
    for col, (metric, title) in enumerate(COLS):
        a = ax[row, col]
        for label, root, c in ARMS:
            bx, by = binned(data[label][stream][metric], hi)
            if bx:
                a.plot(bx, by, color=c, lw=2, marker='o', ms=4.5, label=label.split()[0])
        if metric in ('pearson', 'spearman'):
            a.axhspan(-NULL_BAND, NULL_BAND, color='#8a8a8a', alpha=0.13, lw=0)
            a.axhline(0, color='#8a8a8a', lw=1)
            a.set_ylim(-1.02, 1.02)
        if metric == 'err':
            a.axhline(0, color='#8a8a8a', ls='--', lw=1.5)
        a.set_title(f'{sname}\n{title}', fontsize=10)
        a.set_xlabel('env steps (M)')
        a.grid(alpha=0.25, lw=0.6)
        a.spines[['top', 'right']].set_visible(False)
        a.legend(frameon=False, fontsize=9)
ax[0, 0].text(0.03, 0.0, ' grey band: |r| < 0.482, indistinguishable\n from zero at p=0.05 with 17 probes',
              fontsize=7.5, color='#555', va='center', transform=ax[0, 0].get_yaxis_transform())
fig.suptitle('Value-evaluation quality, GPU vs CPU Safety-Gymnasium — SACLag on SafetyPointGoal1-v0, 3M steps\n'
             'each point averages the per-evaluation statistic over 17 probes and all available seeds, '
             'binned over env steps; 10 MC repeats per probe',
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.6, w_pad=1.6)
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_gpu_vs_cpu_valueeval.{ext}', dpi=150)
print('wrote figs/sr_gpu_vs_cpu_valueeval.{png,pdf}')
