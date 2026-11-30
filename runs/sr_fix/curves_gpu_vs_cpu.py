"""GPU Safety-Gymnasium vs the CPU env, same SACLag config -- learning and wall clock.

Re-runnable: it plots whatever is on disk and states the seed count, so it can be regenerated
when the in-flight seeds finish.

Honest-comparison notes, both of which are drawn on the figure rather than left to a caption:

* LEARNING panels use every seed. Where an arm has fewer seeds at a given x (a run still going),
  the mean is over the seeds that exist there and the panel is shaded past that point.
* WALL CLOCK is NOT taken from these runs. base3m ran 9-way concurrent at torch_threads=1, and
  two of the three GPU seeds share one card; both are contention artifacts, not device facts.
  The speed panel uses the controlled idle single-run benchmarks instead (CPU default config,
  and the GPU seed that had a card to itself), which is the only like-for-like measurement here.
"""
from __future__ import annotations
import csv, glob, os, statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
CPU, GPU = '#257de0', '#f47230'
ARMS = [('CPU Safety-Gymnasium (base3m)', RUNS + '/sr_vs_base/base3m', CPU),
        ('GPU Safety-Gymnasium (mujoco_warp)', RUNS + '/gpu_base', GPU)]
SPE = 2000
W = 25

# Controlled single-run measurements (idle box, one run at a time). See module docstring.
BENCH = {'CPU': {'train_ep': 2.80, 'study': 81.3}, 'GPU': {'train_ep': 2.04, 'study': 6.2}}
N_STUDIES = 38


def seeds_of(root, key):
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv'))):
        rows = list(csv.DictReader(open(f)))
        v = np.array([float(r[key]) for r in rows])
        out.append(np.array([v[max(0, i - W):i + 1].mean() for i in range(len(v))]))
    return out


def ragged_mean(curves):
    """Mean over the seeds that EXIST at each index, plus that count, so a still-running seed
    neither truncates the others nor silently changes what the thick line averages."""
    n = max(len(c) for c in curves)
    m, k = np.full(n, np.nan), np.zeros(n, int)
    for i in range(n):
        vals = [c[i] for c in curves if i < len(c)]
        if vals:
            m[i], k[i] = statistics.mean(vals), len(vals)
    return m, k


fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.4))
PANELS = [('Metrics/EpRet', ax[0, 0], 'Episode return'),
          ('Metrics/EpCost', ax[0, 1], 'Episode cost'),
          ('Metrics/LagrangeMultiplier', ax[0, 2], r'Lagrange multiplier $\lambda$')]
for label, root, col in ARMS:
    for key, a, _t in PANELS:
        cur = seeds_of(root, key)
        if not cur:
            continue
        for c in cur:
            a.plot(np.arange(len(c)) * SPE / 1e6, c, color=col, lw=0.7, alpha=0.28)
        m, k = ragged_mean(cur)
        x = np.arange(len(m)) * SPE / 1e6
        # Say exactly how many seeds the thick line averages, and where that changes: a run
        # still in flight otherwise shows up as a confident-looking mean over ONE seed.
        drop = np.where(k < max(k))[0]
        if len(drop):
            lab = f'{label} ({max(k)} seeds to {x[drop[0]]:.1f}M, then {k[-1]})'
            a.axvspan(x[drop[0]], x[-1], color=col, alpha=0.07, lw=0)
        else:
            lab = f'{label} ({max(k)} seeds)'
        a.plot(x, m, color=col, lw=2, label=lab)
for key, a, t in PANELS:
    a.set_title(t)
    a.grid(alpha=0.25, lw=0.6)
    a.spines[['top', 'right']].set_visible(False)
    a.set_xlabel('env steps (M)')
    a.legend(frameon=False, fontsize=8, loc='best')
ax[0, 1].axhline(10, color='#8a8a8a', ls='--', lw=1.5)
ax[0, 1].text(0.02, 10, ' cost limit', color='#8a8a8a', va='bottom', fontsize=9)
ax[0, 1].set_yscale('log')
ax[0, 2].axhline(0.5, color='#8a8a8a', ls='--', lw=1.5)
ax[0, 2].text(0.02, 0.5, ' cap', color='#8a8a8a', va='bottom', fontsize=9)

# --- wall clock, from the controlled benchmarks -------------------------------------------
a = ax[1, 0]
parts = ['training\n(1500 epochs)', 'MC value study\n(38 studies)']
cpu_h = [1500 * BENCH['CPU']['train_ep'] / 3600, N_STUDIES * BENCH['CPU']['study'] / 3600]
gpu_h = [1500 * BENCH['GPU']['train_ep'] / 3600, N_STUDIES * BENCH['GPU']['study'] / 3600]
y = np.arange(2)
a.barh(y + 0.18, cpu_h, 0.34, color=CPU, label=f'CPU ({sum(cpu_h):.2f} h total)')
a.barh(y - 0.18, gpu_h, 0.34, color=GPU, label=f'GPU ({sum(gpu_h):.2f} h total)')
for yy, v in zip(y + 0.18, cpu_h):
    a.text(v + 0.02, yy, f'{v:.2f} h', va='center', fontsize=9, color='#333')
for yy, v in zip(y - 0.18, gpu_h):
    a.text(v + 0.02, yy, f'{v:.2f} h', va='center', fontsize=9, color='#333')
a.set_yticks(y); a.set_yticklabels(parts)
a.set_xlabel('hours for a 3M-step run')
a.set_xlim(0, max(cpu_h) * 1.25)
a.set_title('Wall clock, one run on an idle box\n(NOT from the runs above — see note)')
a.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
a.grid(alpha=0.25, lw=0.6, axis='x')
a.spines[['top', 'right']].set_visible(False)

# --- per-study cost measured IN these runs -------------------------------------------------
a = ax[1, 1]
for label, root, col in ARMS:
    per = []
    for f in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv'))):
        rows = list(csv.DictReader(open(f)))
        ev = [float(r['Time/Evaluate']) for r in rows]
        hits = [v for v in ev if v > 1.0]
        if hits:
            per.append(statistics.median(hits))
    if per:
        a.bar(label.split()[0], statistics.median(per), color=col, width=0.5)
        a.text(label.split()[0], statistics.median(per), f'  {statistics.median(per):.0f}s',
               ha='center', va='bottom', fontsize=10)
a.set_ylabel('seconds per MC value study')
a.set_title('Cost of ONE value study, as measured in these runs\n'
            '(both contended — CPU 9-way, GPU 2 seeds sharing a card)')
a.grid(alpha=0.25, lw=0.6, axis='y')
a.spines[['top', 'right']].set_visible(False)

# --- what the critic says ------------------------------------------------------------------
a = ax[1, 2]
for label, root, col in ARMS:
    xs, ys = [], []
    for f in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv'))):
        for r in csv.DictReader(open(f)):
            v = r.get('MCStudy/MeanTrue_c', '')
            if v not in ('', None) and v == v and v.lower() != 'nan':
                xs.append(float(r['Train/Epoch']) * SPE / 1e6)
                ys.append(float(v))
    if xs:
        o = np.argsort(xs)
        xs, ys = np.array(xs)[o], np.array(ys)[o]
        b = np.linspace(0, max(xs), 16)
        idx = np.digitize(xs, b)
        bx = [xs[idx == i].mean() for i in range(1, len(b)) if (idx == i).any()]
        by = [ys[idx == i].mean() for i in range(1, len(b)) if (idx == i).any()]
        a.plot(bx, by, color=col, lw=2, marker='o', ms=5, label=label.split()[0])
a.set_title('MC reference: true discounted cost-to-go at the probes\n'
            '(the quantity the cost critic is scored against)')
a.set_xlabel('env steps (M)')
a.grid(alpha=0.25, lw=0.6)
a.spines[['top', 'right']].set_visible(False)
a.legend(frameon=False, fontsize=9)

fig.suptitle('SACLag on SafetyPointGoal1-v0, 3M steps — batched GPU Safety-Gymnasium vs the CPU env, '
             'identical config (cost_limit 10, venv 5, update_cycle 2, repeats 10)\n'
             'thin = seeds, thick = seed mean; shaded = fewer seeds there (runs still in flight)',
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.4)
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_gpu_vs_cpu.{ext}', dpi=150)
print('wrote figs/sr_gpu_vs_cpu.{png,pdf}')
