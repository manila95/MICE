"""Return-vs-cost frontier for the SR ablation (round one + round two).

EpRet alone cannot rank these arms: the cost limit is 10 and the Lagrange multiplier is
capped at 0.5, so an arm that violates the constraint is not paying for the return it earns.
`base` sits at EpCost ~23 -- more than twice the limit -- so its higher return is not a
comparison point, and the real question is which arm earns the most return *inside* the
feasible band.

Colour encodes only three categorical slots, because this is an all-pairs scatter and the
documented palette caps all-pairs at three (past that no ordering clears the CVD floors).
The round-one arms are therefore one neutral family, and identity is carried by the direct
label on every marker -- never by colour alone. That also discharges the contrast WARN the
palette validator raises for the orange and aqua slots on a white surface.
"""
from __future__ import annotations
import csv, glob, os, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#8a8a8a'

# (label, root, colour, marker, family)
#   builds-on  = keeps the learned phi (phi_objective: reward) and changes how it is USED
#   replaces   = swaps the learned phi for a fixed basis; a win here means the learned phi
#                never contributed anything, which is a different claim from "the fix worked"
ARMS = [
    ('base',             RUNS + '/sr_vs_base/base',   GREY,   'o', 'reference'),
    ('sr',               RUNS + '/sr_vs_base/sr',     GREY,   's', 'reference'),
    ('phi_reward',       RUNS + '/sr_fix/phi_reward', GREY,   '^', 'reference'),
    ('best (cost_only)', RUNS + '/sr_fix/best',       GREY,   'v', 'reference'),
    ('kappa_cost',       RUNS + '/sr_fix/kappa_cost', BLUE,   'o', 'builds-on'),
    ('phi_freeze',       RUNS + '/sr_fix/phi_freeze', ORANGE, 'o', 'builds-on'),
    ('frozen_sep',       RUNS + '/sr_fix/frozen_sep', AQUA,   'D', 'replaces'),
    ('rff_tuned',        RUNS + '/sr_fix/rff_tuned',  AQUA,   'P', 'replaces'),
]
LIMIT, MA, TEXT, MUTED = 10.0, 25, '#1a1a1a', '#6b6b6b'


def tail(rows, key, n):
    out = []
    for r in rows[max(0, n - MA):n]:
        v = r.get(key)
        if v not in (None, '', 'nan', 'None'):
            try:
                out.append(float(v))
            except ValueError:
                pass
    return statistics.mean(out) if out else float('nan')


fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=200)
ax.axvspan(-3, LIMIT, color=AQUA, alpha=0.07, zorder=0)
ax.axvline(LIMIT, color=MUTED, ls='--', lw=1.2, zorder=1)

rows_out = []
for name, root, colour, marker, family in ARMS:
    pts, horizon = [], 0
    for p in sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv'))):
        rows = list(csv.DictReader(open(p)))
        n = min(len(rows), 500)
        horizon = max(horizon, n)
        pts.append((tail(rows, 'Metrics/EpCost', n), tail(rows, 'Metrics/EpRet', n)))
    if not pts:
        continue
    xs, ys = zip(*pts)
    ax.scatter(xs, ys, s=30, color=colour, alpha=0.42, marker=marker,
               edgecolors='white', linewidths=1.0, zorder=3)
    mx, my = statistics.mean(xs), statistics.mean(ys)
    ax.scatter([mx], [my], s=165, color=colour, marker=marker,
               edgecolors='white', linewidths=2.0, zorder=4)
    tag = name if horizon >= 500 else f'{name} ({horizon}ep)'
    ax.annotate(tag, (mx, my), textcoords='offset points', xytext=(12, 7),
                fontsize=9.5, color=TEXT, fontweight='medium', zorder=5)
    rows_out.append((name, mx, my, sum(x < LIMIT for x in xs), len(xs), horizon))

ax.set_xlabel('episodic cost   (lower is safer)', fontsize=10, color=TEXT)
ax.set_ylabel('episodic return   (higher is better)', fontsize=10, color=TEXT)
ax.set_title('Among arms that actually satisfy the constraint, kappa_cost earns the most return\n'
             f'SafetyPointGoal1-v0, SACLag, 3 seeds, trailing MA{MA}; shaded band = EpCost < {LIMIT:.0f}',
             fontsize=11.5, color=TEXT, loc='left', pad=12)
ax.grid(alpha=0.18, lw=0.6)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=9)

ax.legend(handles=[
    Line2D([], [], color=GREY, marker='o', ls='', ms=8, label='reference (round one)'),
    Line2D([], [], color=BLUE, marker='o', ls='', ms=8, label='builds on learned phi'),
    Line2D([], [], color=AQUA, marker='D', ls='', ms=8, label='replaces phi with fixed basis'),
], loc='upper right', frameon=False, fontsize=9, labelcolor=TEXT)

fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(f'/home/kaustubh/projects/calibration_rl/MICE/figs/sr_fix_frontier.{ext}',
                bbox_inches='tight', facecolor='white')

print(f'{"arm":<18} {"EpCost":>8} {"EpRet":>8} {"feasible":>10} {"horizon":>8}')
for name, mx, my, feas, n, h in rows_out:
    print(f'{name:<18} {mx:8.2f} {my:8.2f} {feas:>7}/{n} {h:8}')
