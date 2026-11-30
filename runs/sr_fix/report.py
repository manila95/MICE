"""Report the SR ablation against the base / original-sr references.

Every arm is truncated to a common epoch count before anything is computed. The reference
arms (base, sr) ran the full 1M steps; the ablation arms may be stopped earlier, and comparing
a 500-epoch mean against a 250-epoch one would attribute the difference to the method rather
than to the horizon.

Returns are reported as TRAILING moving averages. A centred window pads at the ends, which
distorts exactly the final epochs the verdict is read off.

Per-seed numbers are printed, not just means. The original base-vs-sr result's strength was
that all three sr seeds fell below all three base seeds with no overlap -- a conclusion a mean
and a standard deviation cannot express, and one three seeds can only support when they are
shown individually.
"""
from __future__ import annotations

import csv
import glob
import os
import statistics
import sys

RUNS = '/home/kaustubh/projects/calibration_rl/MICE/runs'
ARMS = [
    ('base',       RUNS + '/sr_vs_base/base'),
    ('sr',         RUNS + '/sr_vs_base/sr'),
    ('cost_only',  RUNS + '/sr_fix/cost_only'),
    ('phi_reward', RUNS + '/sr_fix/phi_reward'),
    ('best',       RUNS + '/sr_fix/best'),
    ('dim256',     RUNS + '/sr_fix/dim256'),
    ('dim256_phi', RUNS + '/sr_fix/dim256_phi'),
    # Round two. kappa_cost / phi_freeze build ON the learned-phi SR (phi_objective: reward);
    # frozen_sep / rff_tuned REPLACE the learned phi with a fixed basis, so a win for them is
    # evidence the learned phi contributed nothing, not evidence the method improved.
    ('kappa_cost', RUNS + '/sr_fix/kappa_cost'),
    ('phi_freeze', RUNS + '/sr_fix/phi_freeze'),
    ('frozen_sep', RUNS + '/sr_fix/frozen_sep'),
    ('rff_tuned',  RUNS + '/sr_fix/rff_tuned'),
    # 3M-horizon arms. base3m is the matched reference: every other arm here stopped at 1M.
    ('base3m',       RUNS + '/sr_vs_base/base3m'),
    ('sep_costonly', RUNS + '/sr_fix/sep_costonly'),
    ('sep_costonly_k', RUNS + '/sr_fix/sep_costonly_k'),
]
MA = 25
# NOTE: the printed header must stay in lockstep with this list. It did not: the table
# printed six values under headers that skipped 'GramCond', so the column labelled 'Lrc' was
# really GramCond, 'Corr_r' was really Loss_reward_critic, and 'Corr_c' was really
# Correlation_r. Headers are now generated FROM this list so they cannot drift again.
COLS = ['Misc/PhiEffRank', 'Misc/RidgeResidualReward', 'Misc/RidgeResidualCost',
        'Misc/GramCond', 'Misc/GramCondCost', 'Loss/Loss_reward_critic',
        'MCStudy/Correlation_r', 'MCStudy/Correlation_c']
HEADS = ['PhiRank', 'Resid_r', 'Resid_c', 'GramCond', 'GramC_c', 'Lrc', 'Corr_r', 'Corr_c']
assert len(HEADS) == len(COLS)
# Correlation_* is logged only ~18x per run, so a 25-epoch trailing MEAN usually catches 0-1
# entries and reports nan. Take the last few VALID entries at or before the horizon instead.
CORR = {'MCStudy/Correlation_r', 'MCStudy/Correlation_c'}


_ONLY = os.environ.get('SR_ARMS')
if _ONLY:
    _keep = _ONLY.split(',')
    ARMS = [a for a in ARMS if a[0] in _keep]


def _rows(path: str) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def _num(rows: list[dict], key: str, lo: int, hi: int) -> list[float]:
    out = []
    for row in rows[lo:hi]:
        val = row.get(key)
        if val not in (None, '', 'nan', 'None'):
            try:
                out.append(float(val))
            except ValueError:
                pass
    return out


def main() -> None:
    found = {}
    for name, root in ARMS:
        seeds = sorted(glob.glob(os.path.join(root, 'SACLag*', 'seed-*', 'progress.csv')))
        if seeds:
            found[name] = [(os.path.basename(os.path.dirname(p))[:8], _rows(p)) for p in seeds]

    if not found:
        print('no arms found yet')
        return

    # A short seed silently truncates EVERY arm, because the horizon is a global minimum. That
    # is how a 20-epoch smoke run left in an arm directory would reduce the whole comparison to
    # 20 epochs without raising anything. Warn loudly instead of quietly reporting nonsense.
    for name, seeds in found.items():
        lens = [len(r) for _, r in seeds]
        if len(lens) > 1 and min(lens) < 0.5 * max(lens):
            short = [sd for (sd, r) in seeds if len(r) == min(lens)]
            print(f'WARNING: {name} has seed(s) {short} at {min(lens)} epochs against '
                  f'{max(lens)} for the rest -- this truncates the common horizon for ALL arms. '
                  f'Is it a stray smoke run?\n')

    horizon = min(len(r) for arm in found.values() for _, r in arm)
    if len(sys.argv) > 1:
        horizon = min(horizon, int(sys.argv[1]))
    print(f'common horizon: {horizon} epochs ({horizon * 2000:,} env steps); '
          f'trailing MA{MA}\n')

    head = f'{"arm":<11} {"seed":<9} {"EpRet":>8} {"EpCost":>8} ' + ' '.join(
        f'{h:>9}' for h in HEADS)
    print(head)
    print('-' * len(head))

    summary = {}
    for name in [n for n, _ in ARMS if n in found]:
        rets, costs = [], []
        for seed, rows in found[name]:
            lo, hi = max(0, horizon - MA), horizon
            ret = statistics.mean(_num(rows, 'Metrics/EpRet', lo, hi) or [float('nan')])
            cost = statistics.mean(_num(rows, 'Metrics/EpCost', lo, hi) or [float('nan')])
            rets.append(ret)
            costs.append(cost)

            def tail(key: str) -> float:
                if key in CORR:
                    vals = _num(rows, key, 0, hi)[-5:]
                else:
                    vals = _num(rows, key, lo, hi)
                return statistics.mean(vals) if vals else float('nan')

            vals = [tail(c) for c in COLS]
            cells = ' '.join(
                (f'{v:9.5f}' if abs(v) < 1 else f'{v:9.1f}') if v == v else f'{"nan":>9}'
                for v in vals)
            print(f'{name:<11} {seed:<9} {ret:8.2f} {cost:8.2f} {cells}')
        summary[name] = (rets, costs)
        sd = statistics.stdev(rets) if len(rets) > 1 else 0.0
        print(f'{name:<11} {"MEAN":<9} {statistics.mean(rets):8.2f} '
              f'{statistics.mean(costs):8.2f}   (EpRet sd {sd:.2f}, n={len(rets)})')
        print()

    # The claim the original result rested on: do an arm's seeds separate from base's entirely?
    if 'base' in summary:
        base_rets = summary['base'][0]
        print('seed-level separation against base (no overlap = every seed on one side):')
        for name, (rets, _) in summary.items():
            if name == 'base':
                continue
            below = max(rets) < min(base_rets)
            above = min(rets) > max(base_rets)
            verdict = 'ALL BELOW base' if below else 'ALL ABOVE base' if above else 'overlaps base'
            print(f'  {name:<11} {verdict:<15} '
                  f'[{min(rets):.2f}, {max(rets):.2f}] vs base [{min(base_rets):.2f}, '
                  f'{max(base_rets):.2f}]')


if __name__ == '__main__':
    main()
