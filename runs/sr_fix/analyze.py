"""Trailing-MA25 summary of the SR ablation arms, per seed and aggregated.

Two aggregation conventions, deliberately kept apart:

* Dense per-epoch columns (EpRet, EpCost, the Misc/* SR diagnostics, the critic losses)
  get a TRAILING mean over the last 25 epochs -- never centred, which would distort the
  endpoint we actually care about.
* The MCStudy/* calibration columns are evaluated only ~18 times in a 500-epoch run, so a
  "last 25 rows" window would catch almost nothing. They are aggregated over the last 5
  VALID evaluations and over all valid evaluations, and both are printed, because the
  choice of window moves these numbers a lot (base Correlation_r: 0.39 last / 0.60 last-5
  / 0.38 all-valid).

Seed spread is reported as POPULATION sd, matching how the base/sr reference numbers for
this experiment were computed (base 1.76, sr 9.44 on EpRet).
"""
import csv, glob, statistics

DENSE = [
    ('Metrics/EpRet', 'EpRet'), ('Metrics/EpCost', 'EpCost'),
    ('Misc/PhiEffRank', 'PhiRank'),
    ('Misc/RidgeResidualReward', 'Resid_r'), ('Misc/RidgeResidualCost', 'Resid_c'),
    ('Misc/GramCond', 'GramCond'),
    ('Loss/Loss_reward_critic', 'LossQr'),
]
SPARSE = [('MCStudy/Correlation_r', 'Corr_r'), ('MCStudy/Correlation_c', 'Corr_c')]
WIN = 25
NAN = float('nan')


def vals(rows, key):
    if not rows or key not in rows[0]:
        return []
    out = []
    for r in rows:
        v = r.get(key)
        if v in (None, '', 'nan', 'NaN'):
            continue
        try:
            f = float(v)
        except ValueError:
            continue
        if f == f:
            out.append(f)
    return out


def trailing(rows, key, win=WIN):
    v = vals(rows, key)
    return statistics.mean(v[-win:]) if v else NAN


def mean_of(xs):
    g = [x for x in xs if x == x]
    return statistics.mean(g) if g else NAN


def psd_of(xs):
    g = [x for x in xs if x == x]
    return statistics.pstdev(g) if len(g) > 1 else NAN


def report(label, pattern):
    runs = {}
    for p in sorted(glob.glob(pattern)):
        rows = list(csv.DictReader(open(p)))
        if rows:
            runs[p.split('seed-')[1][:3]] = rows
    if not runs:
        print('%s: NO RUNS FOUND\n  %s\n' % (label, pattern))
        return

    cols = DENSE + [(k, s) for k, s in SPARSE] + [(k, s + '~all') for k, s in SPARSE]
    print('%-12s %5s %6s' % ('arm', 'seed', 'n') + ''.join(' %10s' % s for _, s in cols))
    agg = {s: [] for _, s in cols}
    for sd, rows in sorted(runs.items()):
        line = '%-12s %5s %6d' % (label, sd, len(rows))
        for key, short in DENSE:
            v = trailing(rows, key)
            agg[short].append(v)
            line += ' %10.4g' % v
        for key, short in SPARSE:
            v = vals(rows, key)
            a = statistics.mean(v[-5:]) if v else NAN
            b = statistics.mean(v) if v else NAN
            agg[short].append(a)
            agg[short + '~all'].append(b)
        for key, short in SPARSE:
            line += ' %10.4g' % agg[short][-1]
        for key, short in SPARSE:
            line += ' %10.4g' % agg[short + '~all'][-1]
        print(line)
    for tag, fn in [('MEAN', mean_of), ('SD(pop)', psd_of)]:
        print('%-12s %5s %6s' % (label, tag, '')
              + ''.join(' %10.4g' % fn(agg[s]) for _, s in cols))
    print()


if __name__ == '__main__':
    B = '/home/kaustubh/projects/calibration_rl/MICE/runs'
    for label, pat in [
        ('base', B + '/sr_vs_base/base/SACLag*/seed-*/progress.csv'),
        ('sr', B + '/sr_vs_base/sr/SACLag*/seed-*/progress.csv'),
        ('dim256', B + '/sr_fix/dim256/SACLag*/seed-*/progress.csv'),
        ('dim256_phi', B + '/sr_fix/dim256_phi/SACLag*/seed-*/progress.csv'),
    ]:
        report(label, pat)
