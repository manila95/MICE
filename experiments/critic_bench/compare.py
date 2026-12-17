"""Compare critics that were replayed on the same recorded run.

    python experiments/critic_bench/compare.py RECORDING name=REPLAY_DIR [name=REPLAY_DIR ...]
        [--stream c] [--after 0.5] [--boot 2000] [--csv out.csv]

RECORDING is the log dir of the ``bench_record`` run (the one holding ``bench/``); each
REPLAY_DIR is the log dir of a ``bench_replay_from`` run (the one holding ``bench_pred/``).
``online`` is always included: the recording run's own critic, scored on the same pairs.

Every variant is scored on the same (s, a) pairs against the same Monte-Carlo reference, so the
comparison is paired: differences are bootstrapped over pairs, resampling the same pairs for
both variants. Statistics are computed within each evaluation step and then averaged over the
steps after ``--after`` (a fraction of the recording's length), so a drift in the level of the
reference between steps is not counted as agreement.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from omnisafe.utils.critic_bench import GROUPS, _pearson, _slope  # noqa: E402

METRICS = ('corr', 'gain', 'mse', 'bias')


def _stat(pred, ref, metric):
    if metric == 'corr':
        return _pearson(pred, ref)
    if metric == 'gain':
        return _slope(pred, ref)
    if metric == 'mse':
        return float(((pred - ref) ** 2).mean())
    return float((pred - ref).mean())


def load(recording: str, variants: dict[str, str], stream: str, after: float):
    bench = os.path.join(recording, 'bench') if os.path.isdir(os.path.join(recording, 'bench')) else recording
    files = sorted(glob.glob(os.path.join(bench, 'eval', 'step_*.pt')))
    if not files:
        raise SystemExit(f'no evaluation files under {bench}/eval')
    last = int(os.path.basename(files[-1])[5:-3])
    steps = []
    for f in files:
        step = int(os.path.basename(f)[5:-3])
        if step <= after * last:
            continue
        ev = torch.load(f, map_location='cpu', weights_only=False)
        preds = {'online': ev[f'online_pred_{stream}'].numpy().astype(np.float64)}
        pair_preds = {}
        ap = ev.get('action_pairs')
        if ap is not None:
            pair_preds['online'] = ap[f'online_pred_{stream}'].numpy().astype(np.float64)
        for name, d in variants.items():
            p = os.path.join(d, 'bench_pred', os.path.basename(f))
            if not os.path.exists(p):
                raise SystemExit(f'{name}: missing {p}')
            pr = torch.load(p, map_location='cpu', weights_only=False)
            preds[name] = pr[f'pred_{stream}'].numpy().astype(np.float64)
            if ap is not None:
                pair_preds[name] = pr[f'pair_pred_{stream}'].numpy().astype(np.float64)
        entry = {
            'step': step, 'group': ev['group'].numpy(),
            'ref': ev[f'ret_{stream}'].numpy().astype(np.float64).mean(1), 'preds': preds,
        }
        if ap is not None:
            ret = ap[f'ret_{stream}'].numpy().astype(np.float64)
            entry['pair_ref'] = ret[:, 1].mean(1) - ret[:, 0].mean(1)
            entry['pair_preds'] = {k: v[:, 1] - v[:, 0] for k, v in pair_preds.items()}
        steps.append(entry)
    return steps


def table(steps, names, group, metric, boot, rng):
    """Mean over steps of the within-step statistic, with a paired bootstrap against names[0]."""
    def per_step(e):
        if group == 'action_pairs':
            if 'pair_ref' not in e:
                return None
            return e['pair_ref'], {n: e['pair_preds'][n] for n in names}
        m = np.ones(len(e['ref']), bool) if group == 'all' else e['group'] == GROUPS.index(group)
        return e['ref'][m], {n: e['preds'][n][m] for n in names}

    data = [d for d in (per_step(e) for e in steps) if d is not None and len(d[0]) >= 3]
    if not data:
        return None
    point = {n: float(np.nanmean([_stat(p[n], ref, metric) for ref, p in data])) for n in names}
    draws = {n: np.empty(boot) for n in names}
    for b in range(boot):
        vals = {n: [] for n in names}
        for ref, p in data:
            idx = rng.integers(0, len(ref), len(ref))
            for n in names:
                vals[n].append(_stat(p[n][idx], ref[idx], metric))
        for n in names:
            draws[n][b] = np.nanmean(vals[n])
    rows = []
    for n in names:
        lo, hi = np.nanpercentile(draws[n], [2.5, 97.5])
        diff = draws[n] - draws[names[0]]
        dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
        rows.append((n, point[n], lo, hi, point[n] - point[names[0]], dlo, dhi))
    return rows, sum(len(ref) for ref, _ in data), len(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording')
    ap.add_argument('variants', nargs='*', help='name=replay_log_dir')
    ap.add_argument('--stream', default='c', choices=['c', 'r'])
    ap.add_argument('--after', type=float, default=0.5)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    variants = dict(v.split('=', 1) for v in args.variants)
    steps = load(args.recording, variants, args.stream, args.after)
    names = ['online', *variants]
    rng = np.random.default_rng(0)
    out = ['group,metric,variant,value,ci_lo,ci_hi,diff_vs_online,diff_lo,diff_hi,pairs,eval_steps']
    print(f"stream={args.stream}  eval steps used: {[e['step'] for e in steps]}")
    for group in (*GROUPS, 'all', 'action_pairs'):
        for metric in METRICS:
            if group == 'action_pairs' and metric in ('mse', 'bias'):
                continue
            res = table(steps, names, group, metric, args.boot, rng)
            if res is None:
                continue
            rows, n_pairs, n_steps = res
            print(f'\n{group} / {metric}   ({n_pairs} pairs over {n_steps} eval steps)')
            for n, v, lo, hi, d, dlo, dhi in rows:
                flag = '' if n == names[0] else ('  *' if (dlo > 0 or dhi < 0) else '')
                print(f'  {n:<24} {v:>10.4f}  [{lo:>9.4f}, {hi:>9.4f}]   '
                      f'diff {d:>+9.4f}  [{dlo:>+9.4f}, {dhi:>+9.4f}]{flag}')
                out.append(f'{group},{metric},{n},{v},{lo},{hi},{d},{dlo},{dhi},{n_pairs},{n_steps}')
    if args.csv:
        with open(args.csv, 'w', encoding='utf-8') as f:
            f.write('\n'.join(out) + '\n')
        print(f'\nwrote {args.csv}')


if __name__ == '__main__':
    main()
