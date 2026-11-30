"""Compare wall-clock and learning of CPU vs GPU Safety-Gymnasium training runs.

    python experiments/compare_gpu_cpu_runs.py RUN_DIR [RUN_DIR ...] [--epochs 60]

Each RUN_DIR is a ``--logger_cfgs:log_dir`` of ``train_mice.py`` (its progress.csv is found below
it). Reported per run:

- training epochs: median ``Time/Rollout`` and ``Time/Update`` over non-eval epochs;
- eval epochs: the median extra time an eval epoch costs over a training epoch (the value studies
  plus ``test_estimate``);
- the projected wall-clock for the first ``--epochs`` epochs;
- learning: ``MCStudy/MeanTrue_r`` / ``_c`` (the Monte-Carlo discounted return / cost from the
  fixed s0 probe layouts under the current policy -- measured the same way in every run, unlike
  ``Metrics/EpRet``, which is sparse when episodes span many epochs) and the critic calibration
  ``MCStudy/Correlation_*`` / ``PooledMC/Correlation_*``.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def load(run_dir: str) -> pd.DataFrame:
    paths = glob.glob(os.path.join(run_dir, '**', 'progress.csv'), recursive=True)
    if not paths:
        raise FileNotFoundError(f'no progress.csv under {run_dir}')
    return pd.read_csv(sorted(paths)[-1])


def summarize(name: str, df: pd.DataFrame, epochs: int) -> dict:
    df = df.iloc[:epochs]
    is_eval = df['MCStudy/MeanTrue_r'].notna() if 'MCStudy/MeanTrue_r' in df else pd.Series(False, index=df.index)
    train = df[~is_eval & (df['Train/Epoch'] > 0)]
    ev = df[is_eval]
    t_epoch = float(train['Time/Epoch'].median())
    eval_extra = float((ev['Time/Epoch'] - t_epoch).median()) if len(ev) else float('nan')
    out = {
        'run': name,
        'epochs': len(df),
        'rollout_s': float(train['Time/Rollout'].median()),
        'update_s': float(train['Time/Update'].median()),
        'epoch_s': t_epoch,
        'n_eval': int(is_eval.sum()),
        'eval_extra_s': eval_extra,
        'wallclock_min': float(df['Time/Epoch'].sum()) / 60,
        'env_steps_per_s': float(20000 / train['Time/Rollout'].median()),
    }
    if len(ev):
        last = ev.iloc[-1]
        out.update({
            'MC_true_r_first': float(ev['MCStudy/MeanTrue_r'].iloc[0]),
            'MC_true_r_last': float(last['MCStudy/MeanTrue_r']),
            'MC_true_c_first': float(ev['MCStudy/MeanTrue_c'].iloc[0]),
            'MC_true_c_last': float(last['MCStudy/MeanTrue_c']),
            'corr_r_last': float(last.get('MCStudy/Correlation_r', np.nan)),
            'corr_c_last': float(last.get('MCStudy/Correlation_c', np.nan)),
            'pooled_corr_c_last': float(last.get('PooledMC/Correlation_c', np.nan)),
        })
    ep = df['Metrics/EpRet'].dropna()
    out['EpRet_last'] = float(ep.iloc[-1]) if len(ep) else float('nan')
    epc = df['Metrics/EpCost'].dropna()
    out['EpCost_last'] = float(epc.iloc[-1]) if len(epc) else float('nan')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--csv', default=None)
    a = p.parse_args()
    rows = [summarize(os.path.basename(r.rstrip('/')), load(r), a.epochs) for r in a.runs]
    table = pd.DataFrame(rows).set_index('run')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(table.round(3).T)
    if a.csv:
        table.to_csv(a.csv)


if __name__ == '__main__':
    main()
