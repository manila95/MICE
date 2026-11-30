#!/bin/bash
# 3M-step runs. Two new hybrid arms plus a base reference AT THE SAME HORIZON.
#
# The reference matters: every existing arm stopped at 1M, and the claim at stake is "beats
# base". Comparing a 3M arm against a 1M base would attribute the horizon to the method --
# exactly what report.py's common-horizon truncation exists to prevent. The 3M runs can still be
# compared to the 1M ablation at the 1M mark; base3m is what makes the 1M-3M stretch meaningful.
#
# base3m goes to a NEW arm directory: runs/sr_vs_base/base already holds the 1M seeds and mixing
# horizons inside one directory would silently corrupt every common-horizon calculation.
set -u
PY=/home/kaustubh/anaconda3/envs/omnisafe/bin/python
R=/home/kaustubh/projects/calibration_rl/MICE/runs
STEPS=3000000

for s in 0 1 2; do
  nohup $PY $R/sr_fix/run_fix2.py sep_costonly   $s $STEPS > $R/sr_fix/sep_costonly_s${s}.log   2>&1 &
  nohup $PY $R/sr_fix/run_fix2.py sep_costonly_k $s $STEPS > $R/sr_fix/sep_costonly_k_s${s}.log 2>&1 &
  nohup $PY $R/sr_vs_base/run.py  base3m         $s $STEPS > $R/sr_fix/base3m_s${s}.log          2>&1 &
done
sleep 20
echo "launched $(pgrep -fc 'run_fix2.py sep_costonly|run.py base3m') processes"
date
