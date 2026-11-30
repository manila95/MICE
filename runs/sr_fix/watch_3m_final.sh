#!/bin/bash
# Fires at 500 epochs = 1,000,000 steps, the horizon every existing arm stopped at, so the
# hybrid arms can be compared against the full round-one/round-two ablation without any
# horizon confound. The runs continue to 1500 epochs (3M) afterwards.
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
TARGET=1500
while :; do
  n=0
  for a in sep_costonly sep_costonly_k base3m; do
    for s in 0 1 2; do
      c=$(grep -c 'Train/Epoch' $R/${a}_s${s}.log 2>/dev/null)
      [ "${c:-0}" -ge $TARGET ] && n=$((n+1))
    done
  done
  [ "$n" -ge 9 ] && break
  sleep 300
done
echo "=== ALL 9 3M RUNS REACHED 1500 EPOCHS (3M steps) ==="
date
for a in sep_costonly sep_costonly_k base3m; do
  for s in 0 1 2; do
    printf "%-16s s%s epochs=%s tb=%s\n" "$a" "$s" \
      "$(grep -c 'Train/Epoch' $R/${a}_s${s}.log 2>/dev/null)" \
      "$(grep -c Traceback $R/${a}_s${s}.log 2>/dev/null)"
  done
done
