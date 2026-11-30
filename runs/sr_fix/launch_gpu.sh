#!/bin/bash
# 3 seeds, spread over the two cards so no two runs share one GPU's scheduler.
cd /home/kaustubh/projects/calibration_rl/MICE
PY=/home/kaustubh/anaconda3/envs/safety_gpu/bin/python
L=/tmp/claude-1007/-home-kaustubh-projects-calibration-rl-MICE/a2b5253f-6d7a-424f-ac92-994a1656ae02/scratchpad
STEPS=${STEPS:-3000000}
for s in 0 1 2; do
  dev=cuda:$(( s % 2 ))
  nohup $PY runs/sr_fix/run_gpu.py $s $STEPS $dev > $L/gpu_base_s$s.log 2>&1 &
  echo "launched seed $s on $dev pid $!"
done
wait
echo ALL_GPU_RUNS_DONE
