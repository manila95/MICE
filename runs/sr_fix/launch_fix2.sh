#!/usr/bin/env bash
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
P=/home/kaustubh/anaconda3/envs/omnisafe/bin/python
cd "$R"
run_one() {
  arm=$1; seed=$2
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python \
    /home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/run_fix2.py \
    "$arm" "$seed" 1000000 \
    > /home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix/${arm}_s${seed}.log 2>&1
}
export -f run_one
xargs -a jobs_fix2.txt -P 9 -L1 bash -c 'run_one "$@"' _
echo "ALL_FIX2_ARMS_FINISHED"
date
