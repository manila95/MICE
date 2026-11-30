#!/usr/bin/env bash
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
cd "$R"
run_one() {
  arm=$1; seed=$2
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python "$R/run_fix2.py" "$arm" "$seed" 1000000 \
    > "$R/${arm}_s${seed}.log" 2>&1
}
export -f run_one; export R
xargs -a jobs_freeze.txt -P 3 -L1 bash -c 'run_one "$@"' _
echo "PHI_FREEZE_ARMS_FINISHED"; date
