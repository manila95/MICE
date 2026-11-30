#!/bin/bash
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
pkill -f "launch_phi" 2>/dev/null
pkill -f "run_phi.py" 2>/dev/null
sleep 5
echo "mine alive (want 0): $(pgrep -cf run_phi.py)"
nohup bash $R/launch_phi_unpinned.sh > $R/launch_phi.log 2>&1 &
echo relaunched-unpinned
