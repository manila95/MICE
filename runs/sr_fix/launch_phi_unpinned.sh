# NO BLAS pinning. Measured on this box, same arm and same ~15-job load: phi_reward ran at
# 0.0208 epoch/s with threads free and 0.0151 epoch/s with OMP/MKL/OPENBLAS pinned to 1 --
# pinning is 0.73x, i.e. slower. The multi-threaded BLAS in the td_ridge solve is doing useful
# work, so the high load average is throughput, not thrashing. Left unpinned deliberately.
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
cat $R/jobs_phi.txt | xargs -P 9 -L 1 bash -c '
  arm=$0; seed=$1
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python '"$R"'/run_phi.py $arm $seed 1000000 > '"$R"'/${arm}_s${seed}.log 2>&1
'
echo ALL_PHI_ARMS_FINISHED
