# Pin every BLAS/OpenMP backend to a single thread. train_cfgs.torch_threads=1 only constrains
# torch's own intra-op pool -- the processes still came up with 21 threads apiece, and 15
# concurrent runs on 32 cores drove the load average to 54. The td_ridge hot path is a small
# float64 CPU factorization solved once per update, so an OpenMP parallel region per call costs
# more than it buys even for a single run, and across 15 it is pure contention.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
cat $R/jobs_phi.txt | xargs -P 9 -L 1 bash -c '
  arm=$0; seed=$1
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python '"$R"'/run_phi.py $arm $seed 1000000 > '"$R"'/${arm}_s${seed}.log 2>&1
'
echo ALL_PHI_ARMS_FINISHED
