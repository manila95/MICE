# Pin every BLAS/OpenMP backend to one thread BEFORE python starts. train_cfgs.torch_threads=1
# constrains only torch's own intra-op pool; numpy here is built against openblas64, which reads
# OPENBLAS_NUM_THREADS -- a variable the first launch of this arm never set, so the processes came
# up with ~21 threads apiece. That matters most for this arm: the td_ridge hot path is a float64
# CPU factorization solved once per update, and at sr_dim=256 that is a 256x256 solve, where an
# OpenMP parallel region per call costs more than it buys even for a single run.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
cat $R/jobs_dim256.txt | xargs -P 6 -L 1 bash -c '
  arm=$0; seed=$1
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python '"$R"'/run_dim256.py $arm $seed 1000000 > '"$R"'/${arm}_s${seed}.log 2>&1
'
echo ALL_DIM256_FINISHED
