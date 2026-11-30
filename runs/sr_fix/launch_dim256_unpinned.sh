# Let BLAS thread freely. Measured on THIS arm, same ~15-job load, 3 seeds:
#   OMP/MKL=1, OPENBLAS unset      0.0080 epoch/s  (16.4 h)
#   OMP/MKL/OPENBLAS all pinned 1  0.0032 epoch/s  (43.5 h)   <- 0.40x, 2.5x SLOWER
# At sr_dim=256 the td_ridge read-out solve is a 256x256 float64 factorization per update,
# which is large enough that multi-threaded BLAS is doing real work; clamping it to one
# thread removes genuine parallel speedup. (The same pinning cost the [64,64] arms only
# 0.73x, consistent with their solve being 16x smaller.) Nothing is exported here on
# purpose -- train_cfgs.torch_threads=1 still bounds torch's own intra-op pool.
R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
cat $R/jobs_dim256.txt | xargs -P 6 -L 1 bash -c '
  arm=$0; seed=$1
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python '"$R"'/run_dim256.py $arm $seed 1000000 > '"$R"'/${arm}_s${seed}.log 2>&1
'
echo ALL_DIM256_FINISHED
