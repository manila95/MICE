R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
PY=/home/kaustubh/anaconda3/envs/omnisafe/bin/python
while read arm seed; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $R/run_dim256.py $arm $seed 1000000 \
    > $R/${arm}_s${seed}.log 2>&1 &
done < $R/jobs_dim256.txt
wait
echo ALL_DIM256_FINISHED
