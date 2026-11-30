R=/home/kaustubh/projects/calibration_rl/MICE/runs/sr_fix
PY=/home/kaustubh/anaconda3/envs/omnisafe/bin/python
cat $R/jobs_phi.txt | xargs -P 9 -L 1 bash -c '
  arm=$0; seed=$1
  /home/kaustubh/anaconda3/envs/omnisafe/bin/python '"$R"'/run_phi.py $arm $seed 1000000 > '"$R"'/${arm}_s${seed}.log 2>&1
'
echo ALL_PHI_ARMS_FINISHED
