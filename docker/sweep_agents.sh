#!/usr/bin/env bash
#SBATCH --job-name=mice-sweep
#SBATCH --account=def-lpaull
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#
# N wandb sweep agents sharing one GPU. N is a parameter, and it sizes the allocation.
#
#   ./docker/sweep_agents.sh <entity/project/sweep-id> [n_agents]      # submits itself
#   AGENTS=8 ./docker/sweep_agents.sh <sweep-id>
#   DRY_RUN=1 ./docker/sweep_agents.sh <sweep-id> 12                   # print, do not submit
#
# Each agent pulls trials from the sweep controller one after another on its own until the sweep
# is exhausted or --time runs out; that sequencing is wandb's job, not this script's. AGENTS is
# therefore the only knob that changes what gets run: it is how many trials proceed in PARALLEL,
# and it is what the allocation is sized from. Set COUNT only to bound an agent to a fixed number
# of trials so it exits cleanly instead of being killed mid-trial at the wall (a killed trial is
# recorded crashed and its compute is lost) -- by default agents are unbounded.
#
# Run it from a login node and it computes --cpus-per-task / --mem from n_agents and re-submits
# itself with sbatch; sbatch CLI options override the #SBATCH directives above, which cannot
# themselves depend on a variable (they are parsed before any of this runs). Under SLURM it
# launches the agents instead. There is deliberately no --cpus-per-task or --mem directive above:
# leaving them out means a direct `sbatch sweep_agents.sh ...` cannot silently use a stale default.
#
# The per-agent figures below are measured on SafetyPointGoal1-v0 with --gpu-env true, not
# estimated. See AGENT_* constants for what each one is and why.
set -uo pipefail

# --- measured per-agent cost ------------------------------------------------------------------
# CPU: 1.02 cores, and identical at torch_threads 16 / 4 / 2 -- the run is GPU-bound with a
#   single-threaded Python side issuing kernels, so extra threads buy nothing. Round to 1.
AGENT_CPUS=1
# HOST MEM: 3.2 GB at 20k steps, rising ~0.5 GB as the replay buffer fills toward its
#   size: 1000000 cap. 4 GB per agent is that plus margin. THIS is the binding constraint: an
#   OOM kill at hour 3 of a 3M-step trial loses the trial and wandb records it as crashed.
#   SR (td_ridge) + the on-policy value study (SACLag default): 16 agents peaked at 87.7 GiB
#   (Slurm MaxRSS) at 100k steps -- ~5.5 GB per agent before the replay buffer fills
#   (runs/stack16_sr/). The old 4 GB (72 GB for 16) would OOM; 7 GB per agent leaves ~1 GB per
#   agent for buffer growth. Memory up to ~370 GB per H100 does not raise the billing.
AGENT_MEM_GB=7
# GPU MEM: 3.2 GB per PROCESS, almost all fixed CUDA context. The MC value study adds only
#   18 MiB at 170 worlds (repeats 10) and 140 MiB at 816 (repeats 48) -- about 0.19 MiB per
#   world -- so evaluation is not what sizes this, and raising mc_value_study_repeats is free.
#   With SR + the on-policy study (2000 worlds): 16 agents peaked at 60.7 GiB -> 3.8 per agent.
AGENT_GPU_GB=3.8
# Fixed overhead for the wandb service processes, apptainer, and page cache.
OVERHEAD_CPUS=3
OVERHEAD_MEM_GB=8
GPU_TOTAL_GB=80          # H100 on rorqual; lower this if you target a smaller card

SWEEP="${1:?usage: sweep_agents.sh <entity/project/sweep-id> [n_agents]}"
AGENTS="${2:-${AGENTS:-5}}"
COUNT="${COUNT:-}"       # optional cap on trials per agent; empty = unbounded (wandb's default)

[[ "${AGENTS}" =~ ^[0-9]+$ && "${AGENTS}" -ge 1 ]] || { echo "n_agents must be a positive integer, got '${AGENTS}'" >&2; exit 2; }

REQ_CPUS=$(( AGENTS * AGENT_CPUS + OVERHEAD_CPUS ))
REQ_MEM=$(( AGENTS * AGENT_MEM_GB + OVERHEAD_MEM_GB ))
REQ_GPU=$(awk -v n="${AGENTS}" -v g="${AGENT_GPU_GB}" 'BEGIN{printf "%.1f", n*g}')


export WANDB_MODE=online
#wandb login 7643119a72d175de7cb1183948b69392d8d9d3e9
export WANDB_API_KEY="7643119a72d175de7cb1183948b69392d8d9d3e9"
# ------------------------------------------------------------------ submit side (login node)
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "agents ${AGENTS}${COUNT:+ x ${COUNT} trials} -> --cpus-per-task=${REQ_CPUS} --mem=${REQ_MEM}G"
    echo "projected GPU memory: ${REQ_GPU} GB of ${GPU_TOTAL_GB} GB"
    if awk -v r="${REQ_GPU}" -v t="${GPU_TOTAL_GB}" 'BEGIN{exit !(r > 0.9*t)}'; then
        echo "refusing: ${AGENTS} agents need ~${REQ_GPU} GB of GPU memory, over 90% of ${GPU_TOTAL_GB} GB." >&2
        echo "GPU memory is per-process CUDA context, so it does not amortise -- use fewer agents." >&2
        exit 2
    fi
    : "${WANDB_API_KEY:?export WANDB_API_KEY before submitting (do not hardcode it in a tracked file)}"
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "[dry run] sbatch --cpus-per-task=${REQ_CPUS} --mem=${REQ_MEM}G $0 ${SWEEP} ${AGENTS}"
        exit 0
    fi
    # --export=ALL carries WANDB_API_KEY and COUNT into the job without writing them to disk.
    exec sbatch --cpus-per-task="${REQ_CPUS}" --mem="${REQ_MEM}G" \
         --export=ALL,AGENTS="${AGENTS}",COUNT="${COUNT}" \
         "$0" "${SWEEP}" "${AGENTS}"
fi

# ------------------------------------------------------------------ job side (compute node)
# Separate loads: Lmod aborts the WHOLE `module load a b` if one name is unknown, so a missing
# httpproxy (it does not exist on fir/nibi, whose compute nodes have direct internet) used to
# leave apptainer unloaded too. httpproxy is only needed on narval/rorqual.
module load apptainer || { echo "could not load apptainer" >&2; exit 1; }
module load httpproxy 2>/dev/null || true
F=/home/kauman9/projects/def-lpaull/kauman9/
#F=/home/kauman9/links/projects/def-lpaull/kauman9
MICE=$F/calibration_rl/MICE
SIF=$F/containers/mice_gpu.sif

# The image ships wandb 0.31.2, which defaults to CoreWeave's api.forge.coreweave.com and cannot
# authenticate a wandb.ai key -- "Failed to verify credentials". The older CPU image has 0.28.2,
# which is why this only appears with the GPU image. Pin the classic backend explicitly.
export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB__SERVICE_WAIT=300
export WANDB_INIT_TIMEOUT=300


echo "node $(hostname) | sweep ${SWEEP} | ${AGENTS} agents${COUNT:+, capped at ${COUNT} trials each}"
echo "allocated: ${SLURM_CPUS_PER_TASK:-?} cpus, ${SLURM_MEM_PER_NODE:-?} MB"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# CUDA MPS: without it the agents' CUDA contexts TIME-SLICE the GPU -- only one process's kernels
# run at a time -- and these runs launch many tiny kernels that each fill a sliver of an H100.
# Measured on SafetyPointGoal1-v0 --gpu-env true, 40k steps, run.sh config (runs/stackbench/):
#   8 runs/GPU  no MPS: 21.2 s/epoch each (6.4x slower than alone),  60 runs/GPU-day
#   8 runs/GPU  MPS:     5.0 s/epoch each (1.45x slower than alone), 245 runs/GPU-day
# The daemon is per-job and user-level; the clients find it through CUDA_MPS_PIPE_DIRECTORY,
# which is bound into each container below. USE_MPS=0 turns it off.
if [[ "${USE_MPS:-1}" == 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_pipe_${SLURM_JOB_ID}"
    export CUDA_MPS_LOG_DIRECTORY="/tmp/mps_log_${SLURM_JOB_ID}"
    mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
    nvidia-cuda-mps-control -d || { echo "could not start the MPS daemon" >&2; exit 1; }
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
    MPS_BIND=(-B "${CUDA_MPS_PIPE_DIRECTORY}" -B "${CUDA_MPS_LOG_DIRECTORY}")
    MPS_ENV=(CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY}")
    echo "CUDA MPS on (pipe ${CUDA_MPS_PIPE_DIRECTORY})"
else
    MPS_BIND=(); MPS_ENV=()
    echo "CUDA MPS off"
fi

pids=()
for i in $(seq 1 "${AGENTS}"); do
    # Separate WANDB_DIR and cache per agent: concurrent agents sharing one cache directory race
    # on artifact staging. Node-local /tmp, not the Lustre project filesystem -- wandb writes many
    # small files and Lustre handles that badly.
    AGENT_TMP="/tmp/wandb_agent_${i}"
    mkdir -p "${AGENT_TMP}/cache"

    # --nv is mandatory: it binds the host libcuda.so.1. Without it torch raises
    # "Found no NVIDIA driver on your system" on a GPU node exactly as on a login node.
    apptainer exec --nv \
        -B /etc/pki:/etc/pki \
        -B "${MICE}":/MICE \
        -B "${AGENT_TMP}":/wandb \
        "${MPS_BIND[@]}" \
        "${SIF}" env \
            "${MPS_ENV[@]}" \
            PYTHONPATH=/MICE:/MICE/envs/safety_gymnasium_gpu \
            WANDB_DIR=/wandb WANDB_CACHE_DIR=/wandb/cache WANDB_BASE_URL="${WANDB_BASE_URL}" \
            WANDB_API_KEY="${WANDB_API_KEY}" WANDB_MODE="${WANDB_MODE}" \
            WANDB__SERVICE_WAIT="${WANDB__SERVICE_WAIT}" \
            OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            wandb agent ${COUNT:+--count "${COUNT}"} "${SWEEP}" \
        >"agent_${i}.log" 2>&1 &
    pids+=($!)
    # Stagger the starts: N agents hitting the sweep controller and compiling warp kernels in the
    # same instant is the one moment this is CPU-bound.
    sleep 20
done

fail=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "agent $((i + 1)) exited non-zero -- see agent_$((i + 1)).log"; fail=1; }
done
echo "all agents done (fail=${fail})"
exit "${fail}"

