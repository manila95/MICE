#!/usr/bin/env bash
# Run a MICE command inside an Apptainer/Singularity image with this checkout bind-mounted.
# The Apptainer counterpart of run.sh -- same interface, same working directory inside.
#
#   docker/run_sif.sh python experiments/run_metadrive_eval.py
#   SIF=docker/mice_cpu.sif docker/run_sif.sh python experiments/train_mice.py --algo CPO ...
#
# Env knobs:
#   SIF=docker/mice_gpu.sif         image to run
#   THREADS=4                       cap CPU threads
#   GPUS=all                        pass through GPUs (--nv; needs a CUDA-built image)
#
# mice_gpu.sif (the mujoco_warp image) REQUIRES GPUS: warp reaches the driver through the host's
# libcuda.so.1, which only --nv binds in. Without it every kernel launch fails at init.
#
#   GPUS=all SIF=docker/mice_gpu.sif docker/run_sif.sh \
#       python experiments/train_mice.py --algo SACLag --env-id SafetyPointGoal1-v0 \
#           --gpu-env true --total-steps 3000000 --device cuda:0
#
# Outputs (runs/, wandb/) land on the host through the bind mount, owned by you -- Apptainer
# runs as the invoking user, so there is no UID juggling to do.
set -euo pipefail

# MICE_DIR overrides which checkout is mounted. Needed because the branch matters: only
# saclag_base carries both the off-policy GPU dispatch and env_cfgs.class_name. Defaults to
# the checkout this script lives in.
MICE_DIR="${MICE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SIF="${SIF:-${MICE_DIR}/docker/mice_metadrive.sif}"
[[ "${SIF}" = /* ]] || SIF="${MICE_DIR}/${SIF}"

# --cleanenv: the host environment does not leak in, so a run behaves the same from any shell.
# PYTHONNOUSERSITE: without it, pip --user packages in the host home (which Apptainer binds by
# default, unlike Docker) shadow the image's own site-packages -- the usual way an Apptainer run
# silently diverges from the Docker one it was built from.
args=(--cleanenv --pwd /workspace/MICE
      --bind "${MICE_DIR}:/workspace/MICE"
      --env PYTHONNOUSERSITE=1
      --env "WANDB_MODE=${WANDB_MODE:-offline}")

[[ -n "${WANDB_API_KEY:-}" ]] && args+=(--env "WANDB_API_KEY=${WANDB_API_KEY}")
[[ -n "${THREADS:-}" ]] && args+=(--env "OMP_NUM_THREADS=${THREADS}" --env "MKL_NUM_THREADS=${THREADS}")
[[ -n "${GPUS:-}" ]] && args+=(--nv)

# warp JIT-compiles its kernels on first use (~7s for the navigation set) and caches them by
# content hash. Keep that cache on the host, outside the repo: a cluster job gets a fresh /tmp, so
# an in-image cache path would recompile on every single job.
WARP_CACHE="${WARP_CACHE:-${HOME}/.cache/mice-warp}"
mkdir -p "${WARP_CACHE}"
args+=(--bind "${WARP_CACHE}:/tmp/warp_cache" --env WARP_CACHE_PATH=/tmp/warp_cache)

exec apptainer exec "${args[@]}" "${SIF}" "$@"
