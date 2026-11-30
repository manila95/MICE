#!/usr/bin/env bash
# Run a MICE command inside the mice image with this checkout bind-mounted.
#
#   docker/run.sh python experiments/train_mice.py --algo PPOLag --env-id Simple-v0 \
#       --total-steps 400 --steps-per-epoch 200 --vector-env-nums 1 --device cpu
#   docker/run.sh bash                      # interactive shell
#
# Everything after the script name is executed inside the container, with the working directory
# set to the mounted checkout. Outputs (runs/, wandb/) land on the host through the mount and are
# owned by the invoking user, because the image runs as UID/GID 1007.
#
# Env knobs:
#   IMAGE=mice:cpu     image tag to run
#   GPUS=all           pass through GPUs (needs a CUDA-built image; see Dockerfile TORCH_INDEX_URL)
#   THREADS=4          cap CPU threads (defaults to unset, i.e. torch decides)
set -euo pipefail

MICE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-mice:cpu}"

args=(--rm -it
      -v "${MICE_DIR}:/workspace/MICE"
      -w /workspace/MICE)

# Keep the container's HOME writable and off the mount, so wandb/matplotlib caches do not litter
# the repo or collide between concurrent runs.
args+=(-v mice-home:/home/mice -e HOME=/home/mice)

[[ -n "${GPUS:-}" ]] && args+=(--gpus "${GPUS}")

if [[ -n "${THREADS:-}" ]]; then
    args+=(-e "OMP_NUM_THREADS=${THREADS}" -e "MKL_NUM_THREADS=${THREADS}")
fi

# Forward wandb credentials if the host has them, without baking them into the image. The configs
# set use_wandb: True, so with neither a key nor WANDB_MODE the run dies at logger init with
# "No API key configured" -- default to offline so a fresh container trains out of the box.
[[ -n "${WANDB_API_KEY:-}" ]] && args+=(-e "WANDB_API_KEY=${WANDB_API_KEY}")
args+=(-e "WANDB_MODE=${WANDB_MODE:-offline}")

# No TTY when not attached to one (CI, nohup, piped output).
[[ -t 0 ]] || args=("${args[@]/-it/-i}")

exec docker run "${args[@]}" "${IMAGE}" "$@"
