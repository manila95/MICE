# Dockerfile for running MICE experiments against a bind-mounted source tree.
#
# The image carries *only* third-party dependencies. The MICE checkout itself is never COPYed in
# -- it is bind-mounted at run time and put on PYTHONPATH, so edits on the host take effect in the
# container with no rebuild. That also sidesteps the shadowing problem the conda setup has, where
# the sibling `calibration_rl/omnisafe` checkout is pip-installed editable and wins over
# `MICE/omnisafe` for a bare `import omnisafe`. Nothing named `omnisafe` is installed here, so the
# mount is the only candidate.
#
# Build (context is this directory; it needs no files from the repo):
#   docker build -t mice:cpu MICE/docker
#
# Run: see docker/run.sh, or
#   docker run --rm -it \
#     -v /home/kaustubh/projects/calibration_rl/MICE:/workspace/MICE \
#     -w /workspace/MICE mice:cpu \
#     python experiments/train_mice.py --help
#
# Python 3.10 and the pins below mirror the `omnisafe` conda env, which is the configuration
# currently known to run MICE. safety-gymnasium 1.0.0 pins gymnasium==0.28.1 /
# gymnasium-robotics==1.2.2 / mujoco==2.3.3 itself, which is what makes those versions correct
# rather than arbitrary: gymnasium >= 1.0 removed `wrappers.compatibility` and `wrappers.autoreset`,
# both of which safety_gymnasium imports at module scope.
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Headless MuJoCo: render through OSMesa, since there is no display in the container.
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa

# libosmesa6 / libgl1 / libglew are MuJoCo's software-rendering path; patchelf is needed when
# mujoco builds its extension; build-essential covers any sdist that has no wheel for 3.10.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libosmesa6-dev \
        libgl1 \
        libglx-mesa0 \
        libglew-dev \
        libglfw3 \
        libxrandr2 libxinerama1 libxcursor1 libxi6 \
        patchelf \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch by default: it is ~10x smaller than the CUDA wheels and matches the CPU-threaded
# setup these experiments are being profiled on. For GPU, rebuild with
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
# and run with `--gpus all` (the nvidia runtime is already registered on this host).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install --index-url "${TORCH_INDEX_URL}" torch

# safety-gymnasium first and alone, so its hard pins (gymnasium/mujoco/pygame) resolve without
# being fought over by anything below.
RUN python -m pip install "safety-gymnasium==1.0.0"

# numpy is held below 2.0 deliberately: gymnasium 0.28.1 and mujoco 2.3.3 predate the numpy 2 ABI
# break, and this is the version the working conda env runs.
RUN python -m pip install \
        "numpy==1.23.5" \
        "scipy>=1.10" \
        "pyyaml>=6.0" \
        "typing-extensions>=4.0.0" \
        "tensorboard>=2.8.0" \
        "wandb>=0.13.0" \
        "matplotlib>=3.7.1" \
        "seaborn>=0.12.2" \
        "pandas>=1.5.3" \
        "moviepy>=1.0.0" \
        "imageio>=2.27.0" \
        "pillow" \
        "typer[all]>=0.7.0" \
        "rich" \
        "tqdm" \
        "requests" \
        "joblib" \
        "gdown>=4.6.0" \
        "xmltodict>=0.13.0" \
        "pytorch-lightning" \
        "gpytorch" \
        "cvxopt" \
        "pytest"

# Run as the host user so anything written into the bind mount (runs/, wandb/, logs) stays owned by
# them instead of by root. Override at build time with --build-arg UID=... --build-arg GID=...
ARG UID=1007
ARG GID=1007
RUN groupadd -g "${GID}" mice 2>/dev/null || true && \
    useradd -m -u "${UID}" -g "${GID}" -s /bin/bash mice 2>/dev/null || true

# MICE is mounted here at run time; nothing is baked in.
ENV PYTHONPATH=/workspace/MICE
WORKDIR /workspace/MICE
USER ${UID}:${GID}

CMD ["python", "experiments/train_mice.py", "--help"]
