# Training environment on a Slurm cluster with Apptainer (written for IU Quartz).
#   export LEGO=/path/to/a/large/project/folder; source run/hpc/env.sh
# Everything lives under $LEGO: the repo ($LEGO/repo), data, the container, runs, logs and ALL caches, so no
# tool writes into a (usually small) home directory.
: "${LEGO:?set LEGO to the project folder first}"
export LEGO

# --- modules (Quartz / Lmod) ---
module load apptainer/1.3.6 2>/dev/null

# --- caches ---
export XDG_CACHE_HOME=$LEGO/cache/xdg
export HF_HOME=$LEGO/cache/hf
export HF_LEROBOT_HOME=$LEGO/data/lerobot
export HF_HUB_DISABLE_TELEMETRY=1
export PIP_CACHE_DIR=$LEGO/cache/pip
export UV_CACHE_DIR=$LEGO/cache/uv
export UV_PYTHON_INSTALL_DIR=$LEGO/cache/uv_python
export TORCH_HOME=$LEGO/cache/torch
export TRITON_CACHE_DIR=$LEGO/cache/triton
export CUDA_CACHE_PATH=$LEGO/cache/cuda
export MPLCONFIGDIR=$LEGO/cache/mpl
export CONDA_PKGS_DIRS=$LEGO/cache/conda_pkgs
export TMPDIR=$LEGO/tmp

# --- Weights & Biases: offline on compute nodes, `wandb sync` later from the login node ---
export WANDB_MODE=offline
export WANDB_DIR=$LEGO/runs/wandb
export WANDB_CACHE_DIR=$LEGO/cache/wandb
export WANDB_CONFIG_DIR=$LEGO/cache/wandb-config
export WANDB_DATA_DIR=$LEGO/cache/wandb-data

# --- Apptainer ---
export APPTAINER_CACHEDIR=$LEGO/cache/apptainer
export APPTAINER_TMPDIR=$LEGO/tmp
# Never export APPTAINER_BIND globally (it breaks `apptainer build`); pass --bind at run time.
unset APPTAINER_BIND
export APPTAINER_RUN_BINDS="$LEGO:$LEGO"
export LEROBOT_SIF=$LEGO/containers/lerobot.sif
# Pass the same cache locations into the container (APPTAINERENV_ wins over the image's own %environment).
for v in LEGO XDG_CACHE_HOME HF_HOME HF_LEROBOT_HOME HF_HUB_DISABLE_TELEMETRY PIP_CACHE_DIR TORCH_HOME TRITON_CACHE_DIR \
         CUDA_CACHE_PATH MPLCONFIGDIR TMPDIR WANDB_MODE WANDB_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR WANDB_DATA_DIR; do
  export APPTAINERENV_$v="${!v}"
done

# --- Slurm: the account comes from the user (sbatch -A <account>, or SLURM_ACCOUNT) ---
mkdir -p $LEGO/tmp $LEGO/logs $LEGO/runs/wandb 2>/dev/null
