# Shared settings for every script in slurm/. Source it, do not execute it:
#
#   source slurm/env.sh              # paths + activate the conda env
#   LB_NO_ACTIVATE=1 source slurm/env.sh   # paths only (used by setup_env.sh before the env exists)
#
# Every path can be overridden from the environment before sourcing, e.g.
#   LB_ROOT=/scratch/$USER/other-folder sbatch slurm/train.sbatch ...

# Folder holding the data, the pretrained weights and all outputs (outside the git repository).
export LB_ROOT="${LB_ROOT:-/scratch/$USER/Retina-Lesion-Segmentation}"
# The git repository (code, configs, committed manifests). Jobs run from here.
export LB_REPO="${LB_REPO:-$HOME/retina-lesion-benchmark}"

export LB_DATA="${LB_DATA:-$LB_ROOT/raw}"            # one sub-folder per dataset (docs/DATASETS.md)
export LB_WEIGHTS="${LB_WEIGHTS:-$LB_ROOT/weights}"  # retfound/, medsam/, flair/
export LB_OUT="${LB_OUT:-$LB_ROOT/outputs/benchmark}" # one folder per run
export LB_LOGS="${LB_LOGS:-$LB_ROOT/outputs/slurm_logs}"

export LB_ENV="${LB_ENV:-lesionbench}"
export CONDA_BASE="${CONDA_BASE:-/opt/exp_soft/miniconda3-py3.12}"

# SLURM accounts on the UCT HPC: GPU jobs run under l40sfree, the CPU-only feeder under maths.
export LB_GPU_PARTITION="${LB_GPU_PARTITION:-l40s}"
export LB_GPU_ACCOUNT="${LB_GPU_ACCOUNT:-l40sfree}"
export LB_GPU_QOS="${LB_GPU_QOS:-l40sfree}"   # jobs counted against the feeder's --cap
# l40sfree per-user association limits: 25 submitted / 16 running jobs, 2 days wall time per job.
export LB_CPU_PARTITION="${LB_CPU_PARTITION:-ada}"
export LB_CPU_ACCOUNT="${LB_CPU_ACCOUNT:-maths}"

# DataLoader workers decode images with OpenCV; one thread each avoids oversubscribing the CPUs.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

if [[ "${LB_NO_ACTIVATE:-0}" != "1" ]]; then
  # conda's activation scripts read unset variables, so relax `set -u` (if the caller uses it) meanwhile.
  case $- in *u*) _lb_nounset=1; set +u ;; *) _lb_nounset=0 ;; esac
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$LB_ENV"
  (( _lb_nounset )) && set -u
  unset _lb_nounset
fi
