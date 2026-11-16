#!/bin/bash
# =============================================================================
# One benchmark run: train CONFIG on DATASET with SEED, then evaluate the best checkpoint on every
# test set that is on disk. The run is named <config stem>__<dataset>__s<seed> and written to
# $LB_OUT/<run name>/. Re-submitting the same run resumes it (or does nothing once it is DONE).
#
# Normally submitted by slurm/submit_runs.sh (which sets --job-name, --time and --output); such a job
# runs one more submission pass when it ends, which keeps the queue filled. By hand:
#
#   source slurm/env.sh
#   sbatch --job-name=unet__idrid__s0 --output="$LB_LOGS/%x_%j.out" --time=04:00:00 \
#       slurm/train.sbatch configs/benchmark/unet.yaml idrid 0 [extra KEY=VALUE overrides ...]
# =============================================================================
#SBATCH --partition=l40s
#SBATCH --account=l40sfree
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

if (( $# < 3 )); then
  echo "usage: sbatch slurm/train.sbatch CONFIG DATASET SEED [KEY=VALUE ...]" >&2
  exit 2
fi
CONFIG="$1"; DATASET="$2"; SEED="$3"; shift 3

# The batch script runs from a copy in the SLURM spool, so find the repository through the environment
# exported at submission (env.sh sets LB_REPO) or the submission directory.
REPO="${LB_REPO:-$SLURM_SUBMIT_DIR}"
source "$REPO/slurm/env.sh"
cd "$LB_REPO"

RUN="$(basename "$CONFIG" .yaml)__${DATASET}__s${SEED}"
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))
mkdir -p "$LB_OUT"
# ImageNet weights come from the cache warmed by slurm/setup_env.sh: dozens of jobs starting together would
# otherwise all query the Hugging Face Hub (rate-limited without a token). Set HF_HUB_OFFLINE=0 to allow it.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "=== $RUN | job ${SLURM_JOB_ID:-local} on $(hostname) | $(date -Iseconds)"
echo "    config=$CONFIG dataset=$DATASET seed=$SEED workers=$WORKERS out=$LB_OUT/$RUN"
echo "    git $(git -C "$LB_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')" \
     "$(git -C "$LB_REPO" status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo '(uncommitted changes)')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Never let two jobs write the same run folder: if an older job with this run name is queued or
# running (e.g. a duplicate submission), leave the run to it.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  older="$(squeue --me -h -n "$RUN" -o '%i' 2>/dev/null | awk -v me="$SLURM_JOB_ID" '$1 < me' | head -1)"
  if [[ -n "$older" ]]; then
    echo "=== job $older already handles $RUN; exiting without training" >&2
    exit 0
  fi
fi

status=0
python scripts/train.py "$CONFIG" --resume auto --eval-available-only --set \
    run_name="$RUN" seed="$SEED" "data.train=[$DATASET]" "data.val=[$DATASET]" \
    output_dir="$LB_OUT" data.num_workers="$WORKERS" "$@" || status=$?

if [[ -f "$LB_OUT/$RUN/DONE" ]]; then
  echo "=== $RUN finished | $(date -Iseconds)"
else
  echo "=== $RUN NOT finished (exit $status) | $(date -Iseconds); resubmitting resumes from last.pt" >&2
  [[ $status -eq 0 ]] && status=1
fi

# Self-feeding queue: one submission pass for the run list this job came from, ignoring this job
# itself, so its slot goes to the next run (or, if this run failed, it is resubmitted and resumes).
if [[ -n "${LB_RUNLIST:-}" && -f "${LB_RUNLIST:-}" ]]; then
  bash "$LB_REPO/slurm/submit_runs.sh" "$LB_RUNLIST" --cap "${LB_CAP:-20}" \
       --max-attempts "${LB_MAX_ATTEMPTS:-3}" --ignore-job "${SLURM_JOB_ID:-none}" \
    || true
fi
exit $status
