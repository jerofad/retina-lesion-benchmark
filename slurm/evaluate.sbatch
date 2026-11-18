#!/bin/bash
# =============================================================================
# Run scripts/evaluate_runs.py on a GPU for the runs in $LB_OUT: evaluate finished runs on a test set that
# arrived after training, or upgrade their results to the current metric version (--upgrade-metric).
# Every argument goes to evaluate_runs.py. Split the work over several jobs with --runs, e.g.:
#
#   source slurm/env.sh
#   for model in unet fpn segformer_mitb2; do
#     sbatch --job-name="eval_$model" --output="$LB_LOGS/%x_%j.out" slurm/evaluate.sbatch \
#         --dataset idrid ddr fgadr diaretdb1 --splits test --upgrade-metric --runs "${model}__*"
#   done
# =============================================================================
#SBATCH --partition=l40s
#SBATCH --account=l40sfree
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

# The batch script runs from a copy in the SLURM spool, so find the repository through the environment
# exported at submission (env.sh sets LB_REPO) or the submission directory.
REPO="${LB_REPO:-$SLURM_SUBMIT_DIR}"
source "$REPO/slurm/env.sh"
cd "$LB_REPO"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))

echo "=== evaluate_runs $* | job ${SLURM_JOB_ID:-local} on $(hostname) | $(date -Iseconds)"
echo "    out=$LB_OUT workers=$WORKERS git $(git -C "$LB_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')" \
     "$(git -C "$LB_REPO" status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo '(uncommitted changes)')"
status=0
python scripts/evaluate_runs.py "$LB_OUT" --num-workers "$WORKERS" "$@" || status=$?
echo "=== finished (exit $status) | $(date -Iseconds)"
exit $status
