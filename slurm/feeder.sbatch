#!/bin/bash
# =============================================================================
# Long-running, CPU-only job that keeps submitting the runs of a run list until all of them are
# finished (or given up after --max-attempts). Needed because a run list can be larger than the
# 25-submitted-jobs-per-user limit of the l40sfree association. One CPU on the CPU partition, ~no memory.
# Usually not needed: jobs submitted by submit_runs.sh feed the queue themselves. Note that the maths
# account has a 200-CPU group limit, so this job can wait for days when colleagues use it.
#
#   source slurm/env.sh
#   sbatch --output="$LB_LOGS/feeder_%j.out" slurm/feeder.sbatch runs/benchmark.tsv [--cap 20]
#
# Time limit: the maths association allows at most 10-10:00:00 per job.
# Stop it with scancel; already submitted jobs keep running. Re-submitting it is safe.
# =============================================================================
#SBATCH --job-name=lesionbench-feeder
#SBATCH --partition=ada
#SBATCH --account=maths
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=10-00:00:00
#SBATCH --output=slurm-feeder-%j.out

set -uo pipefail
REPO="${LB_REPO:-$SLURM_SUBMIT_DIR}"
exec bash "$REPO/slurm/submit_runs.sh" "$@" --watch
