#!/bin/bash
# =============================================================================
# Long-running, CPU-only job that keeps submitting the runs of a run list until all of them are
# finished (or given up after --max-attempts). Needed because a run list can be larger than the
# 60-jobs-per-user limit of the GPU QoS. It uses one CPU on the CPU partition and almost no memory.
#
#   source slurm/env.sh
#   sbatch --output="$LB_LOGS/feeder_%j.out" slurm/feeder.sbatch runs/benchmark.tsv [--cap 50]
#
# Stop it with scancel; already submitted jobs keep running. Re-submitting it is safe.
# =============================================================================
#SBATCH --job-name=lesionbench-feeder
#SBATCH --partition=ada
#SBATCH --account=maths
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=14-00:00:00
#SBATCH --output=slurm-feeder-%j.out

set -uo pipefail
REPO="${LB_REPO:-$SLURM_SUBMIT_DIR}"
exec bash "$REPO/slurm/submit_runs.sh" "$@" --watch
