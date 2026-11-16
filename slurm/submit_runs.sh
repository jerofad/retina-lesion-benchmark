#!/usr/bin/env bash
# =============================================================================
# Submit the runs of a run list (TSV) as individual SLURM jobs, keeping the queue under the QoS limit.
#
#   bash slurm/submit_runs.sh runs/benchmark.tsv --dry-run      # show what would be submitted
#   bash slurm/submit_runs.sh runs/benchmark.tsv                 # submit once, up to --cap jobs
#   sbatch slurm/feeder.sbatch runs/benchmark.tsv                # keep submitting until all are done
#
# Options:
#   --cap N            max jobs of this user in the GPU QoS (pending + running); default 50. The
#                      l40sfree QoS allows 60 submitted jobs per user, so keep a margin for others.
#   --max-attempts N   submissions per run before giving up on it; default 3 (each retry resumes
#                      from last.pt, so a run that hit the time limit simply continues)
#   --watch            repeat every --interval seconds (default 600) until no run is left to submit
#   --dry-run          print the sbatch commands, submit nothing
#
# A run is skipped when $LB_OUT/<run>/DONE exists or a job with its name is queued or running.
# Submissions are recorded in $LB_OUT/.submissions/<run> (one "time job_id" line per attempt).
# Run-list columns (tab-separated, with header): run_name config dataset seed time
# =============================================================================
set -uo pipefail

LB_NO_ACTIVATE=1 source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

RUNLIST="" CAP=50 MAX_ATTEMPTS=3 WATCH=0 INTERVAL=600 DRY_RUN=0
while (( $# )); do
  case "$1" in
    --cap) CAP="$2"; shift ;;
    --max-attempts) MAX_ATTEMPTS="$2"; shift ;;
    --watch) WATCH=1 ;;
    --interval) INTERVAL="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) RUNLIST="$1" ;;
  esac
  shift
done
[[ -f "$RUNLIST" ]] || { echo "usage: $0 RUNLIST.tsv [options]  (see --help)" >&2; exit 2; }
RUNLIST="$(realpath "$RUNLIST")"
SUBMISSIONS="$LB_OUT/.submissions"
mkdir -p "$LB_OUT" "$LB_LOGS" "$SUBMISSIONS"

log() { echo "[$(date '+%F %T')] $*"; }

# sbatch without the SLURM_* variables of the job this script may itself run in (the feeder job, or an
# interactive session): some of them would leak into the new job's settings.
clean_sbatch() {
  local unset_args=() var
  for var in $(compgen -e | grep '^SLURM_'); do unset_args+=(-u "$var"); done
  env "${unset_args[@]}" sbatch "$@"
}

submit_pass() {
  local queued gpu_jobs
  queued="$(squeue --me -h -o '%j' 2>/dev/null)" || { log "squeue failed; skipping this pass"; return 2; }
  gpu_jobs="$(squeue --me -h -q "$LB_GPU_QOS" -o '%i' 2>/dev/null | wc -l)"
  local n_done=0 n_queued=0 n_submitted=0 n_waiting=0 n_failed=0
  local run_name config dataset seed time attempts job
  while IFS=$'\t' read -r run_name config dataset seed time; do
    [[ -z "$run_name" || "$run_name" == run_name || "$run_name" == \#* ]] && continue
    if [[ -f "$LB_OUT/$run_name/DONE" ]]; then
      n_done=$((n_done + 1)); continue
    fi
    if grep -qxF "$run_name" <<< "$queued"; then
      n_queued=$((n_queued + 1)); continue
    fi
    attempts=0
    [[ -f "$SUBMISSIONS/$run_name" ]] && attempts=$(wc -l < "$SUBMISSIONS/$run_name")
    if (( attempts >= MAX_ATTEMPTS )); then
      n_failed=$((n_failed + 1))
      log "GAVE UP on $run_name after $attempts submissions; see $LB_LOGS/${run_name}_*.out"
      continue
    fi
    if (( gpu_jobs >= CAP )); then
      n_waiting=$((n_waiting + 1)); continue
    fi
    local cmd=(--job-name="$run_name" --time="$time" --output="$LB_LOGS/%x_%j.out"
               --partition="$LB_GPU_PARTITION" --account="$LB_GPU_ACCOUNT"
               "$LB_REPO/slurm/train.sbatch" "$config" "$dataset" "$seed")
    if (( DRY_RUN )); then
      echo "sbatch ${cmd[*]}"
      n_submitted=$((n_submitted + 1)); gpu_jobs=$((gpu_jobs + 1)); continue
    fi
    if job="$(cd "$LB_REPO" && clean_sbatch --parsable "${cmd[@]}")"; then
      echo "$(date -Iseconds) $job" >> "$SUBMISSIONS/$run_name"
      log "submitted $run_name (attempt $((attempts + 1)), job $job, time $time)"
      n_submitted=$((n_submitted + 1)); gpu_jobs=$((gpu_jobs + 1))
    else
      log "sbatch failed for $run_name; will retry next pass"
      n_waiting=$((n_waiting + 1))
    fi
  done < "$RUNLIST"
  log "done $n_done | queued/running $n_queued | submitted now $n_submitted | waiting for a slot $n_waiting | gave up $n_failed"
  # Exit status 1 while runs are still waiting to be submitted or are in the queue.
  (( n_waiting + n_queued + n_submitted > 0 )) && return 1
  return 0
}

while true; do
  submit_pass
  status=$?
  if (( ! WATCH || DRY_RUN )); then break; fi
  if (( status == 0 )); then log "every run is finished or given up; feeder exits"; break; fi
  sleep "$INTERVAL"
done
