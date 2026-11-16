#!/usr/bin/env bash
# =============================================================================
# Submit the runs of a run list (TSV) as individual SLURM jobs, keeping the queue under the user limit.
#
#   bash slurm/submit_runs.sh runs/benchmark.tsv --dry-run      # show what would be submitted
#   bash slurm/submit_runs.sh runs/benchmark.tsv                 # submit once, up to --cap jobs
#   nohup bash slurm/submit_runs.sh runs/benchmark.tsv --watch > "$LB_LOGS/watch.log" 2>&1 &
#
# The queue feeds itself: every job submitted from here runs one more pass of this script when it
# ends (slurm/train.sbatch), so each finished run frees its slot for the next one and a failed run
# is resubmitted (it resumes from last.pt). Only runs killed outright (e.g. at the time limit) cannot
# do that; any later pass, a --watch loop or slurm/feeder.sbatch picks them up.
#
# Options:
#   --cap N            max jobs of this user in the GPU QoS (pending + running); default 20. The
#                      l40sfree association allows 25 submitted (16 running) jobs per user, so this
#                      keeps a margin for interactive sessions.
#   --max-attempts N   submissions per run before giving up on it; default 3
#   --ignore-job ID    treat job ID as already gone (a job running its own final pass)
#   --watch            repeat every --interval seconds (default 600) until no run is left to submit
#   --dry-run          print the sbatch commands, submit nothing
#
# A run is skipped when $LB_OUT/<run>/DONE exists or a job with its name is queued or running.
# Submissions are recorded in $LB_OUT/.submissions/<run> (one "time job_id" line per attempt).
# Concurrent passes are serialised with a lock directory ($LB_OUT/.submit.lock).
# Run-list columns (tab-separated, with header): run_name config dataset seed time
# =============================================================================
set -uo pipefail

LB_NO_ACTIVATE=1 source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

RUNLIST="" CAP=20 MAX_ATTEMPTS=3 WATCH=0 INTERVAL=600 DRY_RUN=0 IGNORE_JOB=""
while (( $# )); do
  case "$1" in
    --cap) CAP="$2"; shift ;;
    --max-attempts) MAX_ATTEMPTS="$2"; shift ;;
    --ignore-job) IGNORE_JOB="$2"; shift ;;
    --watch) WATCH=1 ;;
    --interval) INTERVAL="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) RUNLIST="$1" ;;
  esac
  shift
done
[[ -f "$RUNLIST" ]] || { echo "usage: $0 RUNLIST.tsv [options]  (see --help)" >&2; exit 2; }
RUNLIST="$(realpath "$RUNLIST")"
SUBMISSIONS="$LB_OUT/.submissions"
LOCK="$LB_OUT/.submit.lock"
mkdir -p "$LB_OUT" "$LB_LOGS" "$SUBMISSIONS"

log() { echo "[$(date '+%F %T')] $*"; }

# mkdir is atomic on NFS (flock is not reliable there). A pass takes seconds, so a lock older than
# 15 minutes belongs to a process that died and is removed.
HAVE_LOCK=0
acquire_lock() {
  if mkdir "$LOCK" 2>/dev/null; then
    HAVE_LOCK=1
    echo "$(hostname) pid $$ ${SLURM_JOB_ID:-} $(date -Iseconds)" > "$LOCK/owner"
    return 0
  fi
  local age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
  if (( age > 900 )); then
    log "removing stale lock ($(cat "$LOCK/owner" 2>/dev/null))"
    rm -rf "$LOCK"
    if mkdir "$LOCK" 2>/dev/null; then HAVE_LOCK=1; return 0; fi
  fi
  return 1
}
# Only ever remove a lock this process holds.
release_lock() { if (( HAVE_LOCK )); then rm -rf "$LOCK"; HAVE_LOCK=0; fi; }

# sbatch without the SLURM_* variables of the job this script may itself run in (a GPU job running
# its final pass, the feeder, an interactive session): some of them would leak into the new job.
clean_sbatch() {
  local unset_args=() var
  for var in $(compgen -e | grep '^SLURM_'); do unset_args+=(-u "$var"); done
  env "${unset_args[@]}" sbatch "$@"
}

# Jobs submitted from here run one pass themselves when they end (slurm/train.sbatch reads these).
export LB_RUNLIST="$RUNLIST" LB_CAP="$CAP" LB_MAX_ATTEMPTS="$MAX_ATTEMPTS"

submit_pass() {
  local listing queued gpu_jobs
  listing="$(squeue --me -h -o '%i|%j|%q' 2>/dev/null)" || { log "squeue failed; skipping this pass"; return 2; }
  [[ -n "$IGNORE_JOB" ]] && listing="$(grep -v "^${IGNORE_JOB}|" <<< "$listing")"
  queued="$(cut -d'|' -f2 <<< "$listing")"
  gpu_jobs="$(grep -c "|${LB_GPU_QOS}\$" <<< "$listing")"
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
      (( WATCH )) || log "GAVE UP on $run_name after $attempts submissions; see $LB_LOGS/${run_name}_*.out"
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

trap release_lock EXIT
while true; do
  if (( DRY_RUN )); then
    submit_pass; status=$?
  elif acquire_lock; then
    submit_pass; status=$?
    release_lock
  else
    log "another submission pass holds $LOCK ($(cat "$LOCK/owner" 2>/dev/null)); skipping"
    status=1
  fi
  if (( ! WATCH || DRY_RUN )); then break; fi
  if (( status == 0 )); then log "every run is finished or given up; watch loop exits"; break; fi
  sleep "$INTERVAL"
done
