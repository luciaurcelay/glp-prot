#!/bin/bash
# Overnight chain for acc_debug, where MaxSubmitPU=1 means a dependency chain cannot even
# be queued: each stage waits for the queue to clear, then submits the next.
#
# Authorized by the user 2026-10-17 ("queda corriendo, corre despues el siguiente
# experimento"). Scope is deliberately narrow -- it only runs experiments already written
# and reviewed. It never touches the paused property oracles, which are the user's call.
#
# Both stages are RESUMABLE (run_probing.py checkpoints to metrics/probing_partial*.jsonl),
# so a TIMEOUT at the 2h cap is not a failure: resubmitting continues the sweep. That is
# why a timeout is retried rather than skipped.
#
#   stage A  47413867 full-data 8M probing (already running) -- retried if it dies
#   stage B  650M 1A untrained control, the last prepared experiment
#
# Usage: nohup bash scripts/launchers/autochain_overnight.sh <running-job-id> &
set -uo pipefail
cd "$(dirname "$0")/../.."

LOG_DIR=chain_logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/autochain_$(date +%Y%m%d_%H%M%S).log"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

state_of() { sacct -j "$1" -X -n -o State | head -1 | tr -d ' '; }

wait_for_job() {   # $1 = job id; returns when it leaves the queue
  local j="$1"
  for _ in $(seq 1 320); do        # 320 x 45s = 4h ceiling per stage
    local out rc
    out="$(squeue -h -j "$j" -o '%T' 2>/dev/null)"; rc=$?
    # An squeue failure is NOT treated as "finished" -- a flaky controller must not make
    # the chain think a running job is done and submit on top of it.
    [ $rc -eq 0 ] && [ -z "$out" ] && return 0
    sleep 45
  done
  say "WARNING: gave up waiting on $j after 4h"
  return 1
}

wait_queue_clear() {
  for _ in $(seq 1 320); do
    local n; n="$(squeue -u "$USER" -h 2>/dev/null | wc -l)"
    [ "$n" = "0" ] && return 0
    sleep 45
  done
  return 1
}

# Submit $1, wait for it, retry while it TIMEOUTs/FAILs, up to $2 attempts.
run_stage() {
  local script="$1" max="$2" extra="${3:-}" attempt=1 jid st
  while [ "$attempt" -le "$max" ]; do
    wait_queue_clear || { say "queue never cleared; aborting $script"; return 1; }
    jid="$(sbatch --parsable $script $extra 2>&1)"
    if ! [[ "$jid" =~ ^[0-9]+$ ]]; then
      say "sbatch refused $script: $jid"; return 1
    fi
    say "submitted $script as $jid (attempt $attempt/$max)"
    wait_for_job "$jid"
    st="$(state_of "$jid")"
    say "$script [$jid] -> $st"
    case "$st" in
      COMPLETED) return 0 ;;
      TIMEOUT|FAILED|NODE_FAIL|PREEMPTED)
        say "  resumable, so resubmitting to continue from its partial checkpoint" ;;
      *) say "  unexpected state, stopping this stage"; return 1 ;;
    esac
    attempt=$((attempt+1))
  done
  say "$script exhausted $max attempts"
  return 1
}

say "chain start (log $LOG)"

# ---- stage A: the job already on the cluster ----
if [ $# -ge 1 ] && [ -n "${1:-}" ]; then
  say "stage A: waiting on $1 (full-data 8M probing)"
  wait_for_job "$1"
  st="$(state_of "$1")"
  say "stage A [$1] -> $st"
  if [ "$st" != "COMPLETED" ]; then
    say "stage A did not complete; resubmitting the resumable sweep"
    run_stage scripts/launchers/submit_fulldata_probing.sh 2
  fi
fi

# ---- stage B: the 650M untrained control ----
say "stage B: 650M 1A untrained control"
run_stage scripts/launchers/submit_randinit_probing_650m.sh 3

say "chain done"
