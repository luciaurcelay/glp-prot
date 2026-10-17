#!/bin/bash
# Stage D: step 3A — smoke first, then the full three-arm run only if the smoke passed.
#
# Chained after stage C as its own process, because bash reads a running script
# incrementally and editing one in place can make it execute garbage.
#
# The smoke gate is the point: step 3A adds two new code paths (off_manifold / typical
# masking) that have never run. A smoke failure must NOT be followed by a 3x longer full
# run, so the full run is conditional on COMPLETED and on both new arms actually having
# produced generations.
#
# Usage: nohup bash scripts/cluster/autochain_stage_d.sh <pid-of-stage-c> &
set -uo pipefail
cd "$(dirname "$0")/../.."

LOG_DIR=chain_logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/autochain_d_$(date +%Y%m%d_%H%M%S).log"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

wait_pid() {
  [ -z "${1:-}" ] && return 0
  for _ in $(seq 1 640); do kill -0 "$1" 2>/dev/null || return 0; sleep 45; done
}
wait_queue() {
  for _ in $(seq 1 320); do
    [ "$(squeue -u "$USER" -h 2>/dev/null | wc -l)" = "0" ] && return 0
    sleep 45
  done
  return 1
}
wait_job() {
  for _ in $(seq 1 320); do
    local out rc
    out="$(squeue -h -j "$1" -o '%T' 2>/dev/null)"; rc=$?
    # An squeue failure is never read as "finished".
    [ $rc -eq 0 ] && [ -z "$out" ] && return 0
    sleep 45
  done
  return 1
}
state_of() { sacct -j "$1" -X -n -o State | head -1 | tr -d ' '; }

say "stage D armed; waiting for stage C (pid ${1:-none})"
wait_pid "${1:-}"
wait_queue || { say "queue never cleared; aborting"; exit 1; }

# ---- D1: smoke ----
jid="$(SMOKE=1 sbatch --parsable scripts/cluster/submit_step3a_where.sh 2>&1)"
[[ "$jid" =~ ^[0-9]+$ ]] || { say "sbatch refused the smoke: $jid"; exit 1; }
say "step 3A smoke submitted as $jid"
wait_job "$jid"
st="$(state_of "$jid")"
say "smoke [$jid] -> $st"
[ "$st" = "COMPLETED" ] || { say "smoke did not complete; NOT launching the full run"; exit 1; }

# Both new arms must have written generations, not merely exited 0.
ok=1
for sel in off_manifold typical random; do
  # The leaf carries the property prefix (steering_diffmean_hydro_3a_random_gravy_smoke),
  # AND RunLogger's redirect leaves an empty directory of that name at the runs root while
  # the real output lands under <config run>/. Pick the match that actually has a CSV, or
  # this check fails a smoke that in fact succeeded.
  d="$(find "$GLP_RUNS_ROOT" -maxdepth 3 -type d -name "*3a_${sel}_gravy_smoke" \
        -exec sh -c 'ls "$1"/expB_*.csv >/dev/null 2>&1' _ {} \; -print 2>/dev/null | head -1)"
  n="$(cat "$d"/expB_*.csv 2>/dev/null | wc -l)"
  say "  smoke arm $sel: ${n:-0} csv lines in ${d:-<not found>}"
  [ "${n:-0}" -gt 1 ] || ok=0
done
[ "$ok" = "1" ] || { say "a smoke arm produced no generations; NOT launching the full run"; exit 1; }

# ---- D2: the full three-arm run ----
say "smoke passed on all three arms; launching the full run"
attempt=1
while [ "$attempt" -le 3 ]; do
  wait_queue || { say "queue never cleared"; exit 1; }
  jid="$(sbatch --parsable scripts/cluster/submit_step3a_where.sh 2>&1)"
  [[ "$jid" =~ ^[0-9]+$ ]] || { say "sbatch refused: $jid"; exit 1; }
  say "step 3A full run submitted as $jid (attempt $attempt/3)"
  wait_job "$jid"
  st="$(state_of "$jid")"
  say "full run [$jid] -> $st"
  case "$st" in
    COMPLETED) say "stage D done"; exit 0 ;;
    TIMEOUT|FAILED|NODE_FAIL|PREEMPTED) say "  retrying (Exp B resumes from its own CSV)" ;;
    *) say "  unexpected state, stopping"; exit 1 ;;
  esac
  attempt=$((attempt+1))
done
say "stage D exhausted its attempts"
