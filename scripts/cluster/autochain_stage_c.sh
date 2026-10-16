#!/bin/bash
# Stage C, chained after autochain_overnight.sh: the two baselines on the full eval set.
#
# A separate process rather than an edit to autochain_overnight.sh, because bash reads a
# running script incrementally and editing one in place can make it execute garbage. This
# waits for that process to exit, so the two never hold the single acc_debug slot at once.
#
# Usage: nohup bash scripts/cluster/autochain_stage_c.sh <pid-of-running-chain> &
set -uo pipefail
cd "$(dirname "$0")/../.."

LOG_DIR=chain_logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/autochain_c_$(date +%Y%m%d_%H%M%S).log"
say() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

PRIOR_PID="${1:-}"
say "stage C armed; waiting for chain pid ${PRIOR_PID:-none} to finish"

if [ -n "$PRIOR_PID" ]; then
  for _ in $(seq 1 480); do            # 6h ceiling
    kill -0 "$PRIOR_PID" 2>/dev/null || break
    sleep 45
  done
fi
say "prior chain gone; waiting for the queue to clear"

for _ in $(seq 1 320); do
  n="$(squeue -u "$USER" -h 2>/dev/null | wc -l)"
  [ "$n" = "0" ] && break
  sleep 45
done

attempt=1
while [ "$attempt" -le 3 ]; do
  jid="$(sbatch --parsable scripts/cluster/submit_fulldata_baselines.sh 2>&1)"
  if ! [[ "$jid" =~ ^[0-9]+$ ]]; then say "sbatch refused: $jid"; exit 1; fi
  say "submitted full-data baselines as $jid (attempt $attempt/3)"
  for _ in $(seq 1 320); do
    out="$(squeue -h -j "$jid" -o '%T' 2>/dev/null)"; rc=$?
    # An squeue failure is never read as "finished" -- otherwise a flaky controller would
    # make this submit a second job on top of a running one.
    [ $rc -eq 0 ] && [ -z "$out" ] && break
    sleep 45
  done
  st="$(sacct -j "$jid" -X -n -o State | head -1 | tr -d ' ')"
  say "baselines [$jid] -> $st"
  case "$st" in
    COMPLETED) say "stage C done"; exit 0 ;;
    TIMEOUT|FAILED|NODE_FAIL|PREEMPTED)
      say "  resumable (probing_partial_full_base.jsonl) and the FFN cache persists; resubmitting" ;;
    *) say "  unexpected state, stopping"; exit 1 ;;
  esac
  attempt=$((attempt+1))
done
say "stage C exhausted its attempts"
