#!/bin/bash
# Wait for the leaked acc_debug submit counter to clear, then move the autointerp
# chain into acc_debug (priority 10000) and drop the acc_bsccs copies.
#
# Why this exists: since 2026-11-13 acc_debug rejects every submission with
# QOSMaxSubmitJobPerUserLimit because MaxSubmitJobsPU reads 1(1) with zero jobs of
# ours in that QOS -- a phantom. It needs a slurmctld restart on BSC's side. The
# counters are per-QOS, so cancelling our acc_bsccs jobs does NOT free the slot;
# this watcher therefore submits FIRST and only cancels once debug has accepted.
#
# Usage: nohup chain_logs/debug_watch.sh > chain_logs/debugwatch_$(date +%Y%m%d_%H%M%S).log 2>&1 &

set -u
cd /gpfs/home/bsc/bsc070332/projects/glp-prot || exit 1

INTERVAL=${INTERVAL:-300}            # seconds between counter polls
BSCCS_JOBS=${BSCCS_JOBS:-"49111400 49111402"}   # the acc_bsccs copies to retire
CFG=configs/esm650m_100m_4096_d24.yaml
PROC=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm650m_pilot_l18/swissprot/processed
PART=/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl
OUT=docs/autointerp/650m_localization

log() { echo "[$(date +%F' '%T)] $*"; }

# Current usage of the per-user submit counter in a QOS, e.g. "1" out of "1(1)".
debug_usage() {
  scontrol show assoc_mgr users="$USER" qos=acc_debug flags=qos 2>/dev/null \
    | awk '/User Limits/,0' \
    | grep -A1 "^      $USER" \
    | sed -n '2p' \
    | grep -o 'MaxSubmitJobsPU=[0-9N]*([0-9]*)' \
    | sed 's/.*(\([0-9]*\))/\1/'
}

log "watching acc_debug submit counter every ${INTERVAL}s; will retire: $BSCCS_JOBS"

while true; do
  u=$(debug_usage)
  if [ -z "$u" ]; then
    log "could not read counter (assoc_mgr unavailable); retrying"
  elif [ "$u" = "0" ]; then
    log "counter clear (usage=0) -- submitting glp-loc to acc_debug"
    # Submit BEFORE cancelling: a rejection here must cost us nothing.
    jid=$(sbatch --qos=acc_debug --time=01:00:00 --cpus-per-task=20 --parsable \
            scripts/launchers/submit_autointerp_localization.sh \
            "$CFG" "$PROC" "$PART" "$OUT" --bundle 2>&1)
    if [[ "$jid" =~ ^[0-9]+$ ]]; then
      log "accepted as $jid; retiring acc_bsccs copies"
      for j in $BSCCS_JOBS; do scancel "$j" 2>&1 && log "  scancel $j"; done

      # acc_debug is MaxSubmitPU=1, so the dependent job cannot even be queued
      # while $jid is in flight. Wait it out, then submit the second stage.
      log "waiting for $jid to leave the queue (debug takes one job at a time)"
      while squeue -h -j "$jid" -o %T 2>/dev/null | grep -q .; do sleep 60; done
      st=$(sacct -j "$jid" -X -n -P -o State 2>/dev/null | head -1)
      log "$jid finished: $st"
      if [ "$st" = "COMPLETED" ]; then
        jid2=$(sbatch --qos=acc_debug --time=00:30:00 --cpus-per-task=20 --parsable \
                 scripts/launchers/submit_autointerp_explain.sh 2>&1)
        log "glp-explain submitted: $jid2"
      else
        log "not COMPLETED -- skipping glp-explain (the afterok chain would have skipped too)"
      fi
      log "done"
      exit 0
    else
      log "still rejected: $jid"
      log "nothing cancelled; reservation intact"
    fi
  else
    log "counter still leaked (usage=$u); acc_debug would reject -- holding"
  fi
  sleep "$INTERVAL"
done
