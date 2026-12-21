#!/bin/bash
# Drain the stalled 2026-11-10 backlog on the 1B-activation 8M checkpoint: six
# GPS-0 x Huang-regime steering cells + the two probing sweeps. Serially, one job at a
# time, each attempt trying acc_debug first and falling back to acc_bsccs at a 2 h wall.
#
# WHY THIS EXISTS AND resubmit_debug.sh DOES NOT SUFFICE (2026-11-16).
# resubmit_debug.sh is debug-only and gives up on a submit rejection. Run at 10:45:52 it
# burned all eight in one second: every sbatch came back
#   sbatch: error: QOSMaxSubmitJobPerUserLimit
# with `squeue -u $USER -t all` EMPTY and zero acc_debug jobs cluster-wide. Measured the
# same second with a bare 5-min 1-GPU acc_debug script: also rejected. So the per-user
# acc_debug submit counter on the controller is leaked, not merely occupied.
#
# Where the leak came from, most likely: the 11-13 promote attempt ran
# `scontrol update jobid=... qos=acc_debug` on the eight pending jobs (see
# resubmit_debug.sh:5-14 for why that is cosmetic for priority), so when they were
# cancelled at 16:24:29 they were in acc_debug by name and the counter never decremented.
# Corroboration: the maxex watcher hit the identical rejection 32 times in a row on 11-13
# 16:46-17:17, and the maxex job that finally ran (49015907, 11-14 21:50) went via
# acc_bsccs. Unfixable from a user account -- it needs a slurmctld restart or BSC support.
#
# Hence QOS_TRY below. acc_debug stays FIRST on every attempt, so the moment the counter
# clears the backlog goes back to the preferred queue by itself. The bsccs fallback asks
# for 02:00:00, never more: the 11-10 stall was eight bsccs jobs at 6 h / 5 h / 3 h that
# never got a node, while the 1 h maxex job on the same QOS started in minutes. Short
# jobs backfill; long bsccs jobs sit. Do not raise this to a full day.
#
# Everything else is inherited from resubmit_debug.sh and the reasoning there still holds:
#   - the six huangreg cells carry their whole config in env vars (sbatch records none of
#     it), and the ids in the comments are the provenance link for the write-up;
#   - GLP_NAME_TAG=_8m1b is load-bearing -- RunLogger keys metrics/figures on the cell
#     leaf alone, so an untagged re-run would overwrite the 500M grid's cells in place
#     while its own CSV looked fine;
#   - the probing pair is resubmitted until its artifact appears, because both resume per
#     concept from a partial jsonl (run_probing.py:284, probe_continuous.py:206 -- both
#     append; only --restart clears them). A wall-clock kill costs the concept in flight,
#     not the sweep.
#
# Usage, from the repo root:
#   setsid nohup chain_logs/drain_backlog_8m1b.sh > chain_logs/drain8m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
# Stop it by killing it; nothing is lost beyond an in-flight job's current cell/concept.

set -uo pipefail
cd /gpfs/home/bsc/bsc070332/projects/glp-prot

POLL="${POLL:-60}"
MAX_PASSES="${MAX_PASSES:-8}"
SUBMIT_TRIES="${SUBMIT_TRIES:-30}"      # x POLL per job before giving up on the queue
R=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
METRICS="$R/esm8m_1b_stream_d24/metrics"
EVAL=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_500m_4096/swissprot/processed
CKPT="$R/esm8m_1b_stream_d24/checkpoints/glp_final.pt"
STATS="$R/esm8m_1b_stream_d24/checkpoints/rep_statistics.pt"
MANIFEST=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm8m_1b_stream_d24/act_buffer/train_manifest.json

# Tried in order, every attempt. acc_debug first on purpose -- see the header.
QOS_TRY=("acc_debug 02:00:00" "acc_bsccs 02:00:00")

log() { echo "[$(date +%H:%M:%S)] $*"; }

# One job of mine at a time, whichever QOS it landed in. Stricter than the acc_debug
# MaxSubmitPU=1 it replaces, and it keeps the bsccs fallback from queueing a pile.
wait_for_slot() {
  while [ "$(squeue -u "$USER" -h -o %i 2>/dev/null | grep -c .)" -gt 0 ]; do
    sleep "$POLL"
  done
}

wait_for_job() {
  while squeue -u "$USER" -h -j "$1" -o %i 2>/dev/null | grep -q .; do
    sleep "$POLL"
  done
}

# submit_retry <label> -- <sbatch argv after the qos/time flags...>
# Echoes the job id on stdout; logs go to stderr so the caller can capture the id.
submit_retry() {
  local label="$1"; shift 2   # shift past the literal --
  local try qos tl spec out
  for ((try = 1; try <= SUBMIT_TRIES; try++)); do
    wait_for_slot
    for spec in "${QOS_TRY[@]}"; do
      read -r qos tl <<<"$spec"
      out="$(sbatch --qos="$qos" --time="$tl" --parsable "$@" 2>&1)"
      if [[ "$out" =~ ^[0-9]+$ ]]; then
        log "$label -> job $out ($qos, $tl, try $try)" >&2
        echo "$out"
        return 0
      fi
      log "$label try $try on $qos: $(echo "$out" | head -n 1)" >&2
    done
    sleep "$POLL"
  done
  log "$label: GIVING UP after $SUBMIT_TRIES submit tries" >&2
  return 1
}

run_huangreg() {
  local label="$1" prop="$2" sel="$3" j
  j="$(GLP_STEER_CONFIG=configs/esm8m_1b_stream_d24.yaml \
       GLP_TRAINED_RUN="$R/esm8m_1b_stream_d24" \
       GLP_PROPERTY="$prop" GLP_SELECTION="$sel" GLP_NAME_TAG=_8m1b \
       submit_retry "$label" -- scripts/launchers/submit_huang_regime.sh)" || return 1
  wait_for_job "$j"
  log "$label done (job $j left the queue): $(sacct -j "$j" -X -n -o State,Elapsed | xargs)"
}

# drain_until <label> <stop-artifact> -- <sbatch argv...>
drain_until() {
  local label="$1" stop="$2"; shift 3
  local pass=0 j
  while [ ! -f "$stop" ]; do
    pass=$((pass + 1))
    if [ "$pass" -gt "$MAX_PASSES" ]; then
      log "$label: GIVING UP after $MAX_PASSES passes, $stop still missing"
      return 1
    fi
    j="$(submit_retry "$label pass $pass" -- "$@")" || return 1
    wait_for_job "$j"
    log "$label pass $pass done: $(sacct -j "$j" -X -n -o State,Elapsed | xargs)"
  done
  log "$label complete: $stop exists"
}

log "=== draining the 11-10 8M-1B backlog, serially, acc_debug-then-bsccs"

# Six cells of the GPS-0 x Huang-regime grid on the 1B-activation 8M checkpoint.
# Order is the original submit order, so the ids line up with the recovered mapping.
run_huangreg "gravy/off_manifold        (was 48872311)" gravy       off_manifold
run_huangreg "gravy/random             (was 48872312)" gravy       random
run_huangreg "charge/off_manifold      (was 48872313)" charge      off_manifold
run_huangreg "charge/random            (was 48872314)" charge      random
run_huangreg "instability/off_manifold (was 48872315)" instability off_manifold
run_huangreg "instability/random       (was 48872316)" instability random

log "=== huangreg grid drained; moving to probing"

drain_until "probing_auc (was 48871413)" "$METRICS/probing.json" -- \
  scripts/launchers/submit_run_probing.sh configs/esm8m_1b_stream_d24.yaml auc "" \
  "$EVAL" "$CKPT" "$STATS" --train-manifest "$MANIFEST"

drain_until "probing_continuous (was 48871414)" "$METRICS/probing_continuous.json" -- \
  scripts/launchers/submit_probe_continuous.sh configs/esm8m_1b_stream_d24.yaml \
  "$EVAL" "$CKPT" "$STATS" --train-manifest "$MANIFEST"

log "=== all done"
