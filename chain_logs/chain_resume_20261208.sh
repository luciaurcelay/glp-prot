#!/bin/bash
# RESUME driver, 2026-12-08. Two chains, one after the other, because acc_debug is
# one job at a time (MaxSubmitPU=1) and two drivers would back off against each other.
#
# WHY THIS EXISTS. chain_dose_3prop.sh (log chain_logs/dose3prop_relaunch_20261207.log)
# had its driver killed with the login session on 2026-12-07 ~20:44, right after
# `fold/650m/1` COMPLETED. Verified on disk before writing this:
#   - ALL SIXTEEN cells are GENERATED, 560/560 rows each (8 at 8M/1B, 8 at 650M/1B);
#   - all eight 8M cells are folded 560/560;
#   - at 650M, charge f1 and f2.5 are folded 560/560 (that was fold/650m/1) and the
#     remaining SIX are folded 0.
# So nothing needs regenerating; what is left of that chain is six fold cells. Rerunning
# chain_dose_3prop.sh itself would re-submit eight 650M generations (~8 allocations, ~4h)
# to rediscover work already on disk.
#
# Stage A: the six missing 650M folds, two per 2h allocation (560 rows is ~50 min).
# Stage B: chain_logs/chain_norep_gravy_1b.sh, the masking-schedule A/B at the 1B prior
#          (committed ab1e315, never ran — its driver spent 2026-12-07 waiting for the
#          dose chain and died with it). It waits on the dose log for "ALL DONE", which
#          stage A appends once its inventory is clean.
#
# Launch:
#   nohup setsid bash chain_logs/chain_resume_20261208.sh \
#     > chain_logs/resume_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

NSEQ=20
OUT650=runs/esm650m_1b_stream_d24_steer
TAG650=_650m1b
DOSE_LOG="chain_logs/dose3prop_relaunch_20261207.log"
NOREP_LOG="chain_logs/norep1b_resume_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.rs.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.rs.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.rs.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.rs.$$; return 1; fi
    sleep 300
  done
}

wait_for() {
  local jid="$1" st
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}

run_stage() {
  local label="$1"; shift
  local jid attempt
  for attempt in 1 2; do
    jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
    log "$label (attempt $attempt) -> job $jid"
    if wait_for "$jid"; then return 0; fi
    log "WARNING: $label not COMPLETED on attempt $attempt; resubmitting to resume"
  done
  log "WARNING: $label still not COMPLETED after two allocations (continuing)"
}

cell_dir() {   # cell_dir <property> <frac-label>
  echo "$OUT650/steering_diffmean_${1}_hre_random_${1}_r10_f${2}_n${NSEQ}${TAG650}"
}
csv_of() { case "$1" in *_charge_*) echo expB_diffmean_charge.csv ;; *) echo expB_diffmean_instability.csv ;; esac; }

# ---------------------------------------------------------------- stage A: the six folds
# Recomputed here rather than hardcoded, so a cell that got folded in the meantime (or by
# the retry of a stage) is skipped instead of re-submitted.
PENDING=()
for P in charge instability; do
  for F in 1 2.5 5 10; do
    D="$(cell_dir "$P" "$F")"
    rows=$(tail -n +2 "$D/$(csv_of "$D")" 2>/dev/null | wc -l)
    folded=$(tail -n +2 "$D/fold_confidence.csv" 2>/dev/null | wc -l)
    if [ "$rows" -eq 0 ]; then
      log "PREFLIGHT: $(basename "$D") has NO generated rows -- skipping (needs chain_dose_3prop.sh)"
    elif [ "$folded" -lt "$rows" ]; then
      PENDING+=("$D"); log "to fold: $(basename "$D") (rows=$rows folded=$folded)"
    else
      log "already folded: $(basename "$D") ($folded/$rows)"
    fi
  done
done

if [ "${#PENDING[@]}" -gt 0 ]; then
  [ -e scripts/launchers/submit_fold_many.sh ] \
    || { log "PREFLIGHT FAILED: missing scripts/launchers/submit_fold_many.sh"; exit 1; }
  i=0
  set -- "${PENDING[@]}"
  while [ "$#" -gt 0 ]; do
    i=$((i+1))
    log "################ folding 650m resume batch $i: $1 ${2:-}"
    run_stage "fold/650m-resume/$i" --time=02:00:00 \
      scripts/launchers/submit_fold_many.sh "$1" ${2:+"$2"}
    shift; [ "$#" -gt 0 ] && shift
  done
else
  log "stage A: nothing to fold"
fi

# -------------------------------------------------------------- stage A inventory + gate
log "################ inventory, dose-3prop 650M (want rows=560, folded=560 per cell)"
INCOMPLETE=0
for P in charge instability; do
  for F in 1 2.5 5 10; do
    D="$(cell_dir "$P" "$F")"
    n=$(tail -n +2 "$D/$(csv_of "$D")" 2>/dev/null | wc -l)
    f=$(tail -n +2 "$D/fold_confidence.csv" 2>/dev/null | wc -l)
    log "  $(basename "$D"): rows=$n folded=$f"
    [ "$f" -ge "$n" ] && [ "$n" -gt 0 ] || INCOMPLETE=$((INCOMPLETE+1))
  done
done
if [ "$INCOMPLETE" -eq 0 ]; then
  log "dose-3prop is complete at both hosts; marking its log ALL DONE"
  {
    echo "[$(date +%F' '%T)] resumed by chain_resume_20261208.sh: the six missing 650M"
    echo "[$(date +%F' '%T)] fold cells are folded 560/560; all 16 cells complete."
    echo "[$(date +%F' '%T)] ALL DONE -- then: the 2x3 (rows = host, cols = property) off"
    echo "[$(date +%F' '%T)] plot_so3_matched_budget.py, which needs a --property/--grid axis first."
  } >> "$DOSE_LOG"
else
  log "WARNING: $INCOMPLETE dose-3prop 650M cells still incomplete -- NOT writing ALL DONE."
  log "         stage B proceeds anyway: its cells are disjoint from these, and it will"
  log "         take the 'driver gone and queue empty' path out of its own wait loop."
fi

# ------------------------------------------------------- stage B: the masking-schedule A/B
log "################ stage B: handing off to chain_norep_gravy_1b.sh (log $NOREP_LOG)"
exec bash chain_logs/chain_norep_gravy_1b.sh > "$NOREP_LOG" 2>&1
