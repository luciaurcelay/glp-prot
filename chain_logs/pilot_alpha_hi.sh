#!/bin/bash
# PILOT, not an experiment: does the naive arm's property gain keep RISING above alpha=5,
# and does the degeneracy gate eat the rows that buy it?
#
# WHY THIS BLOCKS THE GRID. Matched efficacy does not resolve on the r10 x fraction grid:
# every delta's CI spans zero and at the 5% and 10% anchors `plot_so3_matched_efficacy_2x3.py`
# reports "no bracketing pair" in all six columns -- the corrected arm gains more than any
# naive cell reaches, so the arms stop overlapping. Bracketing can be bought two ways:
#   - MORE BUDGET. Capped for the without-replacement half: the loop stops once every
#     position has been resampled (run_steering.py:697 "n_rounds above 1/mask_fraction is
#     inert"), so R*T <= L ~ 134 and r16xt8=128 is already the ceiling. Dead end for an
#     A/B that must hold the schedule as the only difference.
#   - MORE ALPHA. Not capped by anything structural, and the naive arm is NOT flat in alpha
#     on this grid (8M/1B, direction-signed delta_prop): charge f10 goes +0.028 -> +0.074
#     from a0 to a5, f5 +0.012 -> +0.042. CLAUDE.md's "naive flat in all three" is the
#     rel-n40 r30 RELATIVE-alpha family of 14.5, not this one.
# Naive would need ~a10-20 at f10 to reach the corrected arm's +0.145. The thing that could
# make that worthless: high alpha trades composition for property, so the gain may land in
# rows the degeneracy gate then removes. Then the grid is a waste of days of acc_debug.
#
# WHAT IT MEASURES. One cell, charge (the property whose 7-alpha curve is already on disk,
# so this EXTENDS a known curve rather than starting one), r10 x 10% of L -- the ceiling
# cell where bracketing fails. Alphas 0,5,7,10,15,20: a0 for the per-arm differencing, a5
# to tie onto the existing curve, the rest new. Both arms, both directions, n20.
# 6 x 2 x 20 x 2 = 480 rows x 10 rounds; ~4 min of H100 at 8M. NO FOLDING: gain and the
# degeneracy flag both come out of the generation CSV, and folding is the expensive half.
#
# READ IT AS: naive gain still rising at a10/a15/a20, and the degenerate fraction at those
# alphas. If gain rises and the gate stays near its calibrated 3-4%, the grid gets an
# extended alpha axis. If the gate eats it, the bracketing failure is real and matched
# efficacy needs a different estimand, not more compute.
#
# Waits for chain_rel_n40_1b.sh: acc_debug is MaxSubmitPU=1, so nothing may be submitted
# beside it.
#   nohup setsid bash chain_logs/pilot_alpha_hi.sh > chain_logs/pilotalpha_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
CFG=configs/esm8m_1b_stream_d24_steer.yaml
CKPT="$RUNS/esm8m_1b_stream_d24"
EVAL="$DATA/uniref50_100m/swissprot/processed"
CONTRAST="$RUNS/steering_crg/steering_diffmean_charge/charge_contrast.json"
ALPHAS="0,5,7,10,15,20"
NAME=pilot_ahi_charge_r10f10_8m1b
DIR="runs/esm8m_1b_stream_d24_steer/steering_diffmean_charge_$NAME"
CSV="$DIR/expB_diffmean_charge.csv"
WANT=480

log() { echo "[$(date +%F' '%T)] $*"; }

log "waiting for chain_rel_n40_1b.sh (acc_debug is one job at a time)"
while :; do
  grep -lq "] ALL DONE" chain_logs/rel1b_*.log 2>/dev/null && { log "rel1b chain done"; break; }
  if ! pgrep -f "chain_rel_n40_1b.sh" >/dev/null 2>&1 \
     && ! squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; then
    log "no rel1b driver and empty queue; proceeding"; break
  fi
  sleep 300
done

[ -s "$CONTRAST" ] || { log "PREFLIGHT FAILED: no contrast at $CONTRAST"; exit 1; }
[ -s "$CKPT/checkpoints/glp_final.pt" ] || { log "PREFLIGHT FAILED: no 1B checkpoint"; exit 1; }

for attempt in 1 2 3; do
  rows=$(tail -n +2 "$CSV" 2>/dev/null | wc -l)
  [ "$rows" -ge "$WANT" ] && { log "pilot complete: $rows rows"; break; }
  jid="$(sbatch --parsable --time=02:00:00 scripts/launchers/submit_steering.sh \
    B "$NAME" "$CFG" "$ALPHAS" "" \
    --property charge --directions up,down --max-heldout 20 \
    --n-rounds 10 --t-start 0.7 --temperature 1.0 \
    --mask-fraction 0.10 --mask-selection random \
    --contrast "$CONTRAST" --eval-dir "$EVAL" \
    --ckpt "$CKPT/checkpoints/glp_final.pt" \
    --scaler "$CKPT/checkpoints/rep_statistics.pt" 2>&1)" || { log "sbatch refused: $jid"; sleep 300; continue; }
  log "pilot (attempt $attempt, rows $rows/$WANT) -> job $jid"
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  log "job $jid: $(sacct -j "$jid" -n -X -o State | head -n1 | tr -d ' ')"
done

log "################ pilot read (gain and degeneracy by alpha, naive arm)"
python scripts/analyze_pilot_alpha_hi.py "$CSV" 2>&1 || log "WARNING: read script failed"
log "ALL DONE"
