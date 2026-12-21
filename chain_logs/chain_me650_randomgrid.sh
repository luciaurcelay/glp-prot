#!/bin/bash
# Complete the 9-cell budget grid at ESM-2-650M under `random` site selection, so the
# CORRECTION's own matched-efficacy contrast can be estimated there.
#
# Why this and not more properties. The contrast for a method defined as the correction
# alone is corrected-minus-naive at matched efficacy INSIDE one selection rule
# (`plot_hre_matched_efficacy.py --arm-contrast random`). Measured 2026-11-23 on what was
# already on disk:
#
#   8M, full 9-cell grid     +1.59 pLDDT [+0.13, +3.29]*   +0.02 pTM [+0.01, +0.04]*
#   8M, 3-cell diagonal only -0.48 pLDDT [-2.15, +1.12]    -0.00 pTM [-0.01, +0.01]
#   650M, 3-cell diagonal    +1.08 pLDDT [-0.28, +2.59]    +0.00 pTM [-0.01, +0.01]
#
# The three-cell constant-budget diagonal cannot detect the effect even at 8M, where the
# full grid finds it on both metrics. So 650M's null is an underpowered instrument, not a
# refutation: the matched-efficacy estimator needs cells that SPAN a range of efficacy,
# and three points at a fixed 32-edit budget do not. This job supplies the missing six
# cells of the grid at 650M, one rule only.
#
# Six cells: 4:2 4:4 8:2 8:8 16:4 16:8 (4:8, 8:4 and 16:2 are already on disk, folded).
# Everything else is the gravy cell's protocol flag for flag: alphas 0/1/5 raw, n=20 per
# direction, both directions, T=1.0, t_start 0.7, masking with replacement.
#
# Serial by necessity: acc_debug is MaxSubmitJobsPU=1.
#   nohup setsid bash chain_logs/chain_me650_randomgrid.sh > chain_logs/me650_rnd_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Read afterwards (no GPU), against the 8M line above:
#   python scripts/plots/plot_hre_matched_efficacy.py --steer-root runs/esm650m_100m_4096_d24_steer \
#       --name-tag _650m --arm-contrast random --metric plddt
set -uo pipefail
cd "$(dirname "$0")/.."

OUT_DIR=runs/esm650m_100m_4096_d24_steer
NEW_CELLS="4:2 4:4 8:2 8:8 16:4 16:8"
ALL_CELLS="4:2 4:4 4:8 8:2 8:4 8:8 16:2 16:4 16:8"

log() { echo "[$(date +%F' '%T)] $*"; }

# sbatch, retrying while the QOS refuses the submission (acc_debug's per-user submit cap,
# and the leaked-counter failure mode of 2026-11-13).
submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.$$)" >&2
    if [ "$tries" -ge 60 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.$$; return 1; fi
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

run_stage() {           # run_stage <label> <sbatch args...>
  local label="$1"; shift
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; folding is resumable)"
}

cell_dir() { echo "$OUT_DIR/steering_diffmean_hydro_hre_random_gravy_r${1%%:*}_t${1##*:}_n20_650m"; }

log "################ generation: random rule, 6 missing cells ($NEW_CELLS)"
run_stage "gen/random-grid" \
  --export=ALL,GLP_RULES=random,GLP_CELLS="$NEW_CELLS",GLP_NAME_TAG=_650m \
  scripts/launchers/submit_gps0_650m.sh

NEW_DIRS=(); for C in $NEW_CELLS; do NEW_DIRS+=("$(cell_dir "$C")"); done
log "cells: ${NEW_DIRS[*]}"

# ~21 min per 240-row cell -> four fit in a 2h allocation, so two fold jobs.
log "################ folding 1/2"
run_stage "fold1" scripts/launchers/submit_fold_many.sh "${NEW_DIRS[@]:0:4}"
log "################ folding 2/2"
run_stage "fold2" scripts/launchers/submit_fold_many.sh "${NEW_DIRS[@]:4}"

log "################ inventory (all nine cells, random rule)"
for C in $ALL_CELLS; do
  d="$(cell_dir "$C")"
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  r${C%%:*}_t${C##*:}: rows=$n folded=$f"
done

log "################ the contrast, 650M, full grid under random"
for M in plddt ptm; do
  echo "===== $M"
  ( source scripts/launchers/env_mn5.sh >/dev/null 2>&1
    python scripts/plots/plot_hre_matched_efficacy.py \
      --steer-root "$OUT_DIR" --name-tag _650m --arm-contrast random --metric "$M" \
      --out "docs/figures/hre_me_650m_correction_${M}.png" ) 2>&1 | \
    sed -n "/the CORRECTION at matched/,/^$/p"
done
log "ALL DONE"
