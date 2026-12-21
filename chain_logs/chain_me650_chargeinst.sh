#!/bin/bash
# §57's matched-efficacy cell at ESM-2-650M, on CHARGE and INSTABILITY.
#
# Why: the gravy diagonal (4x8, 8x4, 16x2 -- 32 edits, both rules, both arms) was already
# on disk and folded, and reading it gave the §57 verdict: off_manifold minus random at
# matched efficacy is -2.49 pLDDT [-4.45, -0.75] and -0.04 pTM [-0.06, -0.01] in the
# corrected arm at 650M, against +1.78 / +0.01 on the SAME three cells at 8M. One
# property. §46.1 item 1 has charge and instability open at both hosts, and a sign flip
# resting on one property is not a transfer verdict.
#
# What this runs, per property: the same three-cell constant-budget diagonal, both
# selection rules (each run carries both arms), alphas 0/1/5 raw, n=20/direction,
# T=1.0, t_start 0.7, masking with replacement -- i.e. the gravy cell's protocol flag for
# flag, so the only thing that changes across the three properties is the contrast.
# Inits are NOT shared across properties (each has its own held-out starts), so pair rows
# within a property only.
#
# Serial by necessity: acc_debug is MaxSubmitJobsPU=1, so every stage waits for the
# previous one. Folding is ~21 min per 240-row cell, so 6 cells need two 2h jobs.
#
#   nohup setsid bash chain_logs/chain_me650_chargeinst.sh > chain_logs/me650_ci_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Read afterwards (no GPU):
#   python scripts/plots/plot_hre_matched_efficacy.py --steer-root runs/esm650m_100m_4096_d24_steer \
#       --name-tag _650m --property charge --cells "4x8,8x4,16x2" --metric plddt
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

OUT_DIR=runs/esm650m_100m_4096_d24_steer
CELLS="4:8 8:4 16:2"

log() { echo "[$(date +%F' '%T)] $*"; }

# sbatch, retrying while the QOS refuses the submission (acc_debug's per-user submit cap,
# and the leaked-counter failure mode of 2026-11-13). Prints the job id on stdout.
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
  local jid="$1"
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  local st
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}

run_stage() {           # run_stage <label> <sbatch args...>
  local label="$1"; shift
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label did not report COMPLETED (continuing; the fold stage is resumable)"
}

for PROP in charge instability; do
  log "################ $PROP: generation (2 rules x 3 cells)"
  GLP_PROPERTY="$PROP" GLP_CELLS="$CELLS" GLP_NAME_TAG=_650m \
    run_stage "gen/$PROP" --export=ALL,GLP_PROPERTY="$PROP",GLP_CELLS="$CELLS",GLP_NAME_TAG=_650m \
      scripts/launchers/submit_gps0_650m.sh

  # Cell dirs, in the leaf shape run_steering builds (leaf-prop == property for both of
  # these; only gravy maps to "hydro").
  DIRS=()
  for SEL in off_manifold random; do
    for C in $CELLS; do
      DIRS+=("$OUT_DIR/steering_diffmean_${PROP}_hre_${SEL}_${PROP}_r${C%%:*}_t${C##*:}_n20_650m")
    done
  done
  log "$PROP cells: ${DIRS[*]}"

  # ~21 min per 240-row cell -> four fit in a 2h allocation, so two fold jobs.
  log "################ $PROP: folding 1/2"
  run_stage "fold1/$PROP" scripts/launchers/submit_fold_many.sh "${DIRS[@]:0:4}"
  log "################ $PROP: folding 2/2"
  run_stage "fold2/$PROP" scripts/launchers/submit_fold_many.sh "${DIRS[@]:4}"

  for d in "${DIRS[@]}"; do
    n=$(tail -n +2 "$d/expB_diffmean_${PROP}.csv" 2>/dev/null | wc -l)
    f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
    log "  $(basename "$d"): rows=$n folded=$f"
  done
done

log "################ done. Reading both properties:"
for PROP in charge instability; do
  for M in plddt ptm; do
    echo "===== $PROP / $M"
    ( source scripts/launchers/env_mn5.sh >/dev/null 2>&1
      python scripts/plots/plot_hre_matched_efficacy.py \
        --steer-root "$OUT_DIR" --name-tag _650m --property "$PROP" \
        --cells "4x8,8x4,16x2" --metric "$M" \
        --out "docs/figures/hre_me_650m_${PROP}_${M}.png" ) 2>&1 | tail -n 40
  done
done
log "ALL DONE"
