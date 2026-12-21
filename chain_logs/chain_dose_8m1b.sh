#!/bin/bash
# The r10 dose grid at 8M with the 1B-activation prior, so both hosts carry the SAME prior.
#
# chain_dose_r10.sh ran the 8M cells against the 500M prior (configs_lucia/esm8m_500m...)
# because that is the 8M family the rest of the branch uses, while its 650M cells ran
# against the 1B one. The dose figure therefore compares 8M/500M against 650M/1B, so any
# difference between the two curves confounds host with prior. These three cells remove
# that: 8M/1B, everything else identical (same contrast, same 40 held-out starts, same
# alphas, same rule, both arms).
#
# It does NOT replace the 500M cells. They stay on disk and the two 8M families become a
# prior comparison at matched everything else -- which is 60.2's question asked on the
# budget axis instead of at one cell.
#
# ---------------------------------------------------------------------- POSTMORTEM
# **AS RUN ON 2026-11-26 THIS SCRIPT DID NOT DO WHAT IT SAYS.** It exported
# GLP_STEER_CONFIG but never GLP_TRAINED_RUN, and submit_huang_regime.sh defaults the
# checkpoint to the 500M run independently of the config -- so all three cells were
# generated with the 500M prior and are byte-identical to the 8M/500M dose cells (same
# `sequence`, same `diffusion_loss`, all three budgets). The leaves
# `..._r10_f*_n20_8m1b_dose` are 500M cells under an 8m1b name; see notebook §64. The
# export below is the fix, and submit_huang_regime.sh now refuses the half-stated pair.
# The corrected family is tagged `_8m1b_prior1b` (chain_gps0_dose.sh) rather than
# overwriting those leaves.
#
#   nohup setsid bash chain_logs/chain_dose_8m1b.sh > chain_logs/dose8m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
OUT=runs/esm8m_1b_stream_d24_steer
CFG=configs/esm8m_1b_stream_d24_steer.yaml
TAG=_8m1b_dose
NSEQ=20
ALPHAS="0,1,5"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.d8.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.d8.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.d8.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up" >&2; rm -f /tmp/sb.d8.$$; return 1; fi
    sleep 300
  done
}

wait_for() {
  local jid="$1"
  local st
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}

run_stage() {
  local label="$1"; shift
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label not COMPLETED (gen and fold both resume)"
}

for f in "$CFG" scripts/launchers/_cell_tag.sh scripts/launchers/submit_huang_regime.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
log "preflight ok"

# The 8M gravy contrast is submit_huang_regime.sh's own default (steering_crg/...), which
# is the SAME vector the 500M dose cells used -- same host, same layer, same d=320 -- so
# the two 8M families share their held-out starts and are paired per init.
# GLP_TRAINED_RUN is NOT optional here: without it the checkpoint falls back to the 500M
# run whatever the config says, which is the postmortem above.
export GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"
export GLP_STEER_CONFIG="$CFG" GLP_SELECTION=random GLP_PROPERTY=gravy
export GLP_CELLS="10:2.5% 10:5% 10:10%" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG"
log "################ 8M/1B, cells 10:2.5% 10:5% 10:10%, rule random, both arms"
run_stage "gen/8m1b" --export=ALL --time=02:00:00 scripts/launchers/submit_huang_regime.sh

DIRS=()
for F in f2.5 f5 f10; do
  DIRS+=("$OUT/steering_diffmean_hydro_hre_random_gravy_r10_${F}_n${NSEQ}${TAG}")
done
log "################ folding: ${DIRS[*]}"
run_stage "fold" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]}"

log "################ inventory (want rows=240, folded=240)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  $(basename "$d"): rows=$n folded=$f"
done
log "ALL DONE"
