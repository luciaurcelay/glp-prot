#!/bin/bash
# Top up the seven-alpha grid at all four GLP families, after the --export comma bug.
#
# THE BUG. chain_alpha7.sh and chain_8m1b.sh both passed the grid as
#   sbatch --export=ALL,GLP_SELECTION=$SEL,GLP_ALPHAS="0,0.25,0.5,1,2,3,5",...
# sbatch splits --export on commas, so the job received GLP_ALPHAS=0 and the remaining six
# values became six bogus NAME=VALUE entries that sbatch silently dropped. Both launchers
# default to 0,1,5 when GLP_ALPHAS is unset, but here it was SET, to "0" -- so every _a7
# cell generated and folded cleanly with 80 rows at alpha=0 only, instead of 560 across the
# grid. Visible in `sacct -j 49373924 -o SubmitLine%400`. Quoting does not help: the quotes
# are consumed by the submitting shell, and sbatch's own parser is what splits.
#
# THE FIX, used throughout below: export the variables into this shell's environment and
# pass only `--export=ALL`, which forwards the whole environment. No commas reach sbatch's
# parser. GLP_RULES="random off_manifold" happened to survive the old form (a space, not a
# comma) but is exported here too, so the pattern is uniform and the next grid knob added
# cannot reintroduce this.
#
# WHY TOP UP RATHER THAN RESTART. run_steering.py resumes on the key
# (direction, alpha, corrected) -- scripts/run_steering.py:3135-3150 -- so the existing
# alpha=0 rows are kept and only the six missing alphas are generated. Those rows are the
# grid's own per-init baseline, written by this same code at this same cell with the same
# contrast and starts; they are not foreign rows being spliced in, which is what §53.3
# warns about. NO --restart anywhere here: it would discard ~3h of valid alpha=0 output.
# Folding is likewise resumable and skips rows that already carry plddt/ptm.
#
# ORDERING. acc_debug is MaxSubmitJobsPU=1, and chain_8m1b.sh (pid 1042821) is still live:
# when its probing job 49375744 finishes it submits the 8M-1B generation, which will write
# the alpha=0 slice of the two 8M-1B cells. That is a correct slice, so it is left to run
# rather than killed, and this chain waits for its "ALL DONE" before starting -- otherwise
# two jobs could end up appending to one CSV.
#
#   nohup setsid bash chain_logs/chain_a7_fix.sh > chain_logs/a7fix_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

WAIT_FOR_LOG="${WAIT_FOR_LOG:-chain_logs/8m1b_20261124_105151.log}"

ALPHAS="0,0.25,0.5,1,2,3,5"
CELL="8:4"
CELLTAG="r8_t4_n20"
RULES="random off_manifold"

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.a7fix.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.a7fix.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.a7fix.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.a7fix.$$; return 1; fi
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
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; generation and folding both resume)"
}

# ----------------------------------------------------------------------- preflight
STEER_CFG_8M1B=configs/esm8m_1b_stream_d24_steer.yaml
for f in "$STEER_CFG_8M1B" configs/esm650m_1b_stream_d24_steer.yaml \
         "$RUNS/esm8m_1b_stream_d24/checkpoints/glp_final.pt" \
         "$RUNS/esm650m_1b_stream_d24/checkpoints/glp_final.pt"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 1; }
done
log "preflight OK"

if [ -n "$WAIT_FOR_LOG" ]; then
  log "waiting for $WAIT_FOR_LOG to report ALL DONE (chain_8m1b.sh writes the alpha=0 slice)"
  while ! grep -q "ALL DONE" "$WAIT_FOR_LOG" 2>/dev/null; do sleep 120; done
  log "predecessor finished"
fi

# Per-family dir lists, filled as each family is launched, for the closing inventory.
ALLDIRS=()

# ------------------------------------------------------------ family 1: 8M, 1B-act GLP
# One job per rule: submit_huang_regime.sh runs a single GLP_SELECTION per invocation.
TAG=_8m1b_a7
OUT=runs/esm8m_1b_stream_d24_steer
for SEL in $RULES; do
  log "################ 8M-1B generation, rule=$SEL, alphas $ALPHAS"
  export GLP_SELECTION="$SEL" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
  export GLP_STEER_CONFIG="$STEER_CFG_8M1B" GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"
  run_stage "gen/8m1b/$SEL" --export=ALL scripts/launchers/submit_huang_regime.sh
done
unset GLP_SELECTION GLP_STEER_CONFIG GLP_TRAINED_RUN
DIRS=(); for SEL in $RULES; do DIRS+=("$OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}"); done
log "################ 8M-1B folding: ${DIRS[*]}"
run_stage "fold/8m1b" scripts/launchers/submit_fold_many.sh "${DIRS[@]}"
ALLDIRS+=("${DIRS[@]}")

# --------------------------------------------------------- family 2: 8M, 500M-act GLP
# submit_huang_regime.sh's own defaults ARE this protocol (config, trained run, eval dir,
# contrast), so only the grid knobs are set.
TAG=_a7
OUT=runs/uniref50_500m_4096_d24_steering
for SEL in $RULES; do
  log "################ 8M-500M generation, rule=$SEL, alphas $ALPHAS"
  export GLP_SELECTION="$SEL" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
  run_stage "gen/8m/$SEL" --export=ALL scripts/launchers/submit_huang_regime.sh
done
unset GLP_SELECTION
DIRS=(); for SEL in $RULES; do DIRS+=("$OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}"); done
log "################ 8M-500M folding: ${DIRS[*]}"
run_stage "fold/8m" scripts/launchers/submit_fold_many.sh "${DIRS[@]}"
ALLDIRS+=("${DIRS[@]}")

# ------------------------------------------------- family 3: ESM-2-650M, 100M-act GLP
# submit_gps0_650m.sh loops over GLP_RULES inside one allocation.
TAG=_650m_a7
OUT=runs/esm650m_100m_4096_d24_steer
log "################ 650M-100M generation, rules $RULES, alphas $ALPHAS"
export GLP_RULES="$RULES" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
run_stage "gen/650m-100m" --export=ALL scripts/launchers/submit_gps0_650m.sh
DIRS=(); for SEL in $RULES; do DIRS+=("$OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}"); done
log "################ 650M-100M folding: ${DIRS[*]}"
run_stage "fold/650m-100m" scripts/launchers/submit_fold_many.sh "${DIRS[@]}"
ALLDIRS+=("${DIRS[@]}")

# --------------------------------------------------- family 4: ESM-2-650M, 1B-act GLP
# Same host, layer 18, d=1280, 24 blocks and the SAME gravy contrast as family 3 -- so
# paired per init with it, differing ONLY in the GLP's training budget.
TAG=_650m1b_a7
OUT=runs/esm650m_1b_stream_d24_steer
log "################ 650M-1B generation, rules $RULES, alphas $ALPHAS"
export GLP_RULES="$RULES" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
export GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml GLP_OUT_DIR="$OUT"
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
run_stage "gen/650m-1b" --export=ALL scripts/launchers/submit_gps0_650m.sh
DIRS=(); for SEL in $RULES; do DIRS+=("$OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}"); done
log "################ 650M-1B folding: ${DIRS[*]}"
run_stage "fold/650m-1b" scripts/launchers/submit_fold_many.sh "${DIRS[@]}"
ALLDIRS+=("${DIRS[@]}")

# ------------------------------------------------------------------------- inventory
# The grid is only complete where alphas lists all seven values AND rows=560 (7 alphas x
# 2 arms x 2 directions x 20 inits). Read this before plotting: a cell short of 560 is a
# partial top-up, not a result.
log "################ inventory (want rows=560, folded=560, 7 alphas)"
for d in "${ALLDIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "ALL DONE"
