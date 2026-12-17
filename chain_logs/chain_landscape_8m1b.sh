#!/usr/bin/env bash
# The selector landscape at the 1B prior: the thirteen rules that only exist at 500M.
#
# Why. `docs/figures/selector_forest.png` and its property companion rank fifteen-odd
# rules at ESM-2-8M, R8xT4 -- and every one of those cells is at the RETIRED 500M prior
# (plot_nu_tradeoff.py's RUNS, flagged in §83). Three rules were later rerun at the 1B
# prior for the a7 grid (random, relatedness, off_manifold); the other thirteen never
# were, so the landscape's shape and the project's quotable prior are two different
# figures. This closes that: same host, same cell, same alphas, same contrast, 1B prior.
#
# §64 is the trap this script is written around: GLP_STEER_CONFIG WITHOUT GLP_TRAINED_RUN
# silently keeps the 500M checkpoint, and the outputs come out byte-identical to the 500M
# ones under a 1B name. Both are exported on every rule below, and the inventory at the
# end diffs each new cell against its 500M twin -- an identical row count AND identical
# first-row gravy means the prior did not change and the cell is a fake.
#
#   nohup setsid bash chain_logs/chain_landscape_8m1b.sh \
#     > chain_logs/ls8m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

WAIT_FOR_LOG="${WAIT_FOR_LOG:-}"      # empty = start immediately
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
TRAIN_RUN=$RUNS/esm8m_1b_stream_d24
CKPT=$TRAIN_RUN/checkpoints/glp_final.pt
SCALER=$TRAIN_RUN/checkpoints/rep_statistics.pt
EVAL_DIR=$DATA/uniref50_100m/swissprot/processed

ALPHAS="0,0.25,0.5,1,2,3,5"
CELL="8:4"; CELLTAG="r8_t4_n20"
TAG=_8m1b_a7
STEER_CFG=configs/esm8m_1b_stream_d24_steer.yaml
STEER_OUT=runs/esm8m_1b_stream_d24_steer
OLD_OUT=runs/uniref50_500m_4096_d24_steering     # the 500M twins, for the fake check

# rule | extra flags | expected name suffix (before TAG). Order = the landscape's families.
# gain nu=0 and composite lam=1 carry no suffix: they ARE their family's parent cell.
JOBS=(
  "gain|                           |"
  "gain|--selection-nu 0.25        |_nu025"
  "gain|--selection-nu 0.5         |_nu05"
  "gain|--selection-nu 1           |_nu1"
  "gain|--selection-nu 2           |_nu2"
  "gain|--mask-prescreen 0.25      |_m025"
  "gain|--mask-prescreen 0.5       |_m05"
  "repair|                         |"
  "interaction|                    |"
  "composite|                      |"
  "composite|--selection-lambda 3  |_lam3"
  "composite|--selection-lambda 10 |_lam10"
  "edit_price|                     |"
)

log() { echo "[$(date +%F' '%T)] $*"; }

for f in "$CKPT" "$SCALER" "$STEER_CFG" "$EVAL_DIR"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 1; }
done
log "preflight OK — ${#JOBS[@]} rules to run at the 1B prior"

if [ -n "$WAIT_FOR_LOG" ]; then
  log "waiting for $WAIT_FOR_LOG to report ALL DONE"
  while ! grep -q "ALL DONE" "$WAIT_FOR_LOG" 2>/dev/null; do sleep 120; done
  log "predecessor finished"
fi

# acc_debug is MaxSubmitJobsPU=1, so every stage waits for the previous one to leave the
# queue before the next is submitted; a refusal is retried rather than dropped.
wait_for() {
  local jid="$1"
  while squeue -j "$jid" -h -o %T 2>/dev/null | grep -q .; do sleep 30; done
  sacct -j "$jid" -o State --parsable2 -n 2>/dev/null | head -1 | grep -q COMPLETED
}
run_stage() {
  local label="$1"; shift
  local tries=0 jid=""
  while [ $tries -lt 20 ]; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.ls8m1b.$$)" && [ -n "$jid" ] && break
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.ls8m1b.$$)" >&2
    sleep 60
  done
  [ -n "$jid" ] || { log "GAVE UP on $label"; return 1; }
  log "$label -> job $jid"; wait_for "$jid" || log "WARNING: $label not COMPLETED"
}

# ------------------------------------------------------- stage 1: generation, one per rule
DIRS=()
for spec in "${JOBS[@]}"; do
  IFS='|' read -r SEL FLAGS SUF <<<"$spec"
  SEL="$(echo "$SEL" | xargs)"; FLAGS="$(echo "$FLAGS" | xargs)"; SUF="$(echo "$SUF" | xargs)"
  NAME="hre_${SEL}_gravy_${CELLTAG}${SUF}${TAG}"
  DIRS+=("$STEER_OUT/steering_diffmean_hydro_${NAME}")
  if [ -s "$STEER_OUT/steering_diffmean_hydro_${NAME}/expB_diffmean_gravy.csv" ]; then
    log "################ SKIP $SEL $FLAGS — $NAME already has rows"; continue
  fi
  log "################ gen rule=$SEL flags='$FLAGS' -> $NAME"
  # shellcheck disable=SC2086
  run_stage "gen/$NAME" \
    --export=ALL,GLP_SELECTION="$SEL",GLP_CELLS="$CELL",GLP_ALPHAS="$ALPHAS",GLP_NAME_TAG="$TAG",GLP_STEER_CONFIG="$STEER_CFG",GLP_TRAINED_RUN="$TRAIN_RUN" \
    scripts/cluster/submit_huang_regime.sh $FLAGS
done

# ------------------------------------------------- stage 2: folding, batched under the 2h cap
# ~20 min a cell measured on the a7 chain, so four cells a job keeps each inside acc_debug.
BATCH=()
flush_fold() {
  [ ${#BATCH[@]} -eq 0 ] && return 0
  log "################ fold: ${BATCH[*]}"
  run_stage "fold/${#BATCH[@]}cells" scripts/cluster/submit_fold_many.sh "${BATCH[@]}"
  BATCH=()
}
for d in "${DIRS[@]}"; do
  [ -s "$d/fold_confidence.csv" ] && { log "SKIP fold $(basename "$d") — already folded"; continue; }
  BATCH+=("$d")
  [ ${#BATCH[@]} -eq 4 ] && flush_fold
done
flush_fold

# ------------------------------------------------------------------------- inventory
log "################ inventory (rows / folded / alphas / 500M-twin check)"
for d in "${DIRS[@]}"; do
  b=$(basename "$d"); twin="$OLD_OUT/${b%$TAG}"
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  same="(no 500M twin)"
  if [ -s "$twin/expB_diffmean_gravy.csv" ]; then
    if cmp -s "$d/expB_diffmean_gravy.csv" "$twin/expB_diffmean_gravy.csv"; then
      same="*** IDENTICAL TO 500M TWIN — §64 FAKE, the prior did not load ***"
    else same="differs from 500M twin OK"; fi
  fi
  log "  $b: rows=$n folded=$f alphas=[ $a] $same"
done
log "ALL DONE"
log "next: python scripts/plot_property_forest_selectors.py --runs $STEER_OUT"
log "      python scripts/plot_selector_forest.py            (same --runs once it takes one)"
