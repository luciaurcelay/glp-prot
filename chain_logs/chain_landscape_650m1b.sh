#!/usr/bin/env bash
# The selector landscape at the 1B prior, ESM-2-650M: the same thirteen missing rules.
#
# Companion to chain_landscape_8m1b.sh. Together they put all sixteen landscape rules at
# the 1B prior on BOTH hosts, so the foldability forest and the property forest can be
# drawn per host from one root instead of at the retired 500M prior.
#
# Two differences from the 8M chain, both measured rather than assumed:
#   - generation goes through submit_gps0_650m.sh, which carries this family's eval store
#     (GLP_EVAL_DIR_STEER defaults to esm650m_pilot_l18 -- the layer-18 store the existing
#     _650m1b_a7 cells used, so it is left at the default here too) and loops GLP_RULES.
#     One rule per invocation, because a rule's own flags ride "$@" and would otherwise be
#     applied to every rule in the loop.
#   - folding is TWO cells a job, not four. chain_relatedness_a7.sh records "560 rows is
#     ~50 min, so two cells fill a 2h allocation and four do not"; the measured a7 fold
#     jobs came in at 45 min for two. submit_fold_many.sh is resumable and writes its
#     leftovers to a resume file rather than dying, so an over-packed batch loses nothing
#     -- but the leftovers are not folded either, which is why the sweep at the end exists.
#
# The final sweep re-folds ANY cell of either host still missing fold_confidence.csv,
# including the 8M chain's, so a batch that ran out of wall time is picked up rather than
# silently leaving a half-folded landscape.
#
# §64 guard as in the 8M chain: GLP_STEER_CONFIG without GLP_TRAINED_RUN keeps the old
# checkpoint silently, so both are exported on every rule and the inventory cmp's each
# new cell against its 500M twin.
#
#   WAIT_FOR_LOG=chain_logs/ls8m1b_<stamp>.log \
#   nohup setsid bash chain_logs/chain_landscape_650m1b.sh \
#     > chain_logs/ls650m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

WAIT_FOR_LOG="${WAIT_FOR_LOG:-}"
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
TRAIN_RUN=$RUNS/esm650m_1b_stream_d24
CKPT=$TRAIN_RUN/checkpoints/glp_final.pt
SCALER=$TRAIN_RUN/checkpoints/rep_statistics.pt

ALPHAS="0,0.25,0.5,1,2,3,5"
# The budget is a knob, and it defaults SMALL. R8xT4 is ~24% of a ~135-residue protein
# and every rule there lands with foldability badly hit; R4xT2 is Huang et al.'s own
# solubility/GFP setting (8 edits, ~6% of L here) and §84 measured much better folding
# at that end. Override with GLP_CELL="8:4" to reproduce the large cell.
CELL="${GLP_CELL:-4:2}"
CELLTAG="r${CELL%%:*}_t${CELL##*:}_n20"
NALPHA=$(awk -F, '{print NF}' <<<"$ALPHAS")   # for the inventory's row-count assertion
TAG=_650m1b_a7
STEER_CFG=configs/esm650m_1b_stream_d24_steer.yaml
STEER_OUT=runs/esm650m_1b_stream_d24_steer
OLD_OUT=runs/uniref50_500m_4096_d24_steering
EIGHT_OUT=runs/esm8m_1b_stream_d24_steer     # swept for leftovers at the end

JOBS=(
  # The two reference rules FIRST. They exist at the 1B prior only at R8xT4, so the
  # thirteen rules below had nothing to be compared against in their own cell -- the
  # trade-off line of selector_forest.png is fitted with `random` among its rules.
  "random|                        |"
  "off_manifold|                  |"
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

for f in "$CKPT" "$SCALER" "$STEER_CFG"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 1; }
done
log "preflight OK — ${#JOBS[@]} rules at 650M / 1B prior"

if [ -n "$WAIT_FOR_LOG" ]; then
  log "waiting for $WAIT_FOR_LOG to report ALL DONE"
  while ! grep -q "] ALL DONE" "$WAIT_FOR_LOG" 2>/dev/null; do sleep 120; done
  log "predecessor finished"
fi

wait_for() {
  local jid="$1"
  while squeue -j "$jid" -h -o %T 2>/dev/null | grep -q .; do sleep 30; done
  sacct -j "$jid" -o State --parsable2 -n 2>/dev/null | head -1 | grep -q COMPLETED
}
run_stage() {
  local label="$1"; shift
  local tries=0 jid=""
  while [ $tries -lt 20 ]; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.ls650.$$)" && [ -n "$jid" ] && break
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.ls650.$$)" >&2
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
  # See the 8M chain: a comma-valued var on --export is split by sbatch itself, so
  # GLP_ALPHAS arrived as "0" and voided this chain's first run (2026-12-18). Export
  # here, pass only --export=ALL.
  export GLP_RULES="$SEL" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG" \
         GLP_STEER_CONFIG="$STEER_CFG" GLP_TRAINED_RUN="$TRAIN_RUN" GLP_OUT_DIR="$STEER_OUT"
  run_stage "gen/$NAME" --time=01:45:00 --export=ALL scripts/launchers/submit_gps0_650m.sh $FLAGS
done

# -------------------------------------------------------- stage 2: folding, TWO to a job
BATCH=()
flush_fold() {
  [ ${#BATCH[@]} -eq 0 ] && return 0
  log "################ fold: ${BATCH[*]}"
  run_stage "fold/${#BATCH[@]}cells" --time=02:00:00 \
    scripts/launchers/submit_fold_many.sh "${BATCH[@]}"
  BATCH=()
}
for d in "${DIRS[@]}"; do
  [ -s "$d/fold_confidence.csv" ] && { log "SKIP fold $(basename "$d") — already folded"; continue; }
  BATCH+=("$d")
  [ ${#BATCH[@]} -eq 2 ] && flush_fold
done
flush_fold

# ------------------------------- stage 3: sweep BOTH hosts for anything still unfolded
# An over-packed or wall-clocked batch leaves cells behind in a resume file that nothing
# reads. This is what reads it: everything with rows but no folding, two to a job, until
# a pass finds nothing left or stops making progress.
sweep_pass() {
  local left=() d
  for d in "$EIGHT_OUT"/steering_diffmean_hydro_hre_*_gravy_${CELLTAG}*_8m1b_a7 \
           "$STEER_OUT"/steering_diffmean_hydro_hre_*_gravy_${CELLTAG}*${TAG}; do
    [ -s "$d/expB_diffmean_gravy.csv" ] || continue
    [ -s "$d/fold_confidence.csv" ] && continue
    left+=("$d")
  done
  printf '%s\n' "${left[@]}"
}
for pass in 1 2 3 4 5 6 7 8 9 10; do
  mapfile -t LEFT < <(sweep_pass)
  [ "${#LEFT[@]}" -eq 0 ] && { log "sweep pass $pass: nothing unfolded"; break; }
  log "################ sweep pass $pass: ${#LEFT[@]} cell(s) unfolded"
  run_stage "sweep$pass" --time=02:00:00 \
    scripts/launchers/submit_fold_many.sh "${LEFT[@]:0:2}"
done

# ------------------------------------------------------------------------- inventory
log "################ inventory, BOTH hosts at the 1B prior"
BAD=0
for d in "$EIGHT_OUT"/steering_diffmean_hydro_hre_*_gravy_${CELLTAG}*_8m1b_a7 \
         "$STEER_OUT"/steering_diffmean_hydro_hre_*_gravy_${CELLTAG}*${TAG}; do
  [ -d "$d" ] || continue
  b=$(basename "$d"); twin="$OLD_OUT/${b%_8m1b_a7}"; twin="${twin%$TAG}"
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  same=""
  if [ -s "$twin/expB_diffmean_gravy.csv" ] \
     && cmp -s "$d/expB_diffmean_gravy.csv" "$twin/expB_diffmean_gravy.csv"; then
    same="*** IDENTICAL TO 500M TWIN — §64 FAKE ***"
  fi
  # Assert the row count, not "rows > 0": the only symptom of the --export comma bug is a
  # cell with 1/7 of its rows, and the first run reported those as fine. 20 starts x 2
  # directions x 2 arms x |alphas|.
  want=$(( 20 * 2 * 2 * NALPHA ))
  verdict="OK"
  [ "$n" -eq "$want" ] || { verdict="*** WRONG ROW COUNT: $n, expected $want — alpha grid truncated? ***"; BAD=$((BAD+1)); }
  log "  $b: rows=$n/$want folded=$f $same $verdict"
done
[ "$BAD" -eq 0 ] || log "################ $BAD CELL(S) BAD — do not analyse this grid"
log "ALL DONE"
log "next: the two forests, per host, off these roots"
