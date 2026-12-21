#!/bin/bash
# Is the plain-vs-a7 gap seed noise, or systematic?
#
# §61/§61.1 estimated the between-run SD of the GPS-vs-base contrast from two pairs that
# already existed on disk (plain 0/1/5 grid vs the seven-alpha `_a7` grid of the same
# cell): 2.31 pLDDT, 0.047 property. That estimate is only valid if the two members of a
# pair differ by the RNG stream alone. In both pairs the plain run came out ABOVE the a7
# run (+2.06 vs -1.02, +2.79 vs -0.66). At n=2 that is chance half the time -- but if it
# is systematic (something about running seven alphas, not the seed), then 2.31 is a
# between-PROTOCOL bias and every interval built on it is miscalibrated.
#
# This runs two more seeds of the PLAIN grid at the same cell. The read is simple:
#   - if seeds 1 and 2 scatter around the existing seed-0 plain run and the a7 run sits
#     outside that scatter, the gap is systematic and §61.1's SD must be rebuilt from
#     plain-vs-plain pairs only;
#   - if they scatter widely enough to cover the a7 run too, it is seed noise and the
#     existing estimate stands (and gains two more draws).
#
# Cell: 650M + the 1B GLP, r8xT4, gravy, alphas 0/1/5, n20, mask rule `random` ONLY.
# `random` is the whole cell because GPS is defined without the site-selection axis
# (§62): the contrast under test is corrected-vs-naive at matched sites. Both arms run
# in one job -- run_steering.py refuses `--arms corrected` in clamp mode, and for the
# right reason here: §61 measured the two arms moving in OPPOSITE directions between
# runs, so Var(corrected - naive) = Var(c) + Var(n) - 2Cov is LARGER than either arm's,
# and fixing the naive arm would understate exactly the term being measured.
set -uo pipefail
cd "$(dirname "$0")/.."

CELLTAG="r8_t4_n20"
ALPHAS="0,1,5"
OUT=runs/esm650m_1b_stream_d24_steer
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
SEEDS="1 2"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.seed.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.seed.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.seed.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.seed.$$; return 1; fi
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
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; both stages resume)"
}

# ------------------------------------------------------------------- preflight
export GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT"
export GLP_CONTRAST="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
export GLP_RULES="random"
export GLP_CELLS="8:4"
export GLP_ALPHAS="$ALPHAS"
export GLP_NSEQ=20

for f in "$GLP_STEER_CONFIG" "$GLP_CONTRAST" \
         "$GLP_TRAINED_RUN/checkpoints/glp_final.pt" \
         "$GLP_TRAINED_RUN/checkpoints/rep_statistics.pt" scripts/launchers/_cell_tag.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The seed-0 plain run this is read against must already be there, or the comparison has
# no centre.
BASE="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b"
[ -s "$BASE/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no seed-0 run at $BASE"; exit 1; }
log "preflight ok: config, contrast, checkpoint, scaler, cell-tag helper, seed-0 run"

# ------------------------------------------------------------------- generation
DIRS=()
for S in $SEEDS; do
  export GLP_NAME_TAG="_650m1b_s${S}"
  log "################ seed $S -> leaf hre_random_gravy_${CELLTAG}${GLP_NAME_TAG}"
  # --export=ALL because GLP_ALPHAS is comma-valued: sbatch --export=VAR=a,b truncates at
  # the first comma (recorded in the project memory as the sbatch --export comma bug).
  run_stage "gen/seed$S" --export=ALL --time=01:00:00 \
    scripts/launchers/submit_gps0_650m.sh --seed "$S"
  DIRS+=("$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}${GLP_NAME_TAG}")
done

# ------------------------------------------------------------------- folding
log "################ folding ${#DIRS[@]} cells: ${DIRS[*]}"
run_stage "fold" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]}"

# ------------------------------------------------------------------- inventory
# 240 rows per cell: 3 alphas x 2 directions x 20 inits x 2 arms. Anything less is a
# partial run, not a draw.
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "ALL DONE"
