#!/bin/bash
# §59 + the GPS 2x2, at ESM-2-650M with the 1B-activation GLP, in a PROPORTIONAL masking
# cell: 10 rounds x 10% of L (T ~= 13 at the gravy held-out set's median L=134), instead of
# the fixed T=4 every cell on this branch has used.
#
# WHY THE CELL CHANGED. §59's contrast is targeted-vs-random correction at matched m, and
# with T=4 that contrast has a hard ceiling. `random` picking m of T overlaps the targeted
# choice by m^2/T in expectation, so the number of positions the two arms actually DISAGREE
# on is m(1 - m/T), maximised at m=T/2 with value T/4 -- ONE position per round at T=4, and
# in 1/6 of rounds `random` draws exactly the targeted pair. Compare the site axis, where
# the same rule works: T=4 of L~134 overlaps by 0.12 positions, i.e. near-disjoint, and
# that is where §29's +8.47 pLDDT lives. At T=4 a null at 650M would be indistinguishable
# from insufficient power, and §59.3 would write it up as "host-specific discard" -- a
# verdict that looks informative and is not. T=13 lifts the ceiling to 3.25.
#
# WHY m=3 AND NOT m=6. m=3 of 13 is 77% disagreement at a 23% dose; m=6 is 54% at 46%.
# §59 exists to drop the correction's toll, and at m~T/2 the toll barely moves, so the
# experiment would measure aim at a dose where its own motivation is invisible. The cost is
# ~39% less power than m=6 (2.31 vs 3.77 disagreeing positions per round).
#
# WHAT IS PAIRED AND WHAT IS NOT. All five cells share one contrast, one held-out start
# set, one budget and one host, so every comparison this chain is FOR is internal:
#   base (random|naive) -> GPS-base (random|corrected)   the correction's half
#   GPS-base -> GPS-0 (off_manifold|corrected)           the site selection's half
#   coff3 vs crnd3 at matched m=3                        §59's kill condition
# NOTHING here pairs against the r8_t4 _a7 grid: 10x10% is ~134 edits against its 32, so
# cross-cell reads would compare at matched budget where §13's GPS-D note requires matched
# efficacy. The _a7 cells are not a baseline for this chain.
#
# THE NAIVE ARM IS NOT REGENERATED for cells 3-5. It does not depend on --correct-selection
# (naive applies no correction at all), and yesterday's three n=2 smokes confirm it byte
# for byte: naive divergence was -0.0786/-0.1915 in all three. Hence --arms corrected
# there, which also halves their folding.
#
#   nohup setsid bash chain_logs/chain_s59_r10f10.sh > chain_logs/s59_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

CELL="10:10%"
CELLTAG="r10_f10_n20"
ALPHAS="0,1,5"
TAG=_650m1b
OUT=runs/esm650m_1b_stream_d24_steer
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
M=3

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.s59.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.s59.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.s59.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.s59.$$; return 1; fi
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
# The 650M+1B family's three paths, and the ONE thing that is not defaulted: the gravy
# contrast lives under the 650M-100M steering dir and is shared by both 650M families
# (same host, same layer 18, same d=1280). submit_gps0_650m.sh defaults to it, so it is
# not re-exported here -- but it IS checked, because the 8M default would be a d=320
# vector in a d=1280 space.
export GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT"
CONTRAST="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
for f in "$GLP_STEER_CONFIG" "$CONTRAST" "$GLP_TRAINED_RUN/checkpoints/glp_final.pt" \
         "$GLP_TRAINED_RUN/checkpoints/rep_statistics.pt" scripts/cluster/_cell_tag.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
log "preflight ok: config, contrast, checkpoint, scaler, cell-tag helper"

export GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG" GLP_NSEQ=20
DIRS=()

# ------------------------------------------------- stage 1: the 2x2 (base/GPS-base/GPS-0)
# Both mask rules in one allocation, both arms each: that is all four corners of
# docs/figures/ablation_2x3.png's plane at this cell. --correct-selection is left at `all`,
# so these two leaves carry NO corr tag and are the m=T reference cells 3-5 difference
# against.
log "################ stage 1: 2x2, rules random + off_manifold, both arms, alphas $ALPHAS"
export GLP_RULES="random off_manifold"
run_stage "gen/2x2" --export=ALL --time=01:30:00 scripts/cluster/submit_gps0_650m.sh
for SEL in random off_manifold; do
  DIRS+=("$OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}")
done

# ------------------------------------------- stages 2-4: §59's three correct-selection arms
# One job each: the wrapper loops over mask rules, not over correct-selection, so the three
# rules cannot share an allocation. All three sit on mask selection `random`, which isolates
# the repair axis from the site axis -- the same arrangement yesterday's smokes used.
export GLP_RULES="random"
for RULE in off_manifold on_manifold random; do
  case "$RULE" in
    off_manifold) CT="_coff${M}" ;;
    on_manifold)  CT="_con${M}" ;;
    random)       CT="_crnd${M}" ;;
  esac
  log "################ stage: correct-selection=$RULE m=$M (corrected arm only)"
  run_stage "gen/$RULE" --export=ALL --time=01:00:00 scripts/cluster/submit_gps0_650m.sh \
    --correct-selection "$RULE" --n-correct "$M" --arms corrected
  DIRS+=("$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}${CT}${TAG}")
done

# ----------------------------------------------------------------------- folding
log "################ folding ${#DIRS[@]} cells: ${DIRS[*]}"
run_stage "fold" --time=02:00:00 scripts/cluster/submit_fold_many.sh "${DIRS[@]}"

# ----------------------------------------------------------------------- inventory
# Cells 1-2 want 240 rows (3 alphas x 2 directions x 20 inits x 2 arms); cells 3-5 want
# 120, the corrected arm alone. A cell short of that is a partial run, not a result.
log "################ inventory (want rows=240 for the 2x2, 120 for the §59 arms)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "ALL DONE"
