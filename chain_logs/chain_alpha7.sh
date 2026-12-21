#!/bin/bash
# The R8xT4 gravy 2x2 on a SEVEN-point alpha grid, at three GLP families.
#
# Why. Every reader descending from `adhoc_property_axis_hre.per_init_prop` hardcodes
# alpha=5 (line 70), so §56's 2x2 is an alpha=5 table. Reading the alpha=1 rows that were
# already on disk showed the contrasts do not agree between the two alphas -- the
# site-selection half (GPS-0 minus GPS-base) is +4.53 pLDDT* at 8M/alpha=1 and +0.58 ns at
# 8M/alpha=5, and -1.34 ns vs -3.69* at 650M-100M. Two points cannot say whether that is a
# trend in alpha or sampling noise at n=39. This job supplies the curve.
#
# Why three families and not two. The `off_manifold` rule ranks residues by the GLP's own
# density, so the prior's training budget is not a nuisance parameter -- it IS the
# selector. §56 compared an 8M host whose GLP saw 500M activations against a 650M host
# whose GLP saw 100M (loss 0.8713), and concluded the selection half does not transfer.
# The 1B-activation 650M GLP (loss 0.7491) was generated and folded on 2026-11-13 and
# never read; reading it moves the alpha=5 contrast from -3.69 pLDDT* to -2.51 [-5.46,
# +0.21], i.e. to a null. So "does not transfer to 650M" is partly confounded with "the
# 650M prior was undertrained", and the three families separate the two.
#
#   8M          GLP 500M act   runs/uniref50_500m_4096_d24_steering   tag _a7
#   650M-100M   GLP 100M act   runs/esm650m_100m_4096_d24_steer       tag _650m_a7
#   650M-1B     GLP 1B act     runs/esm650m_1b_stream_d24_steer       tag _650m1b_a7
#
# Alphas 0,0.25,0.5,1,2,3,5 -- the canonical Exp B grid, not a new invention. The grid is
# generated WHOLE under a new tag rather than topped up: alpha=0 is the per-init baseline
# that makes every gain steering-attributable, and submit_gps0_650m.sh documents that a
# different alpha grid changes the row count and breaks row pairing (§53.3). The §56 cells
# (tags _650m, _650m1b, and the untagged 8M ones) are left untouched, so their recorded
# numbers keep their provenance -- and since the new grid contains alpha=1 and alpha=5, it
# doubles as an independent replicate of them.
#
# Cost: 2 rules x 2 arms x 7 alphas x 40 inits = 1120 rows per family. §56 did 480 rows in
# 19 min and folded them in 21, so ~44 min generation and ~49 min folding per family, each
# inside acc_debug's 2h cap. Serial by necessity: acc_debug is MaxSubmitJobsPU=1.
#
#   nohup setsid bash chain_logs/chain_alpha7.sh > chain_logs/a7_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

ALPHAS="0,0.25,0.5,1,2,3,5"
CELL="8:4"
CELLTAG="r8_t4_n20"
RULES="random off_manifold"

RUNS_ROOT_DEFAULT=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA_ROOT_DEFAULT=/gpfs/scratch/bsc70/bsc070332/glp-prot-data

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.a7.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.a7.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.a7.$$)" >&2
    if [ "$tries" -ge 60 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.a7.$$; return 1; fi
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

# ---------------------------------------------------------------- family 1: ESM-2-8M
# submit_huang_regime.sh's own defaults ARE the 8M protocol (config, trained run, eval
# dir, contrast), so only the grid knobs are overridden. One job per rule: the script
# runs a single GLP_SELECTION per invocation.
TAG8=_a7
D8=runs/uniref50_500m_4096_d24_steering
for SEL in $RULES; do
  log "################ 8M generation, rule=$SEL, alphas $ALPHAS"
  run_stage "gen/8m/$SEL" \
    --export=ALL,GLP_SELECTION="$SEL",GLP_CELLS="$CELL",GLP_ALPHAS="$ALPHAS",GLP_NAME_TAG="$TAG8" \
    scripts/launchers/submit_huang_regime.sh
done
DIRS8=(); for SEL in $RULES; do
  DIRS8+=("$D8/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG8}")
done
log "################ 8M folding: ${DIRS8[*]}"
run_stage "fold/8m" scripts/launchers/submit_fold_many.sh "${DIRS8[@]}"

# ------------------------------------------------- family 2: ESM-2-650M, 100M-act GLP
# submit_gps0_650m.sh loops over GLP_RULES inside one allocation and resolves the 650M
# config, checkpoint, eval dir and contrast in one place.
TAG650=_650m_a7
D650=runs/esm650m_100m_4096_d24_steer
log "################ 650M-100M generation, rules $RULES, alphas $ALPHAS"
run_stage "gen/650m-100m" \
  --export=ALL,GLP_RULES="$RULES",GLP_CELLS="$CELL",GLP_ALPHAS="$ALPHAS",GLP_NAME_TAG="$TAG650" \
  scripts/launchers/submit_gps0_650m.sh
DIRS650=(); for SEL in $RULES; do
  DIRS650+=("$D650/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG650}")
done
log "################ 650M-100M folding: ${DIRS650[*]}"
run_stage "fold/650m-100m" scripts/launchers/submit_fold_many.sh "${DIRS650[@]}"

# --------------------------------------------------- family 3: ESM-2-650M, 1B-act GLP
# Same host, layer 18, d=1280, 24 blocks and the SAME gravy contrast -- so paired per
# init with family 2 and differing ONLY in the GLP's training budget.
TAG1B=_650m1b_a7
D1B=runs/esm650m_1b_stream_d24_steer
log "################ 650M-1B generation, rules $RULES, alphas $ALPHAS"
run_stage "gen/650m-1b" \
  --export=ALL,GLP_RULES="$RULES",GLP_CELLS="$CELL",GLP_ALPHAS="$ALPHAS",GLP_NAME_TAG="$TAG1B",GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml,GLP_OUT_DIR="$D1B",GLP_TRAINED_RUN="$RUNS_ROOT_DEFAULT/esm650m_1b_stream_d24" \
  scripts/launchers/submit_gps0_650m.sh
DIRS1B=(); for SEL in $RULES; do
  DIRS1B+=("$D1B/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG1B}")
done
log "################ 650M-1B folding: ${DIRS1B[*]}"
run_stage "fold/650m-1b" scripts/launchers/submit_fold_many.sh "${DIRS1B[@]}"

# ----------------------------------------------------------------------- inventory
log "################ inventory"
for d in "${DIRS8[@]}" "${DIRS650[@]}" "${DIRS1B[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "ALL DONE -- read with: python scripts/plots/plot_cell_tradeoff_by_alpha.py (needs the new tags wired in)"
