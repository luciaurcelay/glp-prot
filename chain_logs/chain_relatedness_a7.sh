#!/bin/bash
# Huang et al.'s own site rule on the seven-alpha grid, at all FOUR families.
#
# `docs/figures/alpha7_tradeoff_plane_{plddt,ptm}.png` draws host x prior-budget as a 2x2,
# with every arm swept over alphas 0,0.25,0.5,1,2,3,5. Every arm except one: `relatedness`
# -- Huang et al.'s Algorithm 1, the published rule this whole comparison is against --
# exists only for the 8M/500M family, and only as the OLD 3-alpha cell (0/1/5), untagged.
# So the baseline appears in one panel of four, on a different alpha grid from everything
# it is being compared with.
#
# This runs it for the three families that lack it AND re-runs it for 8M/500M on the seven
# alphas, so the four panels carry the same arm on the same grid. The 8M/500M cell is a new
# leaf (`..._relatedness_gravy_r8_t4_n20_a7`), not an overwrite: the untagged 3-alpha cell
# stays where it is and keeps backing whatever already cites it.
#
#   family            tag            config / checkpoint             submit script
#   8M   / 500M       _a7            submit_huang_regime.sh defaults submit_huang_regime.sh
#   8M   / 1B         _8m1b_a7       esm8m_1b_stream_d24             submit_huang_regime.sh
#   650M / 100M       _650m_a7       submit_gps0_650m.sh defaults    submit_gps0_650m.sh
#   650M / 1B         _650m1b_a7     esm650m_1b_stream_d24           submit_gps0_650m.sh
#
# The four invocations are copied from `chain_a7_fix.sh`, which produced the other three
# rules in these same leaves, so the new cells are paired per (direction, init) with them:
# same cell (R8xT4), same alphas, same n=20/direction, same contrasts, same held-out starts.
# ONLY the site rule differs. Both arms (naive / corrected) come out of each run.
#
# 560 rows per cell = 7 alphas x 2 arms x 2 directions x 20 inits. A cell short of that is
# a partial top-up, not a result.
#
# WHY IT WAITS. acc_debug is MaxSubmitJobsPU=1 and two chains are already in flight
# (chain_steerscope_probe.sh, chain_gps0_dose.sh). Three chains contending turns every
# stage into a 5-minute retry loop and risks one of them exhausting its retry budget, so
# this one blocks until both of those logs report ALL DONE. Override with WAIT_FOR= to
# skip the wait, or WAIT_TIMEOUT_MIN= to bound it.
#
#   nohup setsid bash chain_logs/chain_relatedness_a7.sh > chain_logs/rela7_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
RULES="relatedness"
CELL="8:4"
CELLTAG="r8_t4_n20"
ALPHAS="0,0.25,0.5,1,2,3,5"
NSEQ=20
STEER_CFG_8M1B=configs/esm8m_1b_stream_d24_steer.yaml

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.ra.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.ra.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.ra.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.ra.$$; return 1; fi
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
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; gen and fold both resume)"
}

# ------------------------------------------------------------------- preflight
export GLP_NSEQ="$NSEQ"
for f in "$STEER_CFG_8M1B" configs/esm650m_1b_stream_d24_steer.yaml \
         scripts/launchers/submit_huang_regime.sh scripts/launchers/submit_gps0_650m.sh \
         "$RUNS/esm8m_1b_stream_d24/checkpoints/glp_final.pt" \
         "$RUNS/esm650m_1b_stream_d24/checkpoints/glp_final.pt"; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The cells these are drawn beside. If the other rules are not there, the new arm has
# nothing to be compared with and the panel is not the figure this is for.
for d in runs/uniref50_500m_4096_d24_steering/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_a7 \
         runs/esm8m_1b_stream_d24_steer/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_8m1b_a7 \
         runs/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m_a7 \
         runs/esm650m_1b_stream_d24_steer/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b_a7; do
  [ -s "$d/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no a7 random cell at $d"; exit 1; }
done
log "preflight ok: configs, checkpoints, four a7 random cells"

# ------------------------------------------------------- wait out the other chains
WAIT_FOR="${WAIT_FOR-chain_logs/steerprobe_20261201_101507.log chain_logs/gps0dose_20261201_102520.log}"
WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-600}"
if [ -n "$WAIT_FOR" ]; then
  _waited=0
  for L in $WAIT_FOR; do
    while [ -f "$L" ] && ! grep -q "ALL DONE" "$L"; do
      [ "$_waited" -ge "$WAIT_TIMEOUT_MIN" ] && { log "WAIT TIMEOUT after ${_waited} min; proceeding anyway"; break 2; }
      [ $((_waited % 30)) -eq 0 ] && log "waiting for $(basename "$L") to report ALL DONE (${_waited} min)"
      sleep 60; _waited=$((_waited+1))
    done
    log "$(basename "$L"): done"
  done
fi

ALLDIRS=()

# --------------------------------------------------------- family 1: 8M, 500M-act GLP
# submit_huang_regime.sh's own defaults ARE this protocol (config, trained run, eval dir,
# contrast), so only the grid knobs are set -- and BOTH of config/checkpoint are left
# unset, which is what its §64 guard requires (state both or neither).
TAG=_a7
OUT=runs/uniref50_500m_4096_d24_steering
log "################ 8M-500M generation, rule=$RULES, alphas $ALPHAS"
export GLP_SELECTION="$RULES" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
run_stage "gen/8m/$RULES" --export=ALL scripts/launchers/submit_huang_regime.sh
ALLDIRS+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")
FOLD8=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")

# ------------------------------------------------------------ family 2: 8M, 1B-act GLP
TAG=_8m1b_a7
OUT=runs/esm8m_1b_stream_d24_steer
log "################ 8M-1B generation, rule=$RULES, alphas $ALPHAS"
export GLP_NAME_TAG="$TAG"
export GLP_STEER_CONFIG="$STEER_CFG_8M1B" GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"
run_stage "gen/8m1b/$RULES" --export=ALL scripts/launchers/submit_huang_regime.sh
unset GLP_SELECTION GLP_STEER_CONFIG GLP_TRAINED_RUN
ALLDIRS+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")
FOLD8+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")

# ------------------------------------------------- family 3: ESM-2-650M, 100M-act GLP
# submit_gps0_650m.sh loops over GLP_RULES and carries this family's defaults.
TAG=_650m_a7
OUT=runs/esm650m_100m_4096_d24_steer
log "################ 650M-100M generation, rules $RULES, alphas $ALPHAS"
export GLP_RULES="$RULES" GLP_CELLS="$CELL" GLP_ALPHAS="$ALPHAS" GLP_NAME_TAG="$TAG"
run_stage "gen/650m-100m" --export=ALL --time=01:45:00 scripts/launchers/submit_gps0_650m.sh
ALLDIRS+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")
FOLD650=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")

# --------------------------------------------------- family 4: ESM-2-650M, 1B-act GLP
TAG=_650m1b_a7
OUT=runs/esm650m_1b_stream_d24_steer
log "################ 650M-1B generation, rules $RULES, alphas $ALPHAS"
export GLP_NAME_TAG="$TAG"
export GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml GLP_OUT_DIR="$OUT"
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
run_stage "gen/650m-1b" --export=ALL --time=01:45:00 scripts/launchers/submit_gps0_650m.sh
ALLDIRS+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")
FOLD650+=("$OUT/steering_diffmean_hydro_hre_${RULES}_gravy_${CELLTAG}${TAG}")

# ---------------------------------------------------------------------------- folding
# 560 rows is ~50 min, so two cells fill a 2h allocation and four do not.
log "################ folding the two 8M cells: ${FOLD8[*]}"
run_stage "fold/8m" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${FOLD8[@]}"
log "################ folding the two 650M cells: ${FOLD650[*]}"
run_stage "fold/650m" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${FOLD650[@]}"

# -------------------------------------------------------------------------- inventory
log "################ inventory (want rows=560, folded=560, 7 alphas)"
for d in "${ALLDIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(python - "$d" <<'PY' 2>/dev/null
import csv, sys
try:
    rows = list(csv.DictReader(open(sys.argv[1] + "/expB_diffmean_gravy.csv")))
    print(" ".join(sorted({r["alpha"] for r in rows}, key=float)))
except Exception:
    print("")
PY
)
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a ]"
done
log "ALL DONE -- then: python scripts/plots/plot_alpha7_families.py (and --metric ptm)."
log "plot_alpha7_families.py prefers the TAGGED relatedness cell over the untagged"
log "3-alpha one automatically, so the 8M/500M panel switches to the seven-alpha grid"
log "the moment family 1 lands; its docstring note about relatedness existing for one"
log "family only is then stale and should be updated with the numbers."
