#!/bin/bash
# §63.1: the push as a PROBE. Score every residue, repair the worst, revert the rest.
#
# §63 (`chain_steerscope.sh`) widened the repair's candidate pool from the T=4 masked
# positions to all L by pushing every residue -- and the push STAYED. `corrected =
# clamped.clone()` means the L-m residues the correction did not pick go into the forward
# pass steered but unrepaired, so that cell is Huang-faithful full-protein steering with a
# targeted repair on top. Two things are moving at once there: the background is steered
# AND the repair is aimed freely.
#
# `--steer-scope probe` (run_steering.py:1039) separates them. The push still goes to all L
# so the prior can rank all L, but only three kinds of row survive into the override:
#   - the m repaired rows   -> steered, then corrected
#   - the T masked rows     -> steered, uncorrected unless also repaired
#   - everything else       -> ORIGINAL activation, reverted
# So `probe` and `all` share one candidate pool and one repair rule and differ only in what
# the background carries. That difference IS the cell.
#
# **The masked T are exempt from the revert, on purpose.** They are the only positions whose
# tokens are resampled this round. Reverting them too would leave the push reaching the
# decoder through context alone, and a null would then be a statement about there being no
# steered site for the LM head to read rather than about the repair's aim. Recorded here
# because it is the one place this cell deviates from "revert everything unselected", and
# it was a decision, not an oversight.
#
# Two cells, 650M + the 1B prior, R8xT4, gravy, alphas 0/1/5, n20, mask rule `random`
# throughout, m=4 to hold the repair budget identical to §63's cells and to the masked-scope
# reference:
#   _poff4   probe scope · repair the 4 highest-loss residues   <- the method under test
#   _prnd4   probe scope · repair 4 at random                   <- the aim control
#
# There is no probe analogue of §63's `_sall`: repairing every residue leaves nothing to
# revert, which is `--steer-scope all` exactly, and run_steering.py refuses the combination
# at parse time rather than writing a duplicate cell under a new name.
#
# The four corners this completes, all at m=4 except the masked reference:
#   push masked · repair those masked   = `_650m1b_a7`   (GPS-base, on disk)
#   push all    · repair 4 aimed/random = `_off4`/`_rnd4` (§63, on disk)
#   push probe  · repair 4 aimed/random = THESE TWO
#
# Read against §61: the between-run SD on a foldability contrast is 2.31 pLDDT, so judge the
# structure axis only if something clears ~2x that. The property axis (SD 0.047) is where a
# real effect would show first -- and here it is also the axis at risk, because `probe`
# strips the steered background that carries most of §63's push.
#
# ---------------------------------------------------------------- POSTMORTEM of §63's run
# chain_steerscope.sh built its fold paths from CELLTAG + GLP_NAME_TAG and left out the
# `--correct-selection` fragment that _cell_tag.sh's glp_corr_tag adds, so the real leaves
# were `..._n20_coff4_650m1b_off4` / `..._crnd4_650m1b_rnd4` while the chain looked for
# `..._n20_650m1b_off4`. Its inventory reported rows=0 for both, and submit_fold_many.sh
# exited on the first nonexistent path -- taking `_sall` down with it, which WAS at the
# name the chain predicted. All three generations were fine; they were folded out of band
# (job 49559280). This chain sources the helper instead of reproducing the fragment.
set -uo pipefail
cd "$(dirname "$0")/.."

CELLTAG="r8_t4_n20"
ALPHAS="0,1,5"
M=4
OUT=runs/esm650m_1b_stream_d24_steer
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.sp.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.sp.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.sp.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.sp.$$; return 1; fi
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

# shellcheck source=scripts/launchers/_cell_tag.sh
. scripts/launchers/_cell_tag.sh

for f in "$GLP_STEER_CONFIG" "$GLP_CONTRAST" \
         "$GLP_TRAINED_RUN/checkpoints/glp_final.pt" \
         "$GLP_TRAINED_RUN/checkpoints/rep_statistics.pt"; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The masked-scope cell and the two §63 all-scope cells these are read against must exist,
# or there is no contrast to read them into.
REF="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b_a7"
[ -s "$REF/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no masked reference at $REF"; exit 1; }
for t in coff4_650m1b_off4 crnd4_650m1b_rnd4; do
  d="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_${t}"
  [ -s "$d/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no §63 all-scope cell at $d"; exit 1; }
done
# `probe` must exist in this checkout, or argparse rejects the flag per-job and the chain
# burns its queue slots discovering that.
grep -q '"masked", "all", "probe"' scripts/run_steering.py \
  || { log "PREFLIGHT FAILED: --steer-scope probe not in run_steering.py"; exit 1; }
log "preflight ok: config, contrast, checkpoint, scaler, cell-tag helper, 3 reference cells, flag"

# ------------------------------------------------------------------- generation
DIRS=()
run_cell() {   # run_cell <tag> <time> <correct-selection>
  local tag="$1" tlim="$2" sel="$3"
  export GLP_NAME_TAG="_650m1b_$tag"
  # The leaf, built the way submit_huang_regime.sh builds it: celltag + corr tag + name tag.
  # Reproducing the corr fragment by hand is what cost §63 its folds.
  local leaf="steering_diffmean_hydro_hre_random_gravy_${CELLTAG}$(glp_corr_tag --correct-selection "$sel" --n-correct "$M")${GLP_NAME_TAG}"
  local dir="$OUT/$leaf"
  # RunLogger keys metrics/figures on the leaf alone, so an existing leaf means this run
  # would overwrite another cell's numbers -- and `--steer-scope` is NOT in the name, so an
  # all-scope cell and a probe cell can collide on one leaf without anything looking wrong.
  if [ -e "$dir" ]; then
    log "PREFLIGHT FAILED: $dir already exists; pick a different GLP_NAME_TAG rather than clobbering it"
    exit 1
  fi
  log "################ cell $tag -> $leaf"
  # --export=ALL because GLP_ALPHAS is comma-valued (the sbatch --export comma bug).
  run_stage "gen/$tag" --export=ALL --time="$tlim" \
    scripts/launchers/submit_gps0_650m.sh --steer-scope probe \
      --correct-selection "$sel" --n-correct "$M"
  DIRS+=("$dir")
}

# Same budget as §63's off4/rnd4: m=4 repaired rows per round, so the SDEdit pass is the
# same size and only the background differs. One hour each, as those two took ~20-26 min.
run_cell poff4 01:00:00 off_manifold
run_cell prnd4 01:00:00 random

# ------------------------------------------------------------------- folding
log "################ folding ${#DIRS[@]} cells: ${DIRS[*]}"
run_stage "fold" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]}"

# ------------------------------------------------------------------- inventory
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  s=$(python -c "import json,sys;j=json.load(open('$d/metrics/summary.json'));print(j.get('steer_scope'),j.get('correct_selection'),j.get('n_correct'))" 2>/dev/null)
  log "  $(basename "$d"): rows=$n folded=$f  [scope/sel/m: $s]"
done
log "ALL DONE -- no analysis script covers the scope axis yet; the four corners have to be"
log "read by hand against _650m1b_a7 (masked) and the two §63 all-scope cells."
