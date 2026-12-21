#!/bin/bash
# The 1% budget: a fourth, cheaper point on c2/c1's dose curves, at both 1B-prior hosts.
#
# WHY. The dose grid is 10 rounds x {2.5, 5, 10}% of L, i.e. ~35 / 68 / 137 edits at the
# gravy held-out set (38 inits, median L=134). Every arm's curve slopes DOWN to the right
# over that span -- more edits, less structure -- and the matched-property read is anchored
# on the CHEAPEST cell, because that is where the corrected arm's budget saving is largest.
# So the whole read leans on the left end of a curve that has no point to its left. 1% adds
# that point, for all three arms in panels b and c.
#
# IT IS A DISTINCT CELL, CHECKED. k = max(1, round(frac * L)) per protein, so a fraction
# small enough to round to the same k as its neighbour would silently duplicate the 2.5%
# cell. Measured on the actual 38 held-out inits: 1% gives k 1-2 (mean 1.29, ~13 edits over
# 10 rounds) against 2.5%'s k 2-5 (mean 3.47, ~35 edits), and the two differ for 38/38.
# No protein collapses. At k=1 the site rule is still meaningful -- `off_manifold` takes
# the single highest-loss residue, `random` takes one at random -- it is just the smallest
# non-trivial version of the choice, which is the point of adding it.
#
# FOUR CELLS, each carrying BOTH arms (the `random` cell gives the baseline AND the
# correction; the `off_manifold` cell gives GPS-0):
#   8M/1B    `_8m1b_prior1b`  random, off_manifold
#   650M/1B  `_650m1b`        random, off_manifold
# Leaves `..._gravy_r10_f1_n20<tag>`.
#
# AFTER IT LANDS: add ("1%", "r10_f1_n20", 13) to CELLS in scripts/plots/plot_c1_property.py --
# both c1 and c2 import that list, so one edit moves both figures. 13 is frac*134*10, the
# convention the other three entries use; the REALISED budget is ~13 too (mean k 1.29).
#
# QUEUE. acc_debug is MaxSubmitJobsPU=1. This waits on the scope rerun rather than
# contending with it; override with WAIT_FOR= / WAIT_TIMEOUT_MIN=.
set -uo pipefail
cd "$(dirname "$0")/.."

NSEQ=20
ALPHAS="0,1,5"
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
CFG8=configs/esm8m_1b_stream_d24_steer.yaml
CFG650=configs/esm650m_1b_stream_d24_steer.yaml
OUT8=runs/esm8m_1b_stream_d24_steer
OUT650=runs/esm650m_1b_stream_d24_steer
TAG8=_8m1b_prior1b
TAG650=_650m1b
CONTRAST650="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.f1.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.f1.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.f1.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.f1.$$; return 1; fi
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

# A fractional cell is told from a count cell only after the fact, by the PAIR
# (mask_fraction set, n_mutations null): run_steering.py takes k = n_mutations when set,
# which is what made the recorded mask_fraction inert in every pre-§59 cell.
assert_fractional() {   # assert_fractional <run-dir> <expected-fraction> <expected-rule>
  local dir="$1" want="$2" rule="$3"
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  grep -q "\"mask_fraction\": $want" "$ss" || { log "GATE FAILED: $dir does not record mask_fraction $want"; return 1; }
  grep -q '"n_mutations": null' "$ss" || { log "GATE FAILED: $dir has a non-null n_mutations -- a count budget overrode the fraction"; return 1; }
  grep -q "\"mask_selection\": \"$rule\"" "$ss" || { log "GATE FAILED: $dir is not a $rule cell"; return 1; }
  log "gate ok: $(basename "$dir") is a fractional $rule cell (mask_fraction $want)"
}

# The 1% cell must not reproduce its 2.5% neighbour. The length check above says it cannot
# in principle; this says it did not in fact, which is the only form of that claim worth
# having after §63 and §64.
assert_distinct() {     # assert_distinct <new-dir> <neighbour-dir>
  local a="$1" b="$2" h1 h2
  for d in "$a" "$b"; do
    [ -s "$d/expB_diffmean_gravy.csv" ] || { log "gate skipped: no csv at $d"; return 0; }
  done
  h1="$(python -c "
import csv,hashlib,sys
r=list(csv.DictReader(open('$a/expB_diffmean_gravy.csv')))
print(hashlib.md5(''.join(sorted(x['sequence'] for x in r)).encode()).hexdigest()[:12])")"
  h2="$(python -c "
import csv,hashlib,sys
r=list(csv.DictReader(open('$b/expB_diffmean_gravy.csv')))
print(hashlib.md5(''.join(sorted(x['sequence'] for x in r)).encode()).hexdigest()[:12])")"
  if [ "$h1" = "$h2" ]; then
    log "GATE FAILED: $(basename "$a") is byte-identical to $(basename "$b") -- the"
    log "  fraction did not change the realised budget. Do not fold or plot it."
    return 1
  fi
  log "gate ok: $(basename "$a") [$h1] differs from its 2.5% neighbour [$h2]"
}

# ------------------------------------------------------------------- wait for the queue
WAIT_FOR="${WAIT_FOR-$(ls -t chain_logs/scopev2_*.log 2>/dev/null | head -1)}"
WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-600}"
if [ -n "$WAIT_FOR" ] && [ -e "$WAIT_FOR" ]; then
  waited=0
  while ! grep -q "ALL DONE" "$WAIT_FOR" 2>/dev/null; do
    # A chain that aborted on a gate never prints ALL DONE; stop waiting on a corpse.
    if grep -qE "GATE .* FAILED|PREFLIGHT FAILED" "$WAIT_FOR" 2>/dev/null; then
      log "$(basename "$WAIT_FOR") aborted on a gate; proceeding anyway (the queue is free)"
      break
    fi
    [ "$waited" -ge "$WAIT_TIMEOUT_MIN" ] && { log "timed out waiting for $WAIT_FOR"; break; }
    log "waiting for $(basename "$WAIT_FOR") to finish ($waited min)"
    sleep 1800; waited=$((waited+30))
  done
  log "$(basename "$WAIT_FOR"): clear"
fi

# ------------------------------------------------------------------- preflight
for f in "$CFG8" "$CFG650" "$CONTRAST650" \
         "$RUNS/esm8m_1b_stream_d24/checkpoints/glp_final.pt" \
         "$RUNS/esm650m_1b_stream_d24/checkpoints/glp_final.pt"; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The 2.5% neighbours must exist: they are what the new point is gated against and what it
# extends. All four were folded by chain_gps0_dose.sh.
for d in "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n${NSEQ}${TAG8}" \
         "$OUT8/steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n${NSEQ}${TAG8}" \
         "$OUT650/steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n${NSEQ}${TAG650}" \
         "$OUT650/steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n${NSEQ}${TAG650}"; do
  [ -s "$d/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no 2.5% neighbour at $d"; exit 1; }
done
log "preflight ok: configs, both 1B checkpoints, contrast, four 2.5% neighbours"

DIRS=()

# ----------------------------------------------- 8M/1B first: cheap, and it carries a gate
# GLP_TRAINED_RUN stated explicitly -- naming the config alone is what made November's
# "8m1b" cells 500M cells (§64), and submit_huang_regime.sh now exits 2 on a half-stated
# pair anyway.
export GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"
export GLP_STEER_CONFIG="$CFG8" GLP_PROPERTY=gravy
export GLP_OUT_DIR="$OUT8"
export GLP_CELLS="10:1%" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG8"
unset GLP_CONTRAST
for SEL in random off_manifold; do
  log "################ 8M/1B, cell 10:1%, rule $SEL, both arms"
  # --export=ALL because GLP_ALPHAS is comma-valued (the recorded sbatch --export bug).
  GLP_SELECTION="$SEL" run_stage "gen/8m1b/$SEL" --export=ALL --time=01:00:00 \
    scripts/launchers/submit_huang_regime.sh
  DIRS+=("$OUT8/steering_diffmean_hydro_hre_${SEL}_gravy_r10_f1_n${NSEQ}${TAG8}")
done
assert_fractional "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f1_n${NSEQ}${TAG8}" "0.01" "random" \
  || { log "ABORTING before the 650M stages"; exit 1; }
assert_distinct "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f1_n${NSEQ}${TAG8}" \
                "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n${NSEQ}${TAG8}" \
  || { log "ABORTING: the 1% cell reproduces the 2.5% one"; exit 1; }

# ----------------------------------------------------------------- 650M/1B, one per job
export GLP_STEER_CONFIG="$CFG650"
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT650"
export GLP_CONTRAST="$CONTRAST650"
export GLP_NAME_TAG="$TAG650"
export GLP_CELLS="10:1%"
for SEL in random off_manifold; do
  log "################ 650M/1B, cell 10:1%, rule $SEL, both arms"
  GLP_RULES="$SEL" run_stage "gen/650m/$SEL" --export=ALL --time=01:45:00 \
    scripts/launchers/submit_gps0_650m.sh
  DIRS+=("$OUT650/steering_diffmean_hydro_hre_${SEL}_gravy_r10_f1_n${NSEQ}${TAG650}")
done

# ------------------------------------------------------------------------------ folding
log "################ folding ${#DIRS[@]} cells in two allocations"
run_stage "fold/a" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]:0:2}"
run_stage "fold/b" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]:2}"

# ---------------------------------------------------------------------------- inventory
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  k=$(python -c "
import csv
import numpy as np
r=list(csv.DictReader(open('$d/expB_diffmean_gravy.csv')))
v=[float(x['sites_edits']) for x in r if x.get('sites_edits') not in (None,'')]
print(f'mean sites_edits {np.mean(v):.1f}' if v else 'sites_edits n/a')" 2>/dev/null)
  log "  $(basename "$d"): rows=$n folded=$f  [$k]"
done
log "ALL DONE -- then add (\"1%\", \"r10_f1_n20\", 13) to CELLS in scripts/plots/plot_c1_property.py"
log "(c1 and c2 both import that list) and rerun plot_c1_property.py + plot_matched_property.py."
