#!/bin/bash
# The dose grid (edit budget x alpha) on CHARGE and INSTABILITY, at both 1B-prior hosts.
#
# WHAT THIS IS FOR. `plot_so3_matched_budget.py` draws "foldability at equal property
# change": one path per arm over the edit budgets 10 rounds x {1, 2.5, 5, 10}% of L, with
# the matched-property tie read horizontally. It exists for **gravy only**, at 8M/1B and
# 650M/1B. The target figure is a 2x3 -- rows = host (8M, 650M), columns = property
# (gravy, charge, instability), everything on the 1B prior -- and four of its six panels
# have no data at all:
#
#   host        gravy             charge   instability
#   8M / 1B     on disk, folded   NEW      NEW
#   650M / 1B   on disk, folded   NEW      NEW
#
# Sixteen cells: 2 hosts x 2 properties x 4 budgets.
#
# RULE `random` ONLY. The figure's two arms are `random|naive` (the Huang-style default)
# and `random|corrected` (+ the GLP correction) -- both live in the SAME run dir, which is
# why one cell per budget suffices. GPS-0's `off_manifold` cells are NOT built here: §56
# has GPS-0 failing at 650M, `plot_so3_matched_budget.py` drops that arm for exactly that
# reason, and adding it would double a chain that is already 16 cells.
#
# SEVEN ALPHAS, not the dose grid's three. The gravy cells ran alphas 0/1/5 and the figure
# reads them at 5. Asked for the plane across alpha as well, so these cells carry the a7
# grid (`plot_alpha7_families.ALPHAS` plus 0): 0, 0.25, 0.5, 1, 2, 3, 5. That is **560 rows
# per cell** (7 alphas x 2 directions x 20 inits x 2 arms) against the gravy cells' 240, so
# the new panels are denser in alpha than the gravy one they sit beside -- read a
# cross-property comparison at the alphas gravy also has (0, 1, 5), or regenerate gravy.
# alpha=0 is zero BY CONSTRUCTION on the property axis: `steering_attributable` differences
# each arm against its own alpha=0 row. It is kept because the foldability axis at alpha=0
# is a real measurement (§51: the correction's foldability effect changes SIGN with alpha,
# so a plane read at one alpha is not the plane).
#
# PAIRING. Each (host, property) uses the same contrast, hence the same held-out starts,
# across all four budgets -- so the budget path is paired per init. It is NOT paired across
# properties: the three contrasts select different held-out proteins. Within-panel gaps are
# the comparable thing (the §61 between-run SD is 0.047 on the property axis and 2.31 pLDDT
# on the foldability one, and every cell here is a single seed).
#
#   nohup setsid bash chain_logs/chain_dose_3prop.sh > chain_logs/dose3prop_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
NSEQ=20
# The a7 grid plus the 0 anchor. Comma-valued, so every sbatch here needs --export=ALL
# (the project's recorded sbatch --export comma bug).
ALPHAS="0,0.25,0.5,1,2,3,5"
CELLS_ALL="10:1% 10:2.5% 10:5% 10:10%"

# Stated per host rather than left to the launcher's default, which is the 8M store
# for BOTH: that default is what killed the 650M charge cells on 2026-12-03 (they loaded
# uniref50_100m/.../activations_layer18.npy, a file the 8M store cannot have). The launcher
# now also checks the store against its config's layer.
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
EVAL8="$DATA/uniref50_100m/swissprot/processed"
EVAL650="$DATA/esm650m_pilot_l18/swissprot/processed"

CFG8=configs/esm8m_1b_stream_d24_steer.yaml
OUT8=runs/esm8m_1b_stream_d24_steer
CKPT8="$RUNS/esm8m_1b_stream_d24"
TAG8=_8m1b_prior1b

CFG650=configs/esm650m_1b_stream_d24_steer.yaml
OUT650=runs/esm650m_1b_stream_d24_steer
CKPT650="$RUNS/esm650m_1b_stream_d24"
TAG650=_650m1b
# The 650M contrasts live under the 100M-prior steer root (the contrast is a function of
# the HOST's activations, not of the prior), exactly as the gravy chain's CONTRAST650 does.
C650_ROOT="$RUNS/esm650m_100m_4096_d24_steer"
declare -A CONTRAST650=(
  [charge]="$C650_ROOT/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json"
  [instability]="$C650_ROOT/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json"
)
# 8M takes submit_huang_regime.sh's own per-property default (steering_crg), stated here so
# the preflight can check it rather than discovering it inside an allocation.
declare -A CONTRAST8=(
  [charge]="$RUNS/steering_crg/steering_diffmean_charge/charge_contrast.json"
  [instability]="$RUNS/steering_crg/steering_diffmean_instability/instability_contrast.json"
)

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.d3.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.d3.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.d3.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.d3.$$; return 1; fi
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

# Generation and folding both RESUME, so a 2h TIMEOUT is not a lost cell -- it is a cell
# that needs the same command again. 560 rows at 650M is near the acc_debug cap by the
# gravy timings (240 rows at r10/f10 was ~45 min), so this is the expected path there, not
# an error path. One retry; a cell still unfinished after two allocations is reported in
# the inventory and left for a human.
run_stage() {
  local label="$1"; shift
  local jid attempt
  for attempt in 1 2; do
    jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
    log "$label (attempt $attempt) -> job $jid"
    if wait_for "$jid"; then return 0; fi
    log "WARNING: $label not COMPLETED on attempt $attempt; resubmitting to resume"
  done
  log "WARNING: $label still not COMPLETED after two allocations (continuing)"
}

# The pair (mask_fraction set, n_mutations null) is the only thing that tells a fractional
# cell from a count cell after the fact: run_steering.py takes k = n_mutations when it is
# set, which is what made the recorded mask_fraction inert in every pre-§59 cell. Also
# checks the PROPERTY, because GLP_PROPERTY not reaching run_steering.py would write a
# gravy cell under a charge name.
# The property key in summary.json is `steered_property`, NOT `property` (there is no
# `property` key at all). The 2026-12-03 run of this chain aborted before its eight 650M
# stages on a gate that grepped the wrong name: the 8M cells were correct charge and
# instability cells all along. Read the keys with python so a missing key is an error
# rather than a silent grep miss.
assert_cell() {   # assert_cell <run-dir> <expected-fraction> <expected-property>
  local dir="$1" want="$2" prop="$3" verdict
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  verdict="$(python - "$ss" "$want" "$prop" <<'PY'
import json, sys
ss, want, prop = sys.argv[1], float(sys.argv[2]), sys.argv[3]
s = json.load(open(ss))
missing = [k for k in ("mask_fraction", "n_mutations", "mask_selection",
                       "steered_property") if k not in s]
if missing:
    print("summary.json has no " + ", ".join(missing)); raise SystemExit
if s["mask_fraction"] != want:
    print(f"records mask_fraction {s['mask_fraction']}, not {want}"); raise SystemExit
if s["n_mutations"] is not None:
    print(f"has n_mutations={s['n_mutations']} -- a count budget overrode the fraction"); raise SystemExit
if s["mask_selection"] != "random":
    print(f"is a {s['mask_selection']} cell, not random"); raise SystemExit
if s["steered_property"] != prop:
    print(f"is a {s['steered_property']} cell, not {prop} -- GLP_PROPERTY did not reach run_steering.py"); raise SystemExit
print("OK")
PY
)" || { log "GATE FAILED: could not read $ss"; return 1; }
  [ "$verdict" = "OK" ] || { log "GATE FAILED: $dir $verdict"; return 1; }
  log "gate ok: $(basename "$dir") is a fractional random $prop cell (mask_fraction $want)"
}

cell_dir() {   # cell_dir <out-dir> <property> <frac-label> <tag>
  local out="$1" prop="$2" f="$3" tag="$4"
  echo "$out/steering_diffmean_${prop}_hre_random_${prop}_r10_f${f}_n${NSEQ}${tag}"
}

# ------------------------------------------------------------------------ preflight
for f in "$CFG8" "$CFG650" scripts/launchers/_cell_tag.sh \
         scripts/launchers/submit_huang_regime.sh scripts/launchers/submit_gps0_650m.sh \
         scripts/launchers/submit_fold_many.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
for P in charge instability; do
  [ -s "${CONTRAST8[$P]}" ]   || { log "PREFLIGHT FAILED: no 8M $P contrast at ${CONTRAST8[$P]}"; exit 1; }
  [ -s "${CONTRAST650[$P]}" ] || { log "PREFLIGHT FAILED: no 650M $P contrast at ${CONTRAST650[$P]}"; exit 1; }
done
for C in "$CKPT8" "$CKPT650"; do
  [ -s "$C/checkpoints/glp_final.pt" ] || { log "PREFLIGHT FAILED: no 1B checkpoint at $C"; exit 1; }
done
# The gravy panels these two columns sit beside. If they are not folded there is no 2x3.
for SPEC in "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f10_n${NSEQ}${TAG8}" \
            "$OUT650/steering_diffmean_hydro_hre_random_gravy_r10_f10_n${NSEQ}${TAG650}"; do
  [ -s "$RUNS/${SPEC#runs/}/fold_confidence.csv" ] || [ -s "${SPEC}/fold_confidence.csv" ] \
    || log "WARNING: the gravy counterpart $SPEC looks unfolded"
done
for SPEC in "$EVAL8:4" "$EVAL650:18"; do
  D="${SPEC%:*}"; L="${SPEC##*:}"
  compgen -G "$D/shard_*/activations_layer$L.npy" >/dev/null \
    || { log "PREFLIGHT FAILED: $D holds no shard_*/activations_layer$L.npy"; exit 1; }
done
log "preflight ok: configs, both 1B checkpoints, four contrasts, launchers, both eval stores"

DIRS8=(); DIRS650=()

# ----------------------------------------------- stages 1-2: 8M/1B, 4 budgets per job
# Cheapest host first and it carries the gate: if --mask-fraction or GLP_PROPERTY does not
# reach run_steering.py under this config it fails here for ~1h of acc_debug instead of
# after the eight 650M allocations. The gravy chain did 3 cells x 240 rows in 16 min here;
# 4 x 560 is ~50 min, so 2h has margin.
# GLP_TRAINED_RUN is stated with GLP_STEER_CONFIG, never without: §64 is what happens
# otherwise -- submit_huang_regime.sh defaults the checkpoint to the 500M run and writes
# 500M cells under a 1B name. The launcher now refuses one without the other.
for P in charge instability; do
  log "################ stage: 8M/1B, property $P, cells $CELLS_ALL, rule random, both arms"
  export GLP_TRAINED_RUN="$CKPT8" GLP_STEER_CONFIG="$CFG8"
  export GLP_PROPERTY="$P" GLP_CONTRAST="${CONTRAST8[$P]}"
  export GLP_CELLS="$CELLS_ALL" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
  export GLP_NAME_TAG="$TAG8" GLP_SELECTION=random
  export GLP_EVAL_DIR_STEER="$EVAL8"
  run_stage "gen/8m1b/$P" --export=ALL --time=02:00:00 scripts/launchers/submit_huang_regime.sh
  for F in 1 2.5 5 10; do DIRS8+=("$(cell_dir "$OUT8" "$P" "$F" "$TAG8")"); done
done
assert_cell "$(cell_dir "$OUT8" charge 5 "$TAG8")" "0.05" "charge" \
  || { log "ABORTING before the 650M stages: the 8M cells are not what they claim to be"; exit 1; }

# ---------------------------------------------------------------------------- folding
# 560 rows is ~50 min by the gravy fold timings (240 rows was ~21 min), so TWO cells per
# 2h allocation, not three. submit_fold_many.sh stops cleanly and resumes, and run_stage
# retries once, so a cell that overruns is picked up rather than lost.
fold_in_pairs() {   # fold_in_pairs <label> <dirs...>
  local label="$1"; shift
  local i=0
  while [ "$#" -gt 0 ]; do
    i=$((i+1))
    log "################ folding $label batch $i: $1 ${2:-}"
    run_stage "fold/$label/$i" --time=02:00:00 scripts/launchers/submit_fold_many.sh "$1" ${2:+"$2"}
    shift; [ "$#" -gt 0 ] && shift
  done
}
# The 8M row is folded HERE, not at the end: it is the cheap half, it completes a row of
# the 2x3 on its own, and a fold-stage fault then surfaces after ~4 allocations instead of
# after the eight 650M generations. (The 2026-12-03 run left eight generated 8M cells with
# zero folded rows, because the chain aborted before ever reaching its folding section.)
fold_in_pairs 8m "${DIRS8[@]}"

# ------------------------------------- stages 3-10: 650M/1B, ONE budget per allocation
# ~105 min for 560 rows by the gravy timing (240 rows at r10 was ~45 min), and the cost is
# ten forward passes per sequence per round regardless of T, so the 1% cell is no cheaper
# than the 10% one. One cell per job at the 2h cap, with run_stage's resume retry.
unset GLP_CELLS GLP_SELECTION
export GLP_RULES="random"
export GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_STEER_CONFIG="$CFG650" GLP_TRAINED_RUN="$CKPT650"
export GLP_OUT_DIR="$OUT650" GLP_NAME_TAG="$TAG650"
export GLP_EVAL_DIR_STEER="$EVAL650"
for P in charge instability; do
  export GLP_PROPERTY="$P" GLP_CONTRAST="${CONTRAST650[$P]}"
  for CELL in $CELLS_ALL; do
    F="${CELL##*:}"; F="${F%\%}"
    log "################ stage: 650M/1B, property $P, cell $CELL, rule random"
    GLP_CELLS="$CELL" run_stage "gen/650m/$P/$CELL" --export=ALL --time=02:00:00 \
      scripts/launchers/submit_gps0_650m.sh
    D650="$(cell_dir "$OUT650" "$P" "$F" "$TAG650")"
    DIRS650+=("$D650")
    # Gate the FIRST 650M cell too. The 8M gate cannot catch a 650M-only fault: the
    # 2026-12-03 failure was the 650M eval store, which the 8M stage never touches, and it
    # cost an allocation per cell to discover eight times over.
    if [ -z "${GATED650:-}" ]; then
      GATED650=1
      assert_cell "$D650" "0.01" "$P" \
        || { log "ABORTING: the first 650M cell is not what it claims to be"; exit 1; }
    fi
  done
done

fold_in_pairs 650m "${DIRS650[@]}"

# -------------------------------------------------------------------------- inventory
# 560 rows per cell: 7 alphas x 2 directions x 20 inits x 2 arms.
log "################ inventory (want rows=560, folded=560 per cell)"
for d in "${DIRS8[@]}" "${DIRS650[@]}"; do
  p="$(basename "$(dirname "$d")")"
  case "$d" in *_charge_*) CSV="expB_diffmean_charge.csv" ;; *) CSV="expB_diffmean_instability.csv" ;; esac
  n=$(tail -n +2 "$d/$CSV" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  $p/$(basename "$d"): rows=$n folded=$f"
done
log "ALL DONE -- then: the 2x3 (rows = host, cols = property) off plot_so3_matched_budget.py,"
log "which needs a --property/--grid axis first: it is hardcoded to gravy via plot_matched_property."
