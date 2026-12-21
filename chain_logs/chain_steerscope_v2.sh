#!/bin/bash
# §63/§63.1 RERUN, after the plumbing fix. Five cells, and three hash gates.
#
# ---------------------------------------------------------------- WHY THIS EXISTS
# §63's three cells and §63.1's two came out with BYTE-IDENTICAL `sequence` columns, and
# `_sall` was identical (240/240) to the pre-existing masked cell
# `..._random_gravy_r8_t4_n20_650m1b`. The axis never moved. `--steer-scope` was parsed
# (run_steering.py:2710), validated (:2783-2798) and written into summary.json (:3031), but
# NO call site passed `steer_scope=` to masked_gibbs_generate, so the default "masked"
# applied always and the §63 branch at :1040-1160 was dead code that had never once
# executed. Fixed at the one call site that forwards the §59 correction args.
#
# `--correct-selection` was inert in those cells for a SECOND, independent reason: under
# the masked path at R8xT4 with --n-correct 4, m=4 of T=4 trips `n_correct >= n_all`, which
# is "correct everything" (§59.5). So even with the scope fix, a masked cell at m=T cannot
# show a selection effect -- only `all`/`probe`, where the pool is L (~134), can.
#
# ---------------------------------------------------------------- THE GATES
# The old chain checked rows and folds, both of which were fine, and reported ALL DONE on
# five copies of one cell. Rows are not evidence that a flag bit. Only output is. So:
#   G1  sall2   != the masked reference      -> `--steer-scope all` reaches the loop
#   G2  rnd4v2  != sall2                     -> `--correct-selection` bites under all-scope
#   G3  prnd4v2 != rnd4v2                    -> `probe` differs from `all` at matched repair
# Each gate runs the moment its cell lands and ABORTS the chain on identity. One wasted
# cell instead of five plus folds. Identity is tested on the `sequence` column, because
# summary.json records the flag it was ASKED for, not the one it used -- that is exactly
# how §63, §63.1 and §64 all got through.
#
# ---------------------------------------------------------------- THE CELLS (new tags)
# The old leaves stay on disk; they are the evidence for the postmortem and must not be
# clobbered. Everything here carries a `_v2` tag.
#   _sall2    all   scope · repair every residue   (§63's _sall)
#   _off4v2   all   scope · repair 4 highest-loss  (§63's _off4)
#   _rnd4v2   all   scope · repair 4 at random     (§63's _rnd4, the aim control)
#   _poff4v2  probe scope · repair 4 highest-loss  (§63.1's _poff4, the method under test)
#   _prnd4v2  probe scope · repair 4 at random     (§63.1's _prnd4, the aim control)
#
# The four corners, read against `_650m1b_a7` (push masked · repair masked, on disk).
#
# Judge against §61/§62: between-run SD 2.31 pLDDT and a MEASURED three-seed range of
# 2.9 pLDDT on the correction contrast, single seed per cell -- so the foldability axis
# needs ~2x that to say anything. The property axis (SD 0.047) answers in one cell, and it
# is also the axis at risk: `probe` strips the steered background that carries most of
# `all`'s push.
#
# NOTE ON A REMAINING GAP: `corr_rank_fn` (the per-round density-SD diagnostic the §63
# branch calls at :1078 and :1148) still has NO recorder at any call site, so these cells
# will not carry that column. It is a missing diagnostic, not a wrong number, and wiring it
# would mean inventing a metrics column mid-chain. Left deliberately.
#
# §63.1's first job TIMEOUTed at 108/240 rows in 66 min while its siblings did 240 in
# ~22 min, on byte-identical output -- a cold-start artifact (first job of the chain, cold
# FS cache on the 650M weights), not real work. Budgeted 01:30:00 per cell anyway.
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
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.v2.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.v2.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.v2.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.v2.$$; return 1; fi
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

# Hash of the sequence column, order-independent (a multiset), so a different row ORDER
# between cells cannot fake a difference.
seqhash() {
  python - "$1" <<'PY'
import csv, hashlib, sys
try:
    rows = list(csv.DictReader(open(sys.argv[1])))
except Exception:
    print("MISSING 0"); raise SystemExit
h = hashlib.md5("".join(sorted(r["sequence"] for r in rows)).encode()).hexdigest()[:12]
print(h, len(rows))
PY
}

# gate <name> <must-differ-from-dir> <this-dir>
gate() {
  local name="$1" a="$2" b="$3"
  local ha hb
  ha="$(seqhash "$a/expB_diffmean_gravy.csv")"
  hb="$(seqhash "$b/expB_diffmean_gravy.csv")"
  log "  gate $name: $(basename "$a")=[$ha]  $(basename "$b")=[$hb]"
  if [ "${ha%% *}" = "${hb%% *}" ]; then
    log "GATE $name FAILED: byte-identical sequence columns -- the flag did NOT reach the"
    log "  generation loop. This is §63's failure repeating; do NOT fold or analyse these."
    log "  Check that masked_gibbs_generate is actually receiving steer_scope=."
    exit 3
  fi
  log "  gate $name ok: the cells differ, so the flag bit"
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

REF="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b_a7"
[ -s "$REF/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no masked reference at $REF"; exit 1; }
# G1 compares against the 3-alpha masked cell, not the 7-alpha `_a7` one: a different alpha
# grid is a different RNG stream, so `_a7` would differ for a reason unrelated to scope and
# the gate would pass on nothing. This is the cell §63's `_sall` turned out to BE.
MASKED3="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b"
[ -s "$MASKED3/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no 3-alpha masked cell at $MASKED3"; exit 1; }

# THE FIX ITSELF must be in this checkout. Without it every cell below is another copy of
# the masked baseline and the gates would catch it one cell in -- but there is no reason to
# spend that cell.
grep -q 'steer_scope=args.steer_scope' scripts/run_steering.py \
  || { log "PREFLIGHT FAILED: run_steering.py does not pass steer_scope= to masked_gibbs_generate"; exit 1; }
grep -q '"masked", "all", "probe"' scripts/run_steering.py \
  || { log "PREFLIGHT FAILED: --steer-scope choices missing"; exit 1; }
log "preflight ok: config, contrast, checkpoint, scaler, helper, masked refs (3-alpha + a7), THE FIX"

# ------------------------------------------------------------------- generation
DIRS=()
cell_dir() {  # cell_dir <tag> <correct-selection>
  echo "$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}$(glp_corr_tag --correct-selection "$2" --n-correct "$M")_650m1b_$1"
}

run_cell() {  # run_cell <tag> <scope> <correct-selection> [extra sel args...]
  local tag="$1" scope="$2" sel="$3"; shift 3
  export GLP_NAME_TAG="_650m1b_$tag"
  local dir
  dir="$(cell_dir "$tag" "$sel")"
  if [ -e "$dir" ]; then
    log "PREFLIGHT FAILED: $dir already exists; pick a different tag rather than clobbering it"
    exit 1
  fi
  log "################ cell $tag -> $(basename "$dir")  [scope=$scope sel=$sel]"
  # --export=ALL because GLP_ALPHAS is comma-valued (the sbatch --export comma bug).
  run_stage "gen/$tag" --export=ALL --time=01:30:00 \
    scripts/launchers/submit_gps0_650m.sh --steer-scope "$scope" \
      --correct-selection "$sel" "$@"
  DIRS+=("$dir")
}

# `all` + `--correct-selection all` repairs every residue, so --n-correct is meaningless
# there and run_steering refuses `probe` with `all` at parse time. Hence sall2 passes no m.
run_cell sall2 all all
gate G1 "$MASKED3" "$(cell_dir sall2 all)"

run_cell rnd4v2 all random --n-correct "$M"
gate G2 "$(cell_dir sall2 all)" "$(cell_dir rnd4v2 random)"

run_cell prnd4v2 probe random --n-correct "$M"
gate G3 "$(cell_dir rnd4v2 random)" "$(cell_dir prnd4v2 random)"

# Both gates passed, so the two flags reach the loop. The two aimed cells are the method
# under test and need no further gate -- off_manifold vs random at matched m IS the result,
# and an identity there would be a finding, not a bug.
run_cell off4v2  all   off_manifold --n-correct "$M"
run_cell poff4v2 probe off_manifold --n-correct "$M"

# ------------------------------------------------------------------- folding
log "################ folding ${#DIRS[@]} cells in two allocations"
run_stage "fold/a" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]:0:3}"
run_stage "fold/b" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]:3}"

# ------------------------------------------------------------------- inventory
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  s=$(python -c "import json;j=json.load(open('$d/metrics/summary.json'));print(j.get('steer_scope'),j.get('correct_selection'),j.get('n_correct'))" 2>/dev/null)
  log "  $(basename "$d"): rows=$n folded=$f  [asked for: $s]  seq=[$(seqhash "$d/expB_diffmean_gravy.csv")]"
done
# The full hash matrix, including the masked baselines, because "all five distinct" is the
# claim the old chain could not make and the only one that licenses reading the corners.
log "################ hash matrix (all must be distinct, and distinct from masked)"
for d in "$MASKED3" "$REF" "${DIRS[@]}"; do
  log "  $(basename "$d"): [$(seqhash "$d/expB_diffmean_gravy.csv")]"
done
log "ALL DONE -- no analysis script covers the scope axis; read the four corners by hand"
log "against _650m1b_a7 (push masked) and the 3-alpha masked cell. Notebook §63/§63.1."
