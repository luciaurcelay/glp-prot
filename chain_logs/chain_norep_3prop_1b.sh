#!/bin/bash
# The MASKING SCHEDULE A/B at the 1B prior, part 2: CHARGE and INSTABILITY, both hosts.
#
# WHAT THIS CLOSES. chain_norep_gravy_1b.sh ran this A/B on gravy at both 1B hosts on
# 2026-12-08 (8 cells, 240/240 folded each). Its header says charge and instability wait
# for their control arm, which did not exist then. It does now: chain_dose_3prop.sh plus
# chain_resume_20261208.sh finished all sixteen with-replacement cells, 560/560 folded at
# both hosts, on 2026-12-08 04:19. This adds the without-replacement arm for the other two
# properties, which makes the A/B a 2x3 (hosts x properties) instead of a 2x1.
#
# ALPHA GRID: THE SEVEN, NOT THE THREE. This is the one place this chain MUST differ from
# the gravy one, and getting it wrong would silently unpair the whole thing. The gravy
# control cells carry 240 rows on alphas {0,1,5}; the 2026-12-04/07 charge and instability
# cells carry 560 rows on {0,0.25,0.5,1,2,3,5}. An A/B has to be read at the alphas its
# control has, so these cells are generated on the a7 grid and come out at 560 rows, not
# 240 -- and every budget below is scaled from the MEASURED a7 timings in
# chain_logs/dose3prop_relaunch_20261207.log, not from the gravy chain's 240-row ones.
#
# COVERAGE, NOT BUDGET -- and this is now measured rather than predicted. The 2026-12-08
# gravy cells reproduce the §38.1 coverage table to three decimals (rep 0.090 / 0.226 /
# 0.401 / 0.650, norep 0.093 / 0.253 / 0.495 / 0.990 at r10 x {1, 2.5, 5, 10}% of L), so
# `sites_coverage` is trustworthy as the x-axis here. Read these cells against it, never
# against the nominal cell: at r10 x 10% the two schedules differ by 0.65 vs 0.99 of the
# sequence, and a panel drawn against the budget would report that as a schedule effect.
#
# QUEUE DISCIPLINE. acc_debug is one job at a time (MaxSubmitPU=1, 2h cap). This chain
# assumes nothing else of ours is submitting; it does not wait on another log, because the
# two chains it follows both printed ALL DONE before it was written.
#
#   nohup setsid bash chain_logs/chain_norep_3prop_1b.sh \
#     > chain_logs/norep3prop_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
NSEQ=20
ALPHAS="0,0.25,0.5,1,2,3,5"          # the control cells' grid -- see the header
CELLS_ALL="10:0.01 10:0.025 10:0.05 10:0.10"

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

# Lifted verbatim from chain_dose_3prop.sh, so the A/B selects the same held-out starts as
# the control cells it pairs with: a different contrast at the same host picks different
# proteins and turns a paired contrast into an unpaired one.
C650_ROOT="$RUNS/esm650m_100m_4096_d24_steer"
declare -A CONTRAST650=(
  [charge]="$C650_ROOT/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json"
  [instability]="$C650_ROOT/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json"
)
declare -A CONTRAST8=(
  [charge]="$RUNS/steering_crg/steering_diffmean_charge/charge_contrast.json"
  [instability]="$RUNS/steering_crg/steering_diffmean_instability/instability_contrast.json"
)

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.n3.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.n3.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.n3.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.n3.$$; return 1; fi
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
  local jid attempt
  for attempt in 1 2; do
    jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
    log "$label (attempt $attempt) -> job $jid"
    if wait_for "$jid"; then return 0; fi
    log "WARNING: $label not COMPLETED on attempt $attempt; resubmitting to resume"
  done
  log "WARNING: $label still not COMPLETED after two allocations (continuing)"
}

# submit_mask_windows.sh builds TAG="r${ROUNDS}_${MTAG}_n${NSEQ}${SCHED_TAG}" and appends
# NAME_TAG after it, so the schedule tag sits BEFORE the host tag. Written the other way
# round (the gravy chain as first committed) every gate fails on a missing summary.json
# after the generation has already been paid for.
cell_dir() {   # cell_dir <out-dir> <property> <m-tag> <tag>
  echo "$1/steering_diffmean_$2_mwin_random_$2_r10_$3_n${NSEQ}_norep$4"
}

assert_cell() {   # assert_cell <run-dir> <expected-fraction> <property>
  local dir="$1" want="$2" prop="$3" verdict
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  verdict="$(python - "$ss" "$want" "$prop" <<'PY'
import json, sys
ss, want, prop = sys.argv[1], float(sys.argv[2]), sys.argv[3]
s = json.load(open(ss))
missing = [k for k in ("mask_fraction", "n_mutations", "mask_selection",
                       "steered_property", "mask_without_replacement") if k not in s]
if missing:
    print("summary.json has no " + ", ".join(missing)); raise SystemExit
if s["mask_without_replacement"] is not True:
    print("records mask_without_replacement=%r -- the flag did not reach run_steering.py"
          % (s["mask_without_replacement"],)); raise SystemExit
if s["mask_fraction"] != want:
    print(f"records mask_fraction {s['mask_fraction']}, not {want}"); raise SystemExit
if s["n_mutations"] is not None:
    print(f"has n_mutations={s['n_mutations']} -- a count budget overrode the fraction"); raise SystemExit
if s["mask_selection"] != "random":
    print(f"is a {s['mask_selection']} cell, not random"); raise SystemExit
if s["steered_property"] != prop:
    print(f"is a {s['steered_property']} cell, not {prop}"); raise SystemExit
print("OK")
PY
)" || { log "GATE FAILED: could not read $ss"; return 1; }
  [ "$verdict" = "OK" ] || { log "GATE FAILED: $dir $verdict"; return 1; }
  log "gate ok: $(basename "$dir") is a without-replacement random $prop cell (f $want)"
}

# ------------------------------------------------------------------------------ preflight
for f in "$CFG8" "$CFG650" scripts/launchers/submit_mask_windows.sh \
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
for SPEC in "$EVAL8:4" "$EVAL650:18"; do
  D="${SPEC%:*}"; L="${SPEC##*:}"
  compgen -G "$D/shard_*/activations_layer$L.npy" >/dev/null \
    || { log "PREFLIGHT FAILED: $D holds no shard_*/activations_layer$L.npy"; exit 1; }
done
# THE CONTROL ARM, all sixteen cells. Without it these are unpaired points, so a missing
# or unfolded control is a preflight failure: the A/B is the deliverable.
for H in "$OUT8:$TAG8" "$OUT650:$TAG650"; do
  O="${H%:*}"; T="${H##*:}"
  for P in charge instability; do
    for F in 1 2.5 5 10; do
      CTRL="$RUNS/${O#runs/}/steering_diffmean_${P}_hre_random_${P}_r10_f${F}_n${NSEQ}${T}"
      [ -s "$CTRL/fold_confidence.csv" ] \
        || { log "PREFLIGHT FAILED: control cell unfolded or missing: $CTRL"; exit 1; }
    done
  done
done
log "preflight ok: configs, both 1B checkpoints, four contrasts, both eval stores,"
log "             and all sixteen with-replacement control cells folded"

DIRS8=(); DIRS650=()

# -------------------------------------- stage 1-2: 8M/1B, one property per allocation
# 560 rows x 4 cells. The 8M host did exactly that shape (4 a7 cells) in 16 min on
# 2026-12-07, so one property per 2h allocation has wide margin.
for P in charge instability; do
  log "################ stage: 8M/1B, $P, cells $CELLS_ALL, WITHOUT replacement"
  export GLP_TRAINED_RUN="$CKPT8" GLP_STEER_CONFIG="$CFG8"
  export GLP_PROPERTY="$P" GLP_CONTRAST="${CONTRAST8[$P]}"
  export GLP_CELLS="$CELLS_ALL" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
  export GLP_NAME_TAG="$TAG8" GLP_SELECTION=random
  export GLP_EVAL_DIR_STEER="$EVAL8"
  run_stage "gen/8m1b/$P/norep" --export=ALL --time=02:00:00 \
    scripts/launchers/submit_mask_windows.sh --mask-without-replacement
  for M in m01 m025 m05 m10; do DIRS8+=("$(cell_dir "$OUT8" "$P" "$M" "$TAG8")"); done
  # Gate on the cheap host, per property: GLP_PROPERTY not reaching run_steering.py is
  # the exact fault that cost the 2026-12-04 chain its 650M row, and the property is the
  # one field the run name cannot prove on its own.
  assert_cell "$(cell_dir "$OUT8" "$P" m10 "$TAG8")" "0.1" "$P" \
    || { log "ABORTING before the 650M stages: the 8M $P cells are not what they claim"; exit 1; }
done

# ------------------------------------- stage 3-10: 650M/1B, ONE cell per allocation
# 560 rows at 650M took 22-36 min per cell on 2026-12-07, and the cost is ten forward
# passes per sequence per round regardless of T, so the 1% cell is no cheaper than 10%.
export GLP_STEER_CONFIG="$CFG650" GLP_TRAINED_RUN="$CKPT650"
export GLP_NAME_TAG="$TAG650" GLP_EVAL_DIR_STEER="$EVAL650"
GATED650=""
for P in charge instability; do
  export GLP_PROPERTY="$P" GLP_CONTRAST="${CONTRAST650[$P]}"
  for CELL in $CELLS_ALL; do
    F="${CELL##*:}"
    MTAG="m$(echo "$F" | sed 's/^0\.//')"
    log "################ stage: 650M/1B, $P, cell $CELL, WITHOUT replacement"
    GLP_CELLS="$CELL" run_stage "gen/650m/$P/$CELL" --export=ALL --time=02:00:00 \
      scripts/launchers/submit_mask_windows.sh --mask-without-replacement
    D650="$(cell_dir "$OUT650" "$P" "$MTAG" "$TAG650")"
    DIRS650+=("$D650")
    if [ -z "$GATED650" ]; then
      GATED650=1
      assert_cell "$D650" "0.01" "$P" \
        || { log "ABORTING: the first 650M cell is not what it claims to be"; exit 1; }
    fi
  done
done

# ---------------------------------------------------------------------------- folding
# 560 rows is ~50 min measured, so TWO cells per 2h allocation (the gravy chain's three
# was for 240-row cells). submit_fold_many.sh checks the remaining wall clock and resumes.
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
# The 8M row folds here, before the 650M generations, so a fold-stage fault surfaces after
# ~4 allocations instead of after eight 650M jobs (the 2026-12-03 lesson).
fold_in_pairs 8m "${DIRS8[@]}"
fold_in_pairs 650m "${DIRS650[@]}"

# -------------------------------------------------------------------------- inventory
log "################ inventory (want rows=560, folded=560 per cell)"
for d in "${DIRS8[@]}" "${DIRS650[@]}"; do
  case "$d" in *_charge_*) CSV="expB_diffmean_charge.csv" ;; *) CSV="expB_diffmean_instability.csv" ;; esac
  n=$(tail -n +2 "$d/$CSV" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  $(basename "$(dirname "$d")")/$(basename "$d"): rows=$n folded=$f"
done
log "ALL DONE -- with the gravy cells this completes the A/B as a 2x3 (hosts x properties)."
log "Pair each norep cell with its r10_f<same>% control and plot against MEASURED"
log "sites_coverage, per §38.1. Nothing in the repo draws that panel yet."
