#!/bin/bash
# The MASKING SCHEDULE A/B at the 1B prior: gravy, both hosts, with vs without replacement.
#
# WHAT THIS CLOSES. §19.1: Huang et al. §4.1.1 masks "10% of the tokens WITHOUT
# replacement", while `masked_gibbs_generate` draws from all L every round, so every Exp B
# number ever reported used the deviating schedule. §38.1 ran the A/B — but only at the
# 8M host / 500M prior, and only on gravy (28 `*_norep` cells, all in
# uniref50_500m_4096_d24_steering). At the 1B prior there is not one without-replacement
# cell, for any property. This adds the missing arm for gravy at BOTH 1B hosts.
#
# WHY GRAVY AND NOT ALL THREE. The control arm has to already exist for the contrast to be
# paired, and gravy is the only property where it does at 1B: eight cells, r10 ×
# {1, 2.5, 5, 10}% of L, 240/240 folded at both hosts, every one recording
# `mask_without_replacement: false`. Charge and instability are getting their control arm
# right now (chain_dose_3prop.sh), so their A/B is a second chain, after this one.
#
# α = {0, 1, 5}, NOT the seven-alpha grid. The control cells on disk carry 240 rows
# (3 alphas × 2 directions × 20 inits × 2 arms) and an A/B against them has to be read at
# the alphas they have. The 2026-12-04 charge/instability cells carry 560 rows on the a7
# grid; that is a different cell set and does not pair with these.
#
# READ THE RESULT AGAINST COVERAGE, NOT BUDGET. Without replacement, coverage is
# min(1, R×f); with replacement it is 1-(1-f)^R. So the two schedules are at DIFFERENT
# coverage at the same nominal cell, and the gap grows with the budget:
#
#     cell          budget   coverage (rep)   coverage (norep)
#     r10 × 1%        0.10       9.6%              10%
#     r10 × 2.5%      0.25      22.4%              25%
#     r10 × 5%        0.50      40.1%              50%
#     r10 × 10%       1.00      65.1%             100%
#
# §38.1's finding is that the efficacy difference IS this coverage difference — at matched
# coverage the two schedules agree, so the paper's schedule reaches the same curve with
# ~6× less compute and is break-even to slightly worse per unit of coverage. A panel drawn
# against the nominal budget would report that coverage gap as a schedule effect. The
# prediction for this chain is therefore "same curve, cheaper"; what is new is whether that
# survives the prior swap, and it is also what lets the paper say the deviation from the
# published schedule was measured rather than assumed.
#
# QUEUE DISCIPLINE. acc_debug is one job at a time (MaxSubmitPU=1), and
# chain_dose_3prop.sh is mid-flight with its eight 650M generations. Two drivers submitting
# at once would back off against each other for hours, so this one WAITS for the dose
# chain's log to print ALL DONE (or for its driver to be gone with the queue empty) before
# it submits anything.
#
#   nohup setsid bash chain_logs/chain_norep_gravy_1b.sh > chain_logs/norep1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#   # (or Claude Code's tracked background channel, which is what the classifier allows)
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
NSEQ=20
ALPHAS="0,1,5"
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

# The gravy contrast is a function of the HOST's activations, not of the prior, so 650M
# takes the one under the 100M-prior steer root exactly as chain_dose_3prop.sh does.
CONTRAST8="$RUNS/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
CONTRAST650="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
# ^ READ OFF THE CONTROL CELLS' OWN summary.json (`contrast_path`), not guessed from the
# naming convention: the A/B has to select the SAME held-out starts, and a different gravy
# contrast at the same host would select different proteins and silently turn a paired
# contrast into an unpaired one. The convention-guessed path (`..._650m_gravy_bidir_n40`)
# does not exist on disk; this one is what all eight control cells record.

DOSE_LOG="chain_logs/dose3prop_relaunch_20261207.log"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.nr.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.nr.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.nr.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.nr.$$; return 1; fi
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

cell_dir() {   # cell_dir <out-dir> <m-tag> <tag>
  # ORDER MATTERS AND IT IS THE LAUNCHER'S, NOT THE CONVENTION'S. submit_mask_windows.sh
  # builds TAG="r${ROUNDS}_${MTAG}_n${NSEQ}${SCHED_TAG}" and only then appends NAME_TAG
  # (lines 195-199), so the schedule tag sits BEFORE the host tag: `_n20_norep_8m1b_prior1b`.
  # Written the other way round (2026-12-07, never ran) every gate here would have failed
  # on a missing summary.json after the generation had already succeeded. Confirmed against
  # the §38.1 cells on disk, which are `..._r10_m05_n20_norep` with no host tag.
  echo "$1/steering_diffmean_hydro_mwin_random_gravy_r10_$2_n${NSEQ}_norep$3"
}

# Same gate as the dose chain, plus the schedule flag — which is the whole point of these
# cells and the one field that cannot be read off the run name alone if NAME_TAG is wrong.
assert_cell() {   # assert_cell <run-dir> <expected-fraction>
  local dir="$1" want="$2" verdict
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  verdict="$(python - "$ss" "$want" <<'PY'
import json, sys
ss, want = sys.argv[1], float(sys.argv[2])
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
if s["steered_property"] != "gravy":
    print(f"is a {s['steered_property']} cell, not gravy"); raise SystemExit
print("OK")
PY
)" || { log "GATE FAILED: could not read $ss"; return 1; }
  [ "$verdict" = "OK" ] || { log "GATE FAILED: $dir $verdict"; return 1; }
  log "gate ok: $(basename "$dir") is a without-replacement random gravy cell (f $want)"
}

# ------------------------------------------------------------------ wait for the dose chain
if [ -f "$DOSE_LOG" ]; then
  log "waiting for chain_dose_3prop.sh to finish (log $DOSE_LOG)"
  waited=0
  while :; do
    if grep -q "ALL DONE" "$DOSE_LOG"; then log "dose chain reported ALL DONE"; break; fi
    # Fallback: its driver is gone AND the queue is empty, i.e. it died rather than
    # finished. Go ahead anyway — this chain's cells are disjoint from its.
    if ! pgrep -f "chain_dose_3prop.sh" >/dev/null 2>&1 \
       && ! squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; then
      log "dose chain driver gone and queue empty (it did not print ALL DONE); proceeding"
      break
    fi
    sleep 300; waited=$((waited+5))
    [ $((waited % 60)) -eq 0 ] && log "still waiting (${waited} min)"
  done
fi

# ------------------------------------------------------------------------------ preflight
for f in "$CFG8" "$CFG650" scripts/launchers/submit_mask_windows.sh \
         scripts/launchers/submit_fold_many.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
[ -s "$CONTRAST8" ]   || { log "PREFLIGHT FAILED: no 8M gravy contrast at $CONTRAST8"; exit 1; }
[ -s "$CONTRAST650" ] || { log "PREFLIGHT FAILED: no 650M gravy contrast at $CONTRAST650"; exit 1; }
for C in "$CKPT8" "$CKPT650"; do
  [ -s "$C/checkpoints/glp_final.pt" ] || { log "PREFLIGHT FAILED: no 1B checkpoint at $C"; exit 1; }
done
for SPEC in "$EVAL8:4" "$EVAL650:18"; do
  D="${SPEC%:*}"; L="${SPEC##*:}"
  compgen -G "$D/shard_*/activations_layer$L.npy" >/dev/null \
    || { log "PREFLIGHT FAILED: $D holds no shard_*/activations_layer$L.npy"; exit 1; }
done
# THE CONTROL ARM. Without it these cells are eight unpaired points, so its absence is a
# preflight failure and not a warning: the A/B is the deliverable, not the norep curve.
for H in "$OUT8:$TAG8" "$OUT650:$TAG650"; do
  O="${H%:*}"; T="${H##*:}"
  for F in 1 2.5 5 10; do
    CTRL="$RUNS/${O#runs/}/steering_diffmean_hydro_hre_random_gravy_r10_f${F}_n${NSEQ}${T}"
    [ -s "$CTRL/fold_confidence.csv" ] \
      || { log "PREFLIGHT FAILED: control cell unfolded or missing: $CTRL"; exit 1; }
  done
done
log "preflight ok: configs, both 1B checkpoints, both gravy contrasts, both eval stores,"
log "             and all eight with-replacement control cells folded"

DIRS8=(); DIRS650=()

# ------------------------------------------- stage 1: 8M/1B, all four cells in one job
# 240 rows per cell and the 8M host did 4 x 560 rows in ~16 min on 2026-12-07, so four
# 240-row cells is well inside the 2h cap.
log "################ stage: 8M/1B, gravy, cells $CELLS_ALL, WITHOUT replacement"
export GLP_TRAINED_RUN="$CKPT8" GLP_STEER_CONFIG="$CFG8"
export GLP_PROPERTY=gravy GLP_CONTRAST="$CONTRAST8"
export GLP_CELLS="$CELLS_ALL" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG8" GLP_SELECTION=random
export GLP_EVAL_DIR_STEER="$EVAL8"
run_stage "gen/8m1b/gravy/norep" --export=ALL --time=02:00:00 \
  scripts/launchers/submit_mask_windows.sh --mask-without-replacement
for M in m01 m025 m05 m10; do DIRS8+=("$(cell_dir "$OUT8" "$M" "$TAG8")"); done

# The cheap host carries the gate: if --mask-without-replacement or GLP_NAME_TAG does not
# reach run_steering.py, fail here for ~15 min of acc_debug rather than after the four
# 650M allocations. A missing tag is the dangerous one — it would overwrite nothing on
# disk (the leaf differs by _norep) but would collide with the 650M cells' metrics dir.
assert_cell "$(cell_dir "$OUT8" m10 "$TAG8")" "0.1" \
  || { log "ABORTING before the 650M stages: the 8M cells are not what they claim to be"; exit 1; }

# ------------------------------------------- stage 2: 650M/1B, one cell per allocation
# ~45 min per 240-row cell at 650M by the gravy timings, so one per job at the 2h cap.
export GLP_STEER_CONFIG="$CFG650" GLP_TRAINED_RUN="$CKPT650"
export GLP_CONTRAST="$CONTRAST650" GLP_NAME_TAG="$TAG650"
export GLP_EVAL_DIR_STEER="$EVAL650"
GATED650=""
for CELL in $CELLS_ALL; do
  F="${CELL##*:}"
  MTAG="m$(echo "$F" | sed 's/^0\.//')"
  log "################ stage: 650M/1B, gravy, cell $CELL, WITHOUT replacement"
  GLP_CELLS="$CELL" run_stage "gen/650m/gravy/$CELL" --export=ALL --time=02:00:00 \
    scripts/launchers/submit_mask_windows.sh --mask-without-replacement
  D650="$(cell_dir "$OUT650" "$MTAG" "$TAG650")"
  DIRS650+=("$D650")
  if [ -z "$GATED650" ]; then
    GATED650=1
    assert_cell "$D650" "0.01" \
      || { log "ABORTING: the first 650M cell is not what it claims to be"; exit 1; }
  fi
done

# ---------------------------------------------------------------------------- folding
# 240 rows is ~21 min by the gravy fold timings, so three cells per 2h allocation.
fold_in_threes() {   # fold_in_threes <label> <dirs...>
  local label="$1"; shift
  local i=0
  while [ "$#" -gt 0 ]; do
    i=$((i+1))
    log "################ folding $label batch $i: $1 ${2:-} ${3:-}"
    run_stage "fold/$label/$i" --time=02:00:00 scripts/launchers/submit_fold_many.sh \
      "$1" ${2:+"$2"} ${3:+"$3"}
    shift; [ "$#" -gt 0 ] && shift; [ "$#" -gt 0 ] && shift
  done
}
fold_in_threes 8m "${DIRS8[@]}"
fold_in_threes 650m "${DIRS650[@]}"

# -------------------------------------------------------------------------- inventory
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS8[@]}" "${DIRS650[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  $(basename "$(dirname "$d")")/$(basename "$d"): rows=$n folded=$f"
done
log "ALL DONE -- then the A/B, and it is NOT a plot of these cells alone: pair each"
log "norep cell with its r10_f<same>% control and read the panel against MEASURED"
log "coverage (sites_coverage), per §38.1. Nothing in the repo draws that yet."
