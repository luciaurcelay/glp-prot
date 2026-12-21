#!/bin/bash
# The `*_rel_*_n40` efficacy family at the 1B prior, BOTH HOSTS: six runs.
#
# WHAT THIS IS FOR. `plot_so3_steering_effect.py` (the paper's efficacy figure,
# docs/figures/so3_steering_effect.png) reads exactly three runs, hardcoded, all under
# $GLP_RUNS_ROOT/steering_crg: the `--alpha-mode relative`, n40, bidirectional, 30-round
# family of §14.5. Those are ESM-2-8M at the **500M** prior. The matching 650M runs exist
# (`*_650m_*_n40`, same shape: 1120 rows, 7 relative alphas, both directions) but at the
# **100M** prior -- so a two-row version of that figure built today would confound host
# with a 5x difference in prior training data, in the direction that favours the 8M row.
# Meanwhile §5.1 and the matched-efficacy 2x3 are both at the 1B prior. This chain removes
# the mismatch by running the family at the 1B prior on both hosts.
#
# IT IS NOT THE GRID WE JUST FINISHED. The dose/norep cells are r10 x a fraction of L,
# n20, raw alpha, 240/560 rows. This family is 30 rounds at 10% of L, n40 per direction,
# relative alpha, 1120 rows. Nothing on disk can stand in for it.
#
# THE ALPHA GRID IS ABSOLUTE AND IS COPIED, NOT DERIVED. §14.5: grid
# 0,0.032117,...,0.642336 with `--alpha-mode relative`, chosen so hydrophobicity maps onto
# its canonical raw grid 0/0.25/0.5/1/2/3/5. In relative mode alpha is a fraction of
# mean||h||, so the SAME numbers are comparable across properties AND across hosts even
# though d_model is 640 vs 2560 -- which is what makes a two-host figure legitimate at all.
# Do not "rescale it for 650M": that would break the comparability it exists to provide.
# `--alpha-mode relative` also REQUIRES an explicit --alphas (docs/steering_methodology.md).
#
# THE CONTRASTS ARE THE CANONICAL ONES, VERIFIED BY VECTOR NORM, NOT BY NAME. The three
# 8M runs record vector_norm 3.7036 / 2.9446 / 3.3343 and the files below match to four
# decimals, so the 8M/1B row selects the SAME held-out starts as the published 8M/500M
# row: that row pair is then a clean prior-budget contrast at a matched host. The contrast
# is a function of the HOST's activations, not of the prior, so 650M takes the 650M ones
# (the same files the dose chains use).
#
# NO FOLDING STAGE. This figure is property-only -- no pLDDT, no pTM. Folding these six
# runs would be 6720 sequences for a figure that does not read them. If the naturalness
# analysis is wanted later, fold them then.
#
# BUDGET, AND WHY 650M NEEDS TWO ALLOCATIONS. 1120 rows x 30 rounds = 33600 row-rounds
# against a dose cell's 5600 (560 x r10). Measured 2026-12-07/08: 8M does 2240 row-rounds
# x 10 in 21 min -> ~30 min here, inside the 2h cap. 650M does 5600 in ~22.5 min -> ~135
# min, OVER the cap. run_steering.py resumes from its partial CSVs unless --restart is
# given, so each 650M run is submitted until its CSV reaches 1120 rows (run_until_rows),
# which is the same mechanism run_stage's retry already relies on.
#
#   nohup setsid bash chain_logs/chain_rel_n40_1b.sh \
#     > chain_logs/rel1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
ALPHAS="0,0.032117,0.064234,0.128467,0.256934,0.385402,0.642336"
NSEQ=40
WANT_ROWS=1120        # 7 alphas x 2 directions x 40 inits x 2 arms
ROUNDS=30
TSTART=0.7
FRACTION=0.10

EVAL8="$DATA/uniref50_100m/swissprot/processed"
EVAL650="$DATA/esm650m_pilot_l18/swissprot/processed"

CFG8=configs/esm8m_1b_stream_d24_steer.yaml
OUT8=runs/esm8m_1b_stream_d24_steer
CKPT8="$RUNS/esm8m_1b_stream_d24"

CFG650=configs/esm650m_1b_stream_d24_steer.yaml
OUT650=runs/esm650m_1b_stream_d24_steer
CKPT650="$RUNS/esm650m_1b_stream_d24"

CRG="$RUNS/steering_crg"
C650="$RUNS/esm650m_100m_4096_d24_steer"
declare -A CONTRAST8=(
  # NOT the hydro_bidir_n40 copy: that one predates `mean_act_norm`, so run_steering.py
  # REFUSES it under --alpha-mode relative (job 49897136/97, 2026-12-08, died in 10s).
  # This copy is a strict superset of it -- byte-identical `vector` (||v||=3.7036),
  # identical `heldout`/`heldout_high` (same 40+40 sequences, same ORDER, verified
  # field-by-field) plus mean_act_norm=28.8292 and the pool/length diagnostics. So the
  # published-row pairing this chain exists to provide is preserved exactly.
  [gravy]="$CRG/steering_diffmean_hydro/gravy_contrast.json"
  [charge]="$CRG/steering_diffmean_charge/charge_contrast.json"
  [instability]="$CRG/steering_diffmean_instability/instability_contrast.json"
)
declare -A CONTRAST650=(
  [gravy]="$C650/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
  [charge]="$C650/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json"
  [instability]="$C650/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json"
)
#: property -> (run-dir leaf token, expected ||v|| at 8M). The leaf token is `hydro` for
#: gravy; the norm is checked so a wrong contrast file fails before 9 allocations.
declare -A LEAF=([gravy]=hydro [charge]=charge [instability]=instability)
declare -A NORM8=([gravy]=3.7036 [charge]=2.9446 [instability]=3.3343)

PREV_LOG="chain_logs/norep3prop_20261208_121409.log"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.r1.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.r1.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.r1.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.r1.$$; return 1; fi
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

rows_of() { tail -n +2 "$1" 2>/dev/null | wc -l; }

# Submit the same run until its CSV holds WANT_ROWS rows. A TIMEOUT is the EXPECTED
# outcome of a 650M allocation here, not a fault: run_steering.py appends to its partial
# CSV and resumes from it, so the next allocation continues. Giving up after `max` keeps a
# run that is stuck at the same row count from eating the queue all night.
run_until_rows() {   # run_until_rows <label> <csv> <max-attempts> -- <sbatch args...>
  local label="$1" csv="$2" max="$3"; shift 3; [ "$1" = "--" ] && shift
  local attempt=0 before after jid
  # Already done: skip without an allocation. This is what makes re-entering the whole
  # chain cheap, which is the condition the watchdog's restart depends on -- otherwise a
  # restart near the end would resubmit all six runs to rediscover finished work.
  if [ "$(rows_of "$csv")" -ge "$WANT_ROWS" ]; then
    log "$label already complete: $(rows_of "$csv") rows -- skipping"; return 0
  fi
  while [ "$attempt" -lt "$max" ]; do
    attempt=$((attempt+1))
    before=$(rows_of "$csv")
    jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
    log "$label (attempt $attempt, rows $before/$WANT_ROWS) -> job $jid"
    wait_for "$jid" || true
    after=$(rows_of "$csv")
    if [ "$after" -ge "$WANT_ROWS" ]; then
      log "$label complete: $after rows"; return 0
    fi
    if [ "$after" -le "$before" ] && [ "$attempt" -ge 2 ]; then
      log "WARNING: $label made no progress ($before -> $after) on attempt $attempt; stopping it"
      return 1
    fi
    log "$label at $after/$WANT_ROWS rows; resubmitting to resume"
  done
  log "WARNING: $label still at $(rows_of "$csv")/$WANT_ROWS after $max allocations (continuing)"
  return 1
}

# Checks the three things a run name cannot prove: that relative mode was honoured, that
# the property reached run_steering.py, and that the contrast actually loaded was the one
# intended (by its norm). §64 is what a silently-wrong checkpoint/contrast costs.
assert_run() {   # assert_run <run-dir> <property> [expected-norm]
  local dir="$1" prop="$2" want="${3:-}" verdict
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  verdict="$(python - "$ss" "$prop" "$want" <<'PY'
import json, sys
ss, prop, want = sys.argv[1], sys.argv[2], sys.argv[3]
s = json.load(open(ss))
if s.get("alpha_mode") != "relative":
    print("records alpha_mode=%r, not relative" % (s.get("alpha_mode"),)); raise SystemExit
sp = s.get("steered_property")
if sp != prop:
    print(f"is a {sp!r} run, not {prop}"); raise SystemExit
if want:
    vn = s.get("vector_norm")
    if vn is None:
        print("has no vector_norm"); raise SystemExit
    if abs(float(vn) - float(want)) > 5e-4:
        print(f"loaded a contrast with ||v||={vn:.4f}, expected {float(want):.4f}")
        raise SystemExit
print("OK")
PY
)" || { log "GATE FAILED: could not read $ss"; return 1; }
  [ "$verdict" = "OK" ] || { log "GATE FAILED: $dir $verdict"; return 1; }
  log "gate ok: $(basename "$dir") is a relative-alpha $prop run${want:+ on the expected contrast}"
}

# ------------------------------------------------- wait for the norep chain to finish
# acc_debug is one job at a time (MaxSubmitPU=1); two drivers would back off against each
# other for hours. Same wait as chain_norep_gravy_1b.sh used, with the same fallback.
if [ -f "$PREV_LOG" ]; then
  log "waiting for chain_norep_3prop_1b.sh to finish (log $PREV_LOG)"
  waited=0
  while :; do
    if grep -q "ALL DONE" "$PREV_LOG"; then log "norep chain reported ALL DONE"; break; fi
    if ! pgrep -f "chain_norep_3prop_1b.sh" >/dev/null 2>&1 \
       && ! squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; then
      log "norep driver gone and queue empty (no ALL DONE); proceeding -- our runs are disjoint"
      break
    fi
    sleep 300; waited=$((waited+5))
    [ $((waited % 60)) -eq 0 ] && log "still waiting (${waited} min)"
  done
fi

# ------------------------------------------------------------------------- preflight
for f in "$CFG8" "$CFG650" scripts/launchers/submit_steering.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
for P in gravy charge instability; do
  [ -s "${CONTRAST8[$P]}" ]   || { log "PREFLIGHT FAILED: no 8M $P contrast at ${CONTRAST8[$P]}"; exit 1; }
  [ -s "${CONTRAST650[$P]}" ] || { log "PREFLIGHT FAILED: no 650M $P contrast at ${CONTRAST650[$P]}"; exit 1; }
done
for C in "$CKPT8" "$CKPT650"; do
  for F in glp_final.pt rep_statistics.pt; do
    [ -s "$C/checkpoints/$F" ] || { log "PREFLIGHT FAILED: no $F at $C"; exit 1; }
  done
done
for SPEC in "$EVAL8:4" "$EVAL650:18"; do
  D="${SPEC%:*}"; L="${SPEC##*:}"
  compgen -G "$D/shard_*/activations_layer$L.npy" >/dev/null \
    || { log "PREFLIGHT FAILED: $D holds no shard_*/activations_layer$L.npy"; exit 1; }
done
# The published row this one pairs against. If it is gone, the prior-budget reading is gone.
for P in gravy charge instability; do
  CANON="$CRG/steering_diffmean_${LEAF[$P]}_rel_${P}_n40/expB_diffmean_${P}.csv"
  [ -s "$CANON" ] || log "WARNING: canonical 8M/500M row missing: $CANON"
done
log "preflight ok: configs, both 1B checkpoints + scalers, six contrasts, both eval stores"

DIRS=()

# --------------------------------------------------------- the six runs, cheap host first
# One run per allocation. 8M is ~30 min, 650M ~135 min and so resumes across two.
for HOST in 8m 650m; do
  if [ "$HOST" = 8m ]; then
    CFG="$CFG8"; OUT="$OUT8"; CKPT="$CKPT8"; EVAL="$EVAL8"; TAG=_8m1b_prior1b; MAXA=2
  else
    CFG="$CFG650"; OUT="$OUT650"; CKPT="$CKPT650"; EVAL="$EVAL650"; TAG=_650m1b; MAXA=4
  fi
  for P in gravy charge instability; do
    if [ "$HOST" = 8m ]; then CON="${CONTRAST8[$P]}"; WANT="${NORM8[$P]}"
    else CON="${CONTRAST650[$P]}"; WANT=""; fi
    NAME="rel_${P}_n40${TAG}"
    DIR="$OUT/steering_diffmean_${LEAF[$P]}_${NAME}"
    CSV="$DIR/expB_diffmean_${P}.csv"
    DIRS+=("$DIR")
    log "################ $HOST/1B, $P, relative alpha, n$NSEQ x 2 directions, r$ROUNDS"
    run_until_rows "gen/$HOST/$P" "$CSV" "$MAXA" -- --time=02:00:00 \
      scripts/launchers/submit_steering.sh B "$NAME" "$CFG" "$ALPHAS" "" \
        --property "$P" --alpha-mode relative \
        --directions up,down --max-heldout "$NSEQ" \
        --n-rounds "$ROUNDS" --t-start "$TSTART" --temperature 1.0 \
        --mask-fraction "$FRACTION" --mask-selection random \
        --contrast "$CON" --eval-dir "$EVAL" \
        --ckpt "$CKPT/checkpoints/glp_final.pt" \
        --scaler "$CKPT/checkpoints/rep_statistics.pt"
    # Gate the FIRST run of each host: the 8M one also checks the contrast norm against
    # the published value, which is the only cheap proof that this row pairs with §14.5's.
    if [ "$P" = gravy ]; then
      assert_run "$DIR" "$P" "$WANT" \
        || { log "ABORTING the $HOST row: its first run is not what it claims to be"; exit 1; }
    fi
  done
done

# ------------------------------------------------------------------------- inventory
log "################ inventory (want rows=$WANT_ROWS per run)"
for d in "${DIRS[@]}"; do
  case "$d" in *_hydro_*) C=gravy ;; *_charge_*) C=charge ;; *) C=instability ;; esac
  log "  $(basename "$(dirname "$d")")/$(basename "$d"): rows=$(rows_of "$d/expB_diffmean_$C.csv")"
done
log "ALL DONE -- then plot_so3_steering_effect.py needs a host axis before it can draw"
log "these: ROOT and its three leaves are hardcoded to steering_crg (8M/500M), and the"
log "docstring's conditions block says ESM-2-8M. Parameterize it the way"
log "plot_so3_property_gain.py was given --property in 00c5716, and keep the published"
log "figure reproducible as the default. NOT FOLDED: property-only figure, by design."
