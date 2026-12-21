#!/bin/bash
# THE WITHIN-TRAJECTORY FIGURE: rounds 1..10 of the r10 x {1, 2.5, 5, 10}% family, at the
# 1B prior, 8M host, without replacement -- the exact family mask_grid_8m1b_norep draws,
# with the round index on x instead of the mask fraction.
#
# WHY THIS NEEDS NEW RUNS AT ALL. The r10 family has ONE round count, so its rounds axis
# cannot come from across cells; it has to come from INSIDE a run. run_steering.py can log
# the trajectory (`--log-round-diagnostics` -> round_property.csv) but no run on disk was
# launched with it, and that log carries only the property -- not the sequence -- so
# foldability per round was not obtainable at any price without the new
# `--log-round-sequences` (this chain's companion commit). Generation is cheap; the folding
# is 10x a normal cell and is what makes this a chain rather than a job.
#
# WHAT IT WRITES, PER CELL
#   round_sequences.csv   one row per (sequence, round): the sequence as it stood at the
#                         end of that round, its property, and a COMPOSITE sample_id
#                         "<sid>r<round>" -- fold_steering_outputs.py dedups on sample_id
#                         alone and would otherwise fold only round 1 of each sequence.
#   fold_rounds.csv       the fold sidecar for the above, keyed the same way.
# The final-round row duplicates the run's own output, which is the chain's correctness
# check: same seed and same starts, so round 10 must reproduce the cell already on disk.
#
# COST, MEASURED NOT GUESSED. Generation: 240 rows x 10 rounds = 2400 row-rounds a cell,
# ~1480 row-rounds/min at 8M (job 49899619) -> ~2 min a cell, all four in one allocation.
# Folding: 2400 sequences a cell at ~2.75 s each (the me_rt campaign's measured 240 rows
# per ~11 min) -> ~110 min a cell, ~7.5 h over the four. At acc_debug's 2 h cap and one job
# at a time that is five or six fold allocations, each resuming where the last stopped.
#
# IT WAITS FOR AN EMPTY QUEUE. acc_debug is MaxSubmitPU=1, so submitting while the
# matched-efficacy campaign is still going would stall that campaign behind this one.
#
#   nohup setsid bash chain_logs/chain_round_traj_1b.sh \
#     > chain_logs/rtraj_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
PROPS="${GLP_TRAJ_PROPS:-gravy}"      # gravy first; charge/instability are the same shape
NSEQ=20
ALPHAS="${GLP_TRAJ_ALPHAS:-0,1,5}"    # the family's own grid, so the control cells pair
CELLS="10:0.01 10:0.025 10:0.05 10:0.10"
TAG="_8m1b_prior1b_traj"              # NOT the plain tag: these are new cells, not a rerun
CFG8=configs/esm8m_1b_stream_d24_steer.yaml
CKPT8="$RUNS/esm8m_1b_stream_d24"
EVAL8="$DATA/uniref50_100m/swissprot/processed"
OUT8=runs/esm8m_1b_stream_d24_steer
CRG="$RUNS/steering_crg"
declare -A CONTRAST=(
  [gravy]="$CRG/steering_diffmean_hydro/gravy_contrast.json"
  [charge]="$CRG/steering_diffmean_charge/charge_contrast.json"
  [instability]="$CRG/steering_diffmean_instability/instability_contrast.json"
)
declare -A LEAF=([gravy]=hydro [charge]=charge [instability]=instability)
WANT_GEN=$((NSEQ * 2 * 2 * 3))        # starts x directions x arms x alphas = 240
WANT_FOLD=$((WANT_GEN * 10))          # x 10 rounds

log() { echo "[$(date +%F' '%T)] $*"; }
rows_of() { tail -n +2 "$1" 2>/dev/null | wc -l; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.rt.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.rt.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.rt.$$)" >&2
    [ "$tries" -ge 90 ] && { log "giving up on: $*" >&2; rm -f /tmp/sb.rt.$$; return 1; }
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

# ---------------------------------------------------------------- preflight
for f in "$CFG8" scripts/launchers/submit_mask_windows.sh scripts/launchers/submit_fold.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
grep -q -- "--log-round-sequences" scripts/run_steering.py \
  || { log "PREFLIGHT FAILED: run_steering.py has no --log-round-sequences"; exit 1; }
[ -d "$CKPT8/checkpoints" ] || { log "PREFLIGHT FAILED: no $CKPT8/checkpoints"; exit 1; }
for P in $PROPS; do
  [ -s "${CONTRAST[$P]}" ] || { log "PREFLIGHT FAILED: no contrast for $P"; exit 1; }
done
log "preflight ok: props [$PROPS], cells [$CELLS], alphas $ALPHAS"

# Wait for the OTHER DRIVER, not just for an empty queue. acc_debug is MaxSubmitPU=1, so
# slipping into a gap between two of the matched-efficacy campaign's jobs would leave that
# campaign retrying its own submit for hours behind a 7 h fold chain. The pattern is
# anchored on "bash chain_logs/<name>" because an unanchored pgrep once matched an
# interactive command line that merely NAMED the script (2026-12-09).
for other in chain_me_rt_1b.sh chain_norep_3prop_1b.sh chain_hydro_seed_replicate.sh; do
  while pgrep -u "$USER" -f "bash chain_logs/$other" >/dev/null 2>&1; do
    log "waiting for $other to finish"
    sleep 600
  done
done
log "no other chain driver running"
while squeue -u "$USER" -h -o %i | grep -q .; do sleep 300; done
log "queue clear; proceeding"

# ---------------------------------------------------------------- smoke, first and cheap
# Seven hours of folding rest on two things never run together before: that generation
# writes round_sequences.csv at all, and that the fold stage accepts its COMPOSITE
# sample_id instead of folding one row per sequence. Both are proved here on a 2-start,
# 2-round cell before anything expensive is submitted.
SMOKE_DIR="$OUT8/steering_diffmean_hydro_mwin_random_gravy_smoke_norep${TAG}"
if [ "${GLP_TRAJ_SKIP_SMOKE:-0}" != "1" ]; then
  export GLP_STEER_CONFIG="$CFG8" GLP_TRAINED_RUN="$CKPT8" GLP_EVAL_DIR_STEER="$EVAL8"
  export GLP_CONTRAST="${CONTRAST[gravy]}" GLP_PROPERTY=gravy GLP_SELECTION=random
  export GLP_NAME_TAG="$TAG" SMOKE=1
  jid="$(submit --export=ALL --time=00:30:00 scripts/launchers/submit_mask_windows.sh \
         --mask-without-replacement --log-round-sequences)" || exit 1
  log "smoke gen -> job $jid"
  wait_for "$jid" || { log "SMOKE FAILED: generation job did not complete"; exit 1; }
  unset SMOKE
  n="$(rows_of "$SMOKE_DIR/round_sequences.csv")"
  head -n1 "$SMOKE_DIR/round_sequences.csv" 2>/dev/null \
    | grep -q "^sample_id,base_sample_id,init_sequence_id,direction,alpha,corrected,round," \
    || { log "SMOKE FAILED: no/unexpected round_sequences.csv in $SMOKE_DIR"; exit 1; }
  [ "$n" -ge 8 ] || { log "SMOKE FAILED: trajectory log has $n rows"; exit 1; }
  log "smoke: trajectory log has $n rows"
  jid="$(submit --time=00:30:00 scripts/launchers/submit_fold.sh "$SMOKE_DIR" \
         --input "$SMOKE_DIR/round_sequences.csv" --out "$SMOKE_DIR/fold_rounds.csv")" || exit 1
  log "smoke fold -> job $jid"
  wait_for "$jid" || { log "SMOKE FAILED: fold job did not complete"; exit 1; }
  f="$(rows_of "$SMOKE_DIR/fold_rounds.csv")"
  # The whole point: one folded row PER ROUND, not one per sequence. If the composite id
  # did not reach the fold stage this is n/rounds and the big chain would silently fold
  # a tenth of what it costs.
  [ "$f" -eq "$n" ] || { log "SMOKE FAILED: folded $f rows for $n trajectory rows"; exit 1; }
  log "smoke ok: $f folded rows = $n trajectory rows (composite sample_id reaches the fold stage)"
fi

DIRS=()
for P in $PROPS; do
  # ---------------------------------------------------------------- generation
  log "################ 8M/1B $P, r10 x {1,2.5,5,10}% without replacement, with the trajectory log"
  for attempt in 1 2 3; do
    short=0
    for M in m01 m025 m05 m10; do
      d="$OUT8/steering_diffmean_${LEAF[$P]}_mwin_random_${P}_r10_${M}_n${NSEQ}_norep${TAG}"
      [ "$(rows_of "$d/round_sequences.csv")" -ge "$WANT_FOLD" ] || short=1
    done
    [ "$short" = 0 ] && { log "  all four cells have a complete trajectory log"; break; }
    # Comma-valued vars must be EXPORTED and carried by --export=ALL (the 2026-12-05 bug).
    # GLP_TRAINED_RUN travels WITH GLP_STEER_CONFIG: the config alone silently keeps the
    # 500M prior, which once faked a whole "8M prior 1B" family (SS64).
    export GLP_STEER_CONFIG="$CFG8" GLP_TRAINED_RUN="$CKPT8" GLP_EVAL_DIR_STEER="$EVAL8"
    export GLP_CONTRAST="${CONTRAST[$P]}" GLP_PROPERTY="$P" GLP_SELECTION=random
    export GLP_NAME_TAG="$TAG" GLP_CELLS="$CELLS" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
    jid="$(submit --export=ALL --time=02:00:00 scripts/launchers/submit_mask_windows.sh \
           --mask-without-replacement --log-round-sequences)" \
      || { log "  FAILED to submit generation for $P"; break; }
    log "  gen $P attempt $attempt -> job $jid"
    wait_for "$jid" || true
  done

  for M in m01 m025 m05 m10; do
    d="$OUT8/steering_diffmean_${LEAF[$P]}_mwin_random_${P}_r10_${M}_n${NSEQ}_norep${TAG}"
    [ -d "$d" ] && DIRS+=("$d")
    log "  $(basename "$d"): gen $(rows_of "$d/expB_diffmean_${P}.csv")/$WANT_GEN rows, "\
"traj $(rows_of "$d/round_sequences.csv")/$WANT_FOLD rows"
  done

  # ---------------------------------------------------------------- the seed check
  # Same seed, same starts: round 10 must reproduce the cell already on disk. If it does
  # not, the trajectory belongs to a different run than the numbers it will be plotted
  # beside. A warning, not a failure -- the figure is still internally consistent.
  for M in m01 m025 m05 m10; do
    new="$OUT8/steering_diffmean_${LEAF[$P]}_mwin_random_${P}_r10_${M}_n${NSEQ}_norep${TAG}"
    old="$OUT8/steering_diffmean_${LEAF[$P]}_mwin_random_${P}_r10_${M}_n${NSEQ}_norep_8m1b_prior1b"
    [ -s "$new/round_sequences.csv" ] && [ -s "$old/expB_diffmean_${P}.csv" ] || continue
    python3 - "$new" "$old" "$P" <<'PY' || true
import csv, sys
new, old, prop = sys.argv[1], sys.argv[2], sys.argv[3]
last = {}
for r in csv.DictReader(open(f"{new}/round_sequences.csv")):
    k = (r["init_sequence_id"], r["direction"], r["alpha"], r["corrected"])
    if int(r["round"]) >= int(last.get(k, (0, ""))[0] or 0):
        last[k] = (int(r["round"]), r["sequence"])
hit = tot = 0
for r in csv.DictReader(open(f"{old}/expB_diffmean_{prop}.csv")):
    k = (r["init_sequence_id"], r["direction"], r["alpha"], r["corrected"])
    if k in last:
        tot += 1
        hit += last[k][1] == r["sequence"]
print(f"  seed check {old.split('/')[-1]}: final round reproduces {hit}/{tot} rows"
      + ("" if hit == tot else "  <- WARNING: trajectory is a different draw"))
PY
  done
done

# ---------------------------------------------------------------- folding, cell by cell
# submit_fold.sh resumes from its own --out file, so a cell that does not finish inside the
# 2 h cap simply gets another allocation; nothing is recomputed.
for d in "${DIRS[@]}"; do
  [ -s "$d/round_sequences.csv" ] || { log "  skip fold (no trajectory): $(basename "$d")"; continue; }
  for attempt in 1 2 3 4 5 6; do
    have="$(rows_of "$d/fold_rounds.csv")"
    [ "$have" -ge "$WANT_FOLD" ] && { log "  folded $(basename "$d"): $have rows"; break; }
    jid="$(submit --time=02:00:00 scripts/launchers/submit_fold.sh "$d" \
           --input "$d/round_sequences.csv" --out "$d/fold_rounds.csv")" \
      || { log "  FAILED to submit fold for $(basename "$d")"; break; }
    log "  fold $(basename "$d") pass $attempt (have $have/$WANT_FOLD) -> job $jid"
    wait_for "$jid" || true
  done
done

log "################ inventory"
for d in "${DIRS[@]}"; do
  log "  $(basename "$d"): traj $(rows_of "$d/round_sequences.csv")/$WANT_FOLD, "\
"folded $(rows_of "$d/fold_rounds.csv")/$WANT_FOLD"
done
log "ALL DONE -- plot with: python scripts/plots/plot_round_trajectory.py"
