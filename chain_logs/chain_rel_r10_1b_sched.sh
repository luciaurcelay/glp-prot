#!/bin/bash
# The efficacy family at the 1B prior as a (host x masking schedule) grid: TWELVE runs.
# 8M and 650M, with and without replacement, all three properties, 10 rounds.
#
# WHY r10 AND NOT r30. Under `--mask-without-replacement` the loop stops once every
# position has been resampled, so n_rounds above 1/mask_fraction is INERT
# (run_steering.py:697). At 10% of L, 1/0.10 = 10. So r10 is the ONLY round count at this
# mask fraction where the two schedules are comparable: with replacement it is 10 Gibbs
# sweeps, without replacement it is exactly one full pass, and both rewrite the same number
# of positions. An r30 norep run would be a 10-round run wearing an r30 name, and putting
# it beside an r30 repl run moves rounds together with the schedule -- not a schedule A/B.
# This supersedes chain_rel_n40_1b.sh (r30, repl only), whose driver was stopped mid-chain;
# its first run (8M gravy r30) was left to finish and is a valid r30 cell, not part of this
# grid.
#
# THE ALPHA GRID IS ABSOLUTE AND IS COPIED, NOT DERIVED. 14.5's grid
# 0,0.032117,...,0.642336 with `--alpha-mode relative`. In relative mode alpha is a fraction
# of mean||h||, so the SAME numbers are comparable across properties AND across hosts even
# though d_model is 640 vs 2560 -- which is what makes a two-host figure legitimate at all.
# Do not rescale it for 650M. `--alpha-mode relative` also REQUIRES an explicit --alphas.
#
# CONTRASTS ARE VERIFIED BY NORM, NOT BY NAME, and the 8M gravy one is the copy that
# carries `mean_act_norm` -- the other copy predates it and run_steering.py refuses it at
# argparse time under relative alpha (that is what killed jobs 49897136/97).
#
# NO FOLDING. This grid feeds the efficacy figure only (plot_so3_steering_effect_grid.py),
# which reads no pLDDT. Folding 12 x 1120 sequences for a figure that ignores them would
# cost more than the generation. Fold later if a naturalness read is wanted.
#
# BUDGET. 1120 rows x 10 rounds = 11200 row-rounds per run. Measured 2026-12-09: 8M does
# ~1480 row-rounds/min (job 49899619: 1112 rows x 30 rounds in 22.5 min) -> ~12 min a run
# with model load; 650M ~249/min -> ~55 min, inside the 2h cap. ~7 h for all twelve.
# 8M first, so its complete 2x3 is readable while 650M is still running.
#
#   nohup setsid bash chain_logs/chain_rel_r10_1b_sched.sh \
#     > chain_logs/relr10_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
ALPHAS="0,0.032117,0.064234,0.128467,0.256934,0.385402,0.642336"
NSEQ=40
WANT_ROWS=1120        # 7 alphas x 2 directions x 40 inits x 2 arms
ROUNDS=10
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
  [gravy]="$CRG/steering_diffmean_hydro/gravy_contrast.json"
  [charge]="$CRG/steering_diffmean_charge/charge_contrast.json"
  [instability]="$CRG/steering_diffmean_instability/instability_contrast.json"
)
declare -A CONTRAST650=(
  [gravy]="$C650/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
  [charge]="$C650/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json"
  [instability]="$C650/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json"
)
declare -A LEAF=([gravy]=hydro [charge]=charge [instability]=instability)
declare -A NORM8=([gravy]=3.7036 [charge]=2.9446 [instability]=3.3343)

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.r10.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.r10.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.r10.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.r10.$$; return 1; fi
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

# Resubmit until the CSV holds WANT_ROWS. run_steering.py appends to its partial CSV and
# resumes, so a TIMEOUT is an expected outcome at 650M, not a fault. Re-entering the whole
# chain is cheap by construction: a finished run is skipped without an allocation.
run_until_rows() {   # run_until_rows <label> <csv> <max-attempts> -- <sbatch args...>
  local label="$1" csv="$2" max="$3"; shift 3; [ "$1" = "--" ] && shift
  local attempt=0 before after jid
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
    if [ "$after" -ge "$WANT_ROWS" ]; then log "$label complete: $after rows"; return 0; fi
    if [ "$after" -le "$before" ] && [ "$attempt" -ge 2 ]; then
      log "WARNING: $label made no progress ($before -> $after) on attempt $attempt; stopping it"
      return 1
    fi
    log "$label at $after/$WANT_ROWS rows; resubmitting to resume"
  done
  log "WARNING: $label still at $(rows_of "$csv")/$WANT_ROWS after $max allocations"
  return 1
}

# The five things a run NAME cannot prove. SS64 is what a silently-wrong checkpoint costs;
# `norep` in a leaf proving nothing is the same failure waiting to happen, so the schedule
# is checked against what the run RECORDED, not against its name.
assert_run() {   # assert_run <run-dir> <property> <want-norep 0|1> [expected-norm]
  local dir="$1" prop="$2" wantnorep="$3" want="${4:-}" verdict
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  verdict="$(python - "$ss" "$prop" "$wantnorep" "$ROUNDS" "$want" <<'PY'
import json, sys
ss, prop, wantnorep, rounds, want = sys.argv[1:6]
s = json.load(open(ss))
if s.get("alpha_mode") != "relative":
    print("records alpha_mode=%r, not relative" % (s.get("alpha_mode"),)); raise SystemExit
if s.get("steered_property") != prop:
    print(f"is a {s.get('steered_property')!r} run, not {prop}"); raise SystemExit
got = bool(s.get("mask_without_replacement"))
if got != (wantnorep == "1"):
    print(f"records mask_without_replacement={got}, wanted {wantnorep=='1'}"); raise SystemExit
if s.get("n_rounds") is not None and int(s["n_rounds"]) != int(rounds):
    print(f"ran {s['n_rounds']} rounds, not {rounds}"); raise SystemExit
if want:
    vn = s.get("vector_norm")
    if vn is None:
        print("has no vector_norm"); raise SystemExit
    if abs(float(vn) - float(want)) > 5e-4:
        print(f"loaded a contrast with ||v||={vn:.4f}, expected {float(want):.4f}"); raise SystemExit
print("OK")
PY
)" || { log "GATE FAILED: could not read $ss"; return 1; }
  [ "$verdict" = "OK" ] || { log "GATE FAILED: $dir $verdict"; return 1; }
  log "gate ok: $(basename "$dir")"
}

# ---------------------------------------------------- wait for the r30 job still in flight
if squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; then
  log "waiting for the in-flight job(s) to clear (acc_debug is one at a time)"
  while squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; do sleep 120; done
  log "queue clear"
fi

# ------------------------------------------------------------------------- preflight
for f in "$CFG8" "$CFG650" scripts/launchers/submit_steering.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
for P in gravy charge instability; do
  [ -s "${CONTRAST8[$P]}" ]   || { log "PREFLIGHT FAILED: no 8M $P contrast"; exit 1; }
  [ -s "${CONTRAST650[$P]}" ] || { log "PREFLIGHT FAILED: no 650M $P contrast"; exit 1; }
  python - "${CONTRAST8[$P]}" "${CONTRAST650[$P]}" <<'PY' || exit 1
import json, sys
for p in sys.argv[1:]:
    if json.load(open(p)).get("mean_act_norm") is None:
        print(f"PREFLIGHT FAILED: {p} has no mean_act_norm; relative alpha will be refused")
        raise SystemExit(1)
PY
done
for C in "$CKPT8" "$CKPT650"; do
  for F in glp_final.pt rep_statistics.pt; do
    [ -s "$C/checkpoints/$F" ] || { log "PREFLIGHT FAILED: no $F at $C"; exit 1; }
  done
done
log "preflight ok: configs, both 1B checkpoints, six contrasts all carrying mean_act_norm"

DIRS=()

# ----------------------------------------------------------- twelve runs, cheap host first
for HOST in 8m 650m; do
  if [ "$HOST" = 8m ]; then
    CFG="$CFG8"; OUT="$OUT8"; CKPT="$CKPT8"; EVAL="$EVAL8"; HTAG=_8m1b; MAXA=2
  else
    CFG="$CFG650"; OUT="$OUT650"; CKPT="$CKPT650"; EVAL="$EVAL650"; HTAG=_650m1b; MAXA=4
  fi
  for SCHED in repl norep; do
    if [ "$SCHED" = norep ]; then STAG=_norep; EXTRA=(--mask-without-replacement); WN=1
    else STAG=""; EXTRA=(); WN=0; fi
    for P in gravy charge instability; do
      if [ "$HOST" = 8m ]; then CON="${CONTRAST8[$P]}"; WANT="${NORM8[$P]}"
      else CON="${CONTRAST650[$P]}"; WANT=""; fi
      NAME="rel_${P}_n40_r10${STAG}${HTAG}"
      DIR="$OUT/steering_diffmean_${LEAF[$P]}_${NAME}"
      CSV="$DIR/expB_diffmean_${P}.csv"
      DIRS+=("$DIR:$P")
      log "################ $HOST/1B, $P, $SCHED, relative alpha, n$NSEQ x 2 dirs, r$ROUNDS"
      run_until_rows "gen/$HOST/$SCHED/$P" "$CSV" "$MAXA" -- --time=02:00:00 \
        scripts/launchers/submit_steering.sh B "$NAME" "$CFG" "$ALPHAS" "" \
          --property "$P" --alpha-mode relative \
          --directions up,down --max-heldout "$NSEQ" \
          --n-rounds "$ROUNDS" --t-start "$TSTART" --temperature 1.0 \
          --mask-fraction "$FRACTION" --mask-selection random \
          "${EXTRA[@]}" \
          --contrast "$CON" --eval-dir "$EVAL" \
          --ckpt "$CKPT/checkpoints/glp_final.pt" \
          --scaler "$CKPT/checkpoints/rep_statistics.pt"
      # Gate the FIRST run of each (host, schedule) block. The schedule check is the point:
      # a `norep` leaf is a filename, mask_without_replacement in summary.json is evidence.
      if [ "$P" = gravy ]; then
        assert_run "$DIR" "$P" "$WN" "$WANT" \
          || { log "ABORTING $HOST/$SCHED: its first run is not what it claims to be"; exit 1; }
      fi
    done
  done
done

# ------------------------------------------------------------------------- inventory
log "################ inventory (want rows=$WANT_ROWS per run)"
for spec in "${DIRS[@]}"; do
  d="${spec%:*}"; c="${spec##*:}"
  log "  $(basename "$(dirname "$d")")/$(basename "$d"): rows=$(rows_of "$d/expB_diffmean_$c.csv")"
done
log "################ drawing the grid"
python scripts/plots/plot_so3_steering_effect_grid.py --rows 8m,8m_norep,650m,650m_norep 2>&1 || \
  log "WARNING: grid plot failed (its ROWS may still need the r10 keys)"
log "ALL DONE"
