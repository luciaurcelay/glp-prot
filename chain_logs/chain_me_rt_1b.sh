#!/bin/bash
# The MATCHED-EFFICACY campaign: the R x T grid at the 1B prior, both hosts, all three
# properties, with AND without replacement. 12 blocks x 9 cells = 108 cells, generated
# and folded.
#
# WHAT IS MISSING AND WHY THIS IS THE GAP. Matched efficacy is read off an R x T grid
# (plot_hre_matched_efficacy.py, CELLS = {4,8,16} rounds x {2,4,8} absolute sites). That
# grid exists only at 8M/500M and 650M/100M; at the 1B prior there is a single r8xt4 cell
# per host, and there are ZERO without-replacement R x T cells anywhere. The r10 x fraction
# dose grid IS complete at 1B for both schedules, but it is a different parameterisation
# and plot_hre_matched_efficacy does not read it.
#
# WHY IT ALSO CHANGES THE ALPHA AXIS. On the dose grid the estimator does not resolve:
# every matched-property delta's CI spans zero and at the 5% and 10% anchors
# plot_so3_matched_efficacy_2x3.py reports "no bracketing pair" in all six columns, because
# the corrected arm gains more than any naive cell reaches. Bracketing needs either more
# budget -- CAPPED for the norep half, since the loop stops once every position has been
# resampled (run_steering.py:697), so R*T <= L and 16x8=128 is already at the median
# length -- or more alpha, which is capped by nothing structural. So alpha is the only axis
# open to both schedules, which is why this chain picks its grid from the pilot instead of
# hardcoding one.
#
# THE ALPHA GRID IS CHOSEN BY A PREREGISTERED RULE, NOT BY EYE. chain_logs/pilot_alpha_hi.sh
# extends charge r10xf10 to alpha 0,5,7,10,15,20 and reports the naive arm's GATED gain
# beside the degenerate fraction. Rule, fixed here before the pilot has run:
#   - gated gain at a20 > at a5 AND degenerate <= 10% at a20  -> ALPHAS=0,1,5,10,20
#   - else the same test at a10                               -> ALPHAS=0,1,5,10
#   - else                                                     -> ALPHAS=0,1,5
# The fallback is the canonical grid plot_hre_matched_efficacy defaults to (--alphas 1,5,
# differenced against 0), so a null pilot still leaves this campaign worth running: it
# supplies the 1B prior and the whole norep half regardless.
# A gain that appears only UNGATED is the failure the pilot exists to catch and the rule
# reads the gated column only (CLAUDE.md finding 6).
#
# BUDGET, MEASURED NOT GUESSED. Per cell, rows = nalphas x 2 directions x 20 inits x 2 arms.
# Generation per 9-cell block = rows x (4+8+16) x 3 round-units. At 8M ~1480 row-rounds/min
# (job 49899619) and 650M ~249/min. With 3 alphas that is ~14 min per 8M block and ~81 min
# per 650M block; folding is the larger half at ~11 min per 240-row cell. Twelve blocks:
# roughly 10 h generation + 20 h folding = ~30 h with 3 alphas, ~50 h with 5. At acc_debug
# (2 h cap, one job at a time) that is DAYS, not a night. 8M runs first so its half is
# readable while 650M is still going, and every block folds immediately after it generates
# so a death loses one block and not the campaign.
#
#   nohup setsid bash chain_logs/chain_me_rt_1b.sh \
#     > chain_logs/mert_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
NSEQ=20
CELLS_ALL="4:2 4:4 4:8 8:2 8:4 8:8 16:2 16:4 16:8"

EVAL8="$DATA/uniref50_100m/swissprot/processed"
EVAL650="$DATA/esm650m_pilot_l18/swissprot/processed"
CFG8=configs/esm8m_1b_stream_d24_steer.yaml
CKPT8="$RUNS/esm8m_1b_stream_d24"
OUT8=runs/esm8m_1b_stream_d24_steer
CFG650=configs/esm650m_1b_stream_d24_steer.yaml
CKPT650="$RUNS/esm650m_1b_stream_d24"
OUT650=runs/esm650m_1b_stream_d24_steer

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

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.me.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.me.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.me.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.me.$$; return 1; fi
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

# Match a REAL invocation of a driver script, not any process that merely MENTIONS it.
# `pgrep -f NAME` searches the whole command line, so the interactive shell that launched
# this chain -- whose own command line ended in a `pgrep -af "...|chain_rel_r10_1b_sched.sh|
# pilot_alpha_hi.sh|..."` status echo -- matched both of the scripts this chain waits for.
# The chain then waited from 00:59 on 2026-12-09 for the process that had started it, with
# an empty queue and both prerequisites long finished. Anchoring to `^bash <path>$` matches
# the invocation and nothing that quotes it.
running() { pgrep -f "^(/bin/)?bash [^ ]*/?$1\$" >/dev/null 2>&1; }

# --------------------------------------------------------- wait for what is already queued
log "waiting for the r10 schedule grid and the alpha pilot to finish"
while :; do
  dq=0
  running "chain_rel_r10_1b_sched\\.sh" && dq=1
  running "pilot_alpha_hi\\.sh"         && dq=1
  squeue -u "$USER" -h -o %i 2>/dev/null | grep -q . && dq=1
  [ "$dq" = 0 ] && { log "queue clear and no drivers; proceeding"; break; }
  sleep 300
done

# ------------------------------------------------------------- the preregistered alpha rule
PILOT_CSV="$RUNS/esm8m_1b_stream_d24_steer/steering_diffmean_charge_pilot_ahi_charge_r10f10_8m1b/expB_diffmean_charge.csv"
ALPHAS="$(python - "$PILOT_CSV" <<'PY'
# Prints the alpha grid the preregistered rule selects. Falls back to the canonical
# 0,1,5 on ANY doubt -- a missing pilot, an unreadable one, or a null result.
import csv, os, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, "scripts")
FALLBACK = "0,1,5"
p = sys.argv[1]
if not os.path.exists(p):
    print(FALLBACK); raise SystemExit
try:
    import _bootstrap  # noqa: F401
    from glp_plm.eval.steering_properties import is_degenerate_row
    keep, tot, deg = defaultdict(list), defaultdict(int), defaultdict(int)
    for r in csv.DictReader(open(p)):
        try: a = float(r["alpha"])
        except (TypeError, ValueError): continue
        if str(r.get("corrected", "")).strip().lower() in ("1", "true", "yes"): continue
        sgn = 1 if r.get("direction", "up") == "up" else -1
        tot[a] += 1
        if is_degenerate_row(r): deg[a] += 1
        else: keep[a].append(sgn * float(r["delta_prop"]))
    if not keep.get(0.0) or not keep.get(5.0):
        print(FALLBACK); raise SystemExit
    base = st.mean(keep[0.0])
    g5 = st.mean(keep[5.0]) - base
    for hi, grid in ((20.0, "0,1,5,10,20"), (10.0, "0,1,5,10")):
        if keep.get(hi) and tot.get(hi):
            if st.mean(keep[hi]) - base > g5 and deg[hi] / tot[hi] <= 0.10:
                print(grid); raise SystemExit
    print(FALLBACK)
except Exception:
    print(FALLBACK)
PY
)"
ALPHAS="${ALPHAS:-0,1,5}"
NALPHA=$(( $(echo "$ALPHAS" | tr -cd ',' | wc -c) + 1 ))
WANT=$(( NALPHA * 2 * NSEQ * 2 ))
log "alpha grid from the preregistered rule: $ALPHAS  ($NALPHA alphas -> $WANT rows/cell)"

# ------------------------------------------------------------------------- preflight
for P in gravy charge instability; do
  [ -s "${CONTRAST8[$P]}" ]   || { log "PREFLIGHT FAILED: no 8M $P contrast"; exit 1; }
  [ -s "${CONTRAST650[$P]}" ] || { log "PREFLIGHT FAILED: no 650M $P contrast"; exit 1; }
done
for C in "$CKPT8" "$CKPT650"; do
  [ -s "$C/checkpoints/glp_final.pt" ] || { log "PREFLIGHT FAILED: no checkpoint at $C"; exit 1; }
done
[ -x scripts/launchers/submit_huang_regime.sh ] || [ -e scripts/launchers/submit_huang_regime.sh ] \
  || { log "PREFLIGHT FAILED: no submit_huang_regime.sh"; exit 1; }
log "preflight ok"

DONE_DIRS=()

# ---------------------------------------------------------------- twelve blocks, 8M first
for HOST in 8m 650m; do
  # NOT `GROUPS`: that is one of bash's own variables (the caller's Unix group ids).
  # Assigning to it is silently ignored -- no error, no exit status -- so the array kept
  # the group ids, and on 2026-12-09 this block loop ran one partial iteration and jumped
  # straight to the inventory, reporting ALL DONE in the same second with nothing
  # submitted. `bash -n` passes and the nesting is correct; only a `set -x` trace shows it.
  if [ "$HOST" = 8m ]; then
    CFG="$CFG8"; CKPT="$CKPT8"; EVAL="$EVAL8"; OUT="$OUT8"; HTAG=_me8m1b
    CELLGROUPS=("$CELLS_ALL")
  else
    CFG="$CFG650"; CKPT="$CKPT650"; EVAL="$EVAL650"; OUT="$OUT650"; HTAG=_me650m1b
    # 650M is ~6x slower per row-round; three cells an allocation keeps each inside the cap.
    CELLGROUPS=("4:2 4:4 4:8" "8:2 8:4 8:8" "16:2 16:4 16:8")
  fi
  for SCHED in repl norep; do
    if [ "$SCHED" = norep ]; then STAG=_norep; EXTRA=(--mask-without-replacement)
    else STAG=""; EXTRA=(); fi
    for P in gravy charge instability; do
      if [ "$HOST" = 8m ]; then CON="${CONTRAST8[$P]}"; else CON="${CONTRAST650[$P]}"; fi
      TAG="${HTAG}${STAG}"
      log "################ $HOST/1B $SCHED $P -- 9 cells, alphas $ALPHAS"

      # ---- generation, group by group, resubmitting while any cell of the group is short
      for G in "${CELLGROUPS[@]}"; do
        for attempt in 1 2 3 4; do
          short=0
          for C in $G; do
            d="$OUT/steering_diffmean_${LEAF[$P]}_hre_random_${P}_r${C%%:*}_t${C##*:}_n${NSEQ}${TAG}"
            [ "$(rows_of "$d/expB_diffmean_${P}.csv")" -ge "$WANT" ] || short=1
          done
          [ "$short" = 0 ] && { log "  cells [$G] complete"; break; }
          # Comma- and space-valued vars must be EXPORTED and carried by --export=ALL:
          # sbatch --export=VAR=a,b truncates at the first comma (the 2026-12-05 bug).
          export GLP_STEER_CONFIG="$CFG" GLP_TRAINED_RUN="$CKPT" GLP_EVAL_DIR_STEER="$EVAL" \
                 GLP_CONTRAST="$CON" GLP_PROPERTY="$P" GLP_SELECTION=random \
                 GLP_NAME_TAG="$TAG" GLP_CELLS="$G" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
          jid="$(submit --export=ALL --time=02:00:00 \
                 scripts/launchers/submit_huang_regime.sh "${EXTRA[@]}")" \
            || { log "  FAILED to submit [$G]"; break; }
          log "  gen $HOST/$SCHED/$P [$G] attempt $attempt -> job $jid"
          wait_for "$jid" || true
        done
      done

      # ---- folding, two cells an allocation (submit_fold_many resumes on its own clock)
      pend=()
      for C in $CELLS_ALL; do
        d="$OUT/steering_diffmean_${LEAF[$P]}_hre_random_${P}_r${C%%:*}_t${C##*:}_n${NSEQ}${TAG}"
        [ -d "$d" ] || continue
        DONE_DIRS+=("$d:$P")
        [ "$(rows_of "$d/fold_confidence.csv")" -ge "$WANT" ] && continue
        pend+=("$d")
      done
      i=0
      while [ "${#pend[@]}" -gt 0 ]; do
        i=$((i+1))
        a="${pend[0]}"; b="${pend[1]:-}"
        jid="$(submit --time=02:00:00 scripts/launchers/submit_fold_many.sh "$a" ${b:+"$b"})" \
          || { log "  FAILED to submit fold batch $i"; break; }
        log "  fold $HOST/$SCHED/$P batch $i -> job $jid"
        wait_for "$jid" || true
        left=()
        for d in "${pend[@]}"; do
          [ "$(rows_of "$d/fold_confidence.csv")" -ge "$WANT" ] || left+=("$d")
        done
        # No progress at all means a real failure, not a timeout: stop folding this block
        # rather than resubmitting the same broken pair until the chain is out of night.
        if [ "${#left[@]}" -eq "${#pend[@]}" ]; then
          log "  WARNING: fold batch $i moved nothing; leaving $P/$SCHED/$HOST partly unfolded"
          break
        fi
        pend=("${left[@]}")
      done
      log "  block done: $HOST/$SCHED/$P"
    done
  done
done

# ------------------------------------------------------------------------- inventory
log "################ inventory (want rows=$WANT and folded=$WANT per cell)"
for spec in "${DONE_DIRS[@]}"; do
  d="${spec%:*}"; c="${spec##*:}"
  log "  $(basename "$d"): rows=$(rows_of "$d/expB_diffmean_$c.csv") folded=$(rows_of "$d/fold_confidence.csv")"
done
log "ALL DONE -- read with plot_hre_matched_efficacy.py per (host, schedule):"
log "  python scripts/plots/plot_hre_matched_efficacy.py --steer-root $OUT8 --name-tag _me8m1b \\"
log "      --arm-contrast random --metric plddt --alphas ${ALPHAS#0,}"
log "The script's STEER_ROOT/NAME_TAG/--property select one block; it has no schedule axis,"
log "so the with-vs-without comparison needs one added (same shape as --name-tag)."
