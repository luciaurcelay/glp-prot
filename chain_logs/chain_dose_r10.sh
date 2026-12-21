#!/bin/bash
# The edit-budget dose curve at r10: 2.5% / 5% / 10% of L, at BOTH hosts.
#
# WHAT IT IS FOR. C1 of docs/steering_paper_outline.md currently rests on a POOLED mean
# (+0.159 at 8M, +0.193 at 650M) against §61's between-run SD of 0.047 property / 2.31
# pLDDT. A pooled mean at ~4x the seed SD is one number; a MONOTONE dose-response of the
# same contrast across three budgets is a different kind of evidence, and the seed term
# cannot produce a monotone trend in a quantity it perturbs independently per run. The
# quantity plotted is therefore NOT each arm's property (that rises with budget in both
# arms, trivially) but the corrected-minus-naive GAP as a function of R x T.
#
# WHY THIS IS A BUDGET AXIS AND NOT A STEERING AXIS. §60.1 showed R and T matter only
# through their product -- the nine (R,T) cells collapse onto one curve per host. So
# "10 rounds x {2.5, 5, 10}%" is three points of R x T (~34 / 67 / 134 edits at the gravy
# held-out median L=134), not three strengths of push. The push is alpha, and that grid is
# unchanged here. Say "budget", never "more steering", when quoting this.
#
# AND IT IS THE CURVE §4.2 NEEDS. The matched-efficacy comparison for the CORRECTION
# cannot be done at matched R x T: unlike the site-selection contrasts (§60.3, where
# efficacy is null in every cell, |delta| <= 0.089, every p >= 0.14, so matched budget IS
# matched efficacy), the correction's effect *is* efficacy, so at equal budget the
# corrected arm has moved further and its pLDDT is not comparable. Three budgets x two
# arms is the minimum needed to read the two curves HORIZONTALLY, i.e. interpolate each
# arm's foldability at equal property gain. That is what §57 was going to measure and
# never did; this gets it from the dose grid instead of a separate cell.
#
# ALPHAS ARE 0,1,5 AND NOT THE SEVEN-ALPHA GRID. Forced: the 650M f10 cell already on disk
# (steering_diffmean_hydro_hre_random_gravy_r10_f10_n20_650m1b, §59) is a 0/1/5 cell, and
# the dose curve has to be read across budgets within one host. A seven-alpha cell would
# change the row count and break that pairing -- and §61 is precisely the entry showing
# that plain and _a7 runs of one configuration are not interchangeable.
#
# MASK RULE IS `random` ONLY. The contrast under test is corrected-vs-naive at matched
# sites; GPS is defined without the site-selection axis (§62), and that axis is what C3
# reports as unmeasurable. Adding off_manifold here would double the cost to decorate a
# claim the paper does not make.
#
# CELL INVENTORY. 650M needs two new cells (f10 exists); 8M needs three -- it has no
# fractional cell at all, only the t2/t4/t8 counts. Hence the asymmetry in the stages.
#
# THE 8M CELLS CARRY NAME_TAG `_dose`. Not cosmetic and not for RunLogger alone: the 8M
# family's figure loaders glob that output dir, and `relatedness` already falls back to
# untagged 3-alpha cells there (commit 57c515c). An untagged new 8M cell is a chance for a
# figure to silently source a different run; a tag makes that impossible. The 650M cells
# keep `_650m1b` because they JOIN an existing family.
#
# BOTH ARMS IN ONE JOB per cell, as everywhere on this branch: run_steering.py refuses
# `--arms corrected` in clamp mode, and here it is right for the reason §61 gives -- the
# two arms moved in opposite directions between runs, so Var(corrected - naive) exceeds
# either arm's and a borrowed naive would understate the term the gap is read against.
#
#   nohup setsid bash chain_logs/chain_dose_r10.sh > chain_logs/dose_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

ALPHAS="0,1,5"
NSEQ=20
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs

OUT8=runs/uniref50_500m_4096_d24_steering
CFG8=configs/configs_lucia/esm8m_500m_4096_d24.yaml
TAG8=_dose

OUT650=runs/esm650m_1b_stream_d24_steer
CFG650=configs/esm650m_1b_stream_d24_steer.yaml
TAG650=_650m1b
CONTRAST650="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.dose.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.dose.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.dose.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.dose.$$; return 1; fi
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

run_stage() {           # run_stage <label> <sbatch args...>
  local label="$1"; shift
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; gen and fold both resume)"
}

# A fractional cell is told apart from a count cell only after the fact, by the PAIR
# (mask_fraction set, n_mutations null) -- run_steering.py:719 takes k = n_mutations when
# it is set, which is what made the recorded mask_fraction inert in every pre-§59 cell.
# This is the check the §59 chain spent a smoke job on; here it runs on the real cells,
# after the cheap host, and stops the chain before the expensive one.
assert_fractional() {   # assert_fractional <leaf> <expected-fraction>
  # One `local` per line: under `set -u` this bash declares every name in a multi-name
  # `local` before assigning any, so `local a="$1" b="$RUNS/$a"` dies on "a: unbound
  # variable". That is what killed the 14:36 launch after stage 1 had already passed.
  local leaf="$1"
  local want="$2"
  local ss="$RUNS/$leaf/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  grep -q "\"mask_fraction\": $want" "$ss" || { log "GATE FAILED: $leaf does not record mask_fraction $want"; return 1; }
  grep -q '"n_mutations": null' "$ss" || { log "GATE FAILED: $leaf has a non-null n_mutations -- a count budget overrode the fraction"; return 1; }
  log "gate ok: $leaf is a true fractional cell (mask_fraction $want, n_mutations null)"
}

# ------------------------------------------------------------------------ preflight
for f in "$CFG8" "$CFG650" "$CONTRAST650" scripts/launchers/_cell_tag.sh \
         scripts/launchers/submit_huang_regime.sh scripts/launchers/submit_gps0_650m.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The 650M f10 cell is the third point of that host's curve and is NOT regenerated.
F10="$OUT650/steering_diffmean_hydro_hre_random_gravy_r10_f10_n${NSEQ}${TAG650}"
[ -s "$F10/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no existing 650M f10 cell at $F10"; exit 1; }
[ -s "$F10/fold_confidence.csv" ] || log "WARNING: the existing 650M f10 cell is unfolded; its pLDDT point will be missing"
log "preflight ok: configs, contrast, helpers, existing 650M f10 cell"

DIRS8=(); DIRS650=()

# -------------------------------------- stage 1: 8M, all three budgets in one allocation
# Cheapest host first, and it carries the gate: if the fractional path does not reach
# --mask-fraction under this config, it fails here for ~20 min of acc_debug instead of
# after the 650M stages.
log "################ stage 1: 8M, cells 10:2.5% 10:5% 10:10%, rule random, both arms"
# DOSE_SKIP_8M=1 resumes a run whose 8M stage already COMPLETED (the 14:36 launch did,
# before the `local` bug below aborted the chain). Generation is resumable, but a
# re-submission would still spend an acc_debug slot re-reading 720 finished rows.
# Exported, not --wrap: submit_huang_regime.sh carries its own account/qos/gres headers,
# and --wrap would discard them. --export=ALL because GLP_ALPHAS is comma-valued and
# GLP_CELLS is space-valued.
export GLP_STEER_CONFIG="$CFG8" GLP_SELECTION=random GLP_PROPERTY=gravy
export GLP_CELLS="10:2.5% 10:5% 10:10%" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG8"
if [ "${DOSE_SKIP_8M:-0}" = "1" ]; then
  log "stage 1 SKIPPED (DOSE_SKIP_8M=1); the gate below still runs on its output"
else
  run_stage "gen/8m" --export=ALL --time=02:00:00 scripts/launchers/submit_huang_regime.sh
fi
for F in f2.5 f5 f10; do
  DIRS8+=("$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_${F}_n${NSEQ}${TAG8}")
done
assert_fractional "steering_diffmean_hydro_hre_random_gravy_r10_f5_n${NSEQ}${TAG8}" "0.05" \
  || { log "ABORTING before the 650M stages: the 8M cells are not fractional"; exit 1; }

# --------------------------------------------- stages 2-3: 650M + 1B GLP, one cell each
# One cell per job: r10 at this host is ~45 min for 240 rows (the §59 chain budgeted 1:30
# for two such cells), and acc_debug caps at 2h with one job in flight at a time.
export GLP_STEER_CONFIG="$CFG650"
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT650"
export GLP_CONTRAST="$CONTRAST650"
export GLP_RULES="random"
export GLP_ALPHAS="$ALPHAS"
export GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG650"
for CELL in "10:2.5%" "10:5%"; do
  F="f${CELL##*:}"; F="${F%\%}"
  log "################ stage: 650M+1B, cell $CELL"
  # --export=ALL: GLP_ALPHAS is comma-valued and sbatch --export=VAR=a,b truncates at the
  # first comma (the project's recorded sbatch --export comma bug).
  GLP_CELLS="$CELL" run_stage "gen/650m $CELL" --export=ALL --time=01:15:00 \
    scripts/launchers/submit_gps0_650m.sh
  DIRS650+=("$OUT650/steering_diffmean_hydro_hre_random_gravy_r10_${F}_n${NSEQ}${TAG650}")
done

# ---------------------------------------------------------------------------- folding
# The existing f10 cell is included only if it still needs folding; folding is idempotent
# but acc_debug minutes are not.
FOLD=("${DIRS8[@]}" "${DIRS650[@]}")
[ -s "$F10/fold_confidence.csv" ] || FOLD+=("$F10")
log "################ folding ${#FOLD[@]} cells: ${FOLD[*]}"
run_stage "fold" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${FOLD[@]}"

# -------------------------------------------------------------------------- inventory
# 240 rows per cell: 3 alphas x 2 directions x 20 inits x 2 arms. Short of that is a
# partial run, not a dose point -- and a missing point breaks monotonicity by absence.
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS8[@]}" "${DIRS650[@]}" "$F10"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "ALL DONE -- the gap-vs-budget read and the horizontal (matched-property) read are"
log "both still to be written; no analysis script exists for this axis yet."
