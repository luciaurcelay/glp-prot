#!/bin/bash
# §63: push EVERY residue, then repair only the ones the prior scores worst.
#
# Every run on this branch steers only the T positions masked that round, leaving the
# context the LM head reads untouched. Huang et al. §3.2 steer every token, and CLAUDE.md
# carries that as the untested deviation. `--steer-scope all` implements it, and the
# correction is then aimed at a subset chosen from the WHOLE protein (L≈134) instead of
# from the T=4 that happen to be masked.
#
# **Why m = 4 = T.** That keeps the correction budget identical to the existing masked
# cell, which corrects exactly its 4 masked positions. The contrast is then clean: same
# number of repaired residues, CHOSEN FREELY versus FORCED to be the masked ones. Any
# other m would confound aim with dose, which is the mistake §59.1 wrote the `random`
# control to avoid.
#
# This is also the candidate pool §59 never had. At R8×T4 it chose m of T=4, so `random`
# and the targeted rule overlapped by m²/T and a null could not be told from insufficient
# power (§59's own note). Picking 4 of ~134 they almost never coincide.
#
# Three cells, 650M + the 1B prior, R8×T4, gravy, alphas 0/1/5, n20, mask rule `random`
# throughout so the ONLY thing moving is the steering scope and the repair target:
#   _sa_off4  steer all · repair the 4 most off-manifold      <- the method under test
#   _sa_rnd4  steer all · repair 4 at random                  <- the aim control
#   _sa_all   steer all · repair everything                   <- Huang-faithful full version
#
# Each cell carries BOTH arms, and under `--steer-scope all` the naive arm is itself
# informative: it is steering every residue with no correction at all, i.e. the faithful
# Huang baseline this repo has never run. The existing `_650m1b_a7` cell supplies the
# fourth corner (steer masked · repair those masked = GPS-base).
#
# Read against §61: the between-run SD on a foldability contrast is 2.31 pLDDT, so judge
# the structure axis only if something clears ~2x that. The property axis (SD 0.047) is
# where a real effect would show first.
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
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.sc.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.sc.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.sc.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.sc.$$; return 1; fi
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

# ------------------------------------------------------------------- preflight
export GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT"
export GLP_CONTRAST="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
export GLP_RULES="random"
export GLP_CELLS="8:4"
export GLP_ALPHAS="$ALPHAS"
export GLP_NSEQ=20

for f in "$GLP_STEER_CONFIG" "$GLP_CONTRAST" \
         "$GLP_TRAINED_RUN/checkpoints/glp_final.pt" \
         "$GLP_TRAINED_RUN/checkpoints/rep_statistics.pt" scripts/launchers/_cell_tag.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The masked-scope cell these are read against must exist, or there is no reference.
REF="$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}_650m1b_a7"
[ -s "$REF/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no reference cell at $REF"; exit 1; }
# --steer-scope must exist in this checkout, or the flag is silently dropped by argparse
# into an error we would only see per-job.
grep -q '"--steer-scope"' scripts/run_steering.py || { log "PREFLIGHT FAILED: --steer-scope not in run_steering.py"; exit 1; }
log "preflight ok: config, contrast, checkpoint, scaler, cell-tag helper, reference cell, flag"

# ------------------------------------------------------------------- generation
DIRS=()
run_cell() {   # run_cell <tag> <time> [extra run_steering args...]
  local tag="$1" tlim="$2"; shift 2
  export GLP_NAME_TAG="_650m1b_$tag"
  log "################ cell $tag -> hre_random_gravy_${CELLTAG}${GLP_NAME_TAG}"
  # --export=ALL because GLP_ALPHAS is comma-valued (the sbatch --export comma bug).
  run_stage "gen/$tag" --export=ALL --time="$tlim" \
    scripts/launchers/submit_gps0_650m.sh --steer-scope all "$@"
  DIRS+=("$OUT/steering_diffmean_hydro_hre_random_gravy_${CELLTAG}${GLP_NAME_TAG}")
}

run_cell off4 01:00:00 --correct-selection off_manifold --n-correct "$M"
run_cell rnd4 01:00:00 --correct-selection random       --n-correct "$M"
# `all` repairs ~134 rows per round against the others' 4, so the SDEdit pass is ~30x the
# work. Two hours, not one.
run_cell sall 02:00:00

# ------------------------------------------------------------------- folding
log "################ folding ${#DIRS[@]} cells: ${DIRS[*]}"
run_stage "fold" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS[@]}"

# ------------------------------------------------------------------- inventory
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  s=$(python -c "import json,sys;j=json.load(open('$d/metrics/summary.json'));print(j.get('steer_scope'),j.get('correct_selection'),j.get('n_correct'))" 2>/dev/null)
  log "  $(basename "$d"): rows=$n folded=$f  [scope/sel/m: $s]"
done
log "ALL DONE"
