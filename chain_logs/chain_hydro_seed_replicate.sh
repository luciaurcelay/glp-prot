#!/usr/bin/env bash
# Seed replicate of the 8M/1B/no-replacement hydrophobicity budget cells.
#
# WHY. That cell set is the main-body figure for SS5.2, and its shape is odd: the paired
# corrected-naive pLDDT difference is +1.65 [-0.07, +3.77] at 1%, -2.09 [-5.46, +1.31] at
# 2.5%, -5.90 [-10.48, -1.41] at 5% and +9.88 [+4.72, +15.00] at 10%. The 5% cell is a
# resolved LOSS and the 10% a resolved win, which is not monotone in the budget.
#
# The -5.90 is not sampling noise over proteins -- that bootstrap excludes zero. But it
# resamples PROTEINS, not generation seeds, so it cannot see seed variance, and SS62
# measured a 2.9 pLDDT swing in one cell from the seed alone. With the interval reaching
# -1.41, a replicate could shrink this a long way. That is what this run tests, and it is
# the only thing it tests: one extra seed, same everything else.
#
# There is also a mechanism that would make the shape REAL, so a replicate that reproduces
# it is informative too. At 5% per round over 10 rounds without replacement, coverage is
# ~50%: maximal chimera, half original protein and half rewritten. The correction writes
# sequence further from the original than naive does (the fixed hydrophobic drift), so its
# half fits the surviving half worse. At 1% there is barely a perturbation and at 10%
# nothing of the original is left to clash with, so a cost that peaks near 50% coverage is
# what this mechanism predicts.
#
# NAME_TAG carries `_s1`, so the replicate lands beside the originals and never clobbers
# them -- comparing the two seeds is the whole point and needs both on disk.
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
CFG=configs/esm8m_1b_stream_d24_steer.yaml
CKPT="$RUNS/esm8m_1b_stream_d24"
EVAL="$DATA/uniref50_100m/swissprot/processed"
OUT=runs/esm8m_1b_stream_d24_steer
CONTRAST="$RUNS/steering_crg/steering_diffmean_hydro/gravy_contrast.json"
SEED="${SEED:-1}"
TAG="_8m1b_prior1b_s${SEED}"
CELLS="10:0.01 10:0.025 10:0.05 10:0.10"
ALPHAS="${ALPHAS:-0,1,5}"
NSEQ=20
WANT=240   # 3 alphas x 2 directions x 20 starts x 2 arms

log() { echo "[$(date +%F' '%T)] $*"; }
rows_of() { sed -n '2,$p' "$1" 2>/dev/null | wc -l; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.rep.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.rep.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.rep.$$)" >&2
    [ "$tries" -ge 60 ] && { log "giving up"; rm -f /tmp/sb.rep.$$; return 1; }
    sleep 180
  done
}
wait_for() {
  local jid="$1" st
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}

for C in $CELLS; do
  f="${C##*:}"; mtag="m$(echo "$f" | sed 's/^0\.//')"
  d="$OUT/steering_diffmean_hydro_mwin_random_gravy_r10_${mtag}_n${NSEQ}_norep${TAG}"
  echo "$d"
done > /tmp/rep_dirs.$$
log "replicate of 8M/1B/norep hydrophobicity, seed $SEED, alphas $ALPHAS"

for attempt in 1 2 3; do
  short=0
  while read -r d; do
    [ "$(rows_of "$d/expB_diffmean_gravy.csv")" -ge "$WANT" ] || short=1
  done < /tmp/rep_dirs.$$
  [ "$short" = 0 ] && { log "all four cells complete"; break; }
  export GLP_STEER_CONFIG="$CFG" GLP_TRAINED_RUN="$CKPT" GLP_EVAL_DIR_STEER="$EVAL" \
         GLP_CONTRAST="$CONTRAST" GLP_PROPERTY=gravy GLP_SELECTION=random \
         GLP_NAME_TAG="$TAG" GLP_CELLS="$CELLS" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
  jid="$(submit --export=ALL --time=02:00:00 scripts/launchers/submit_mask_windows.sh \
         --mask-without-replacement --seed "$SEED")" || break
  log "gen attempt $attempt -> job $jid"
  wait_for "$jid" || true
done

pend=()
while read -r d; do
  [ -d "$d" ] || continue
  [ "$(rows_of "$d/fold_confidence.csv")" -ge "$WANT" ] && continue
  pend+=("$d")
done < /tmp/rep_dirs.$$
i=0
while [ "${#pend[@]}" -gt 0 ]; do
  i=$((i+1)); a="${pend[0]}"; b="${pend[1]:-}"
  jid="$(submit --time=02:00:00 scripts/launchers/submit_fold_many.sh "$a" ${b:+"$b"})" || break
  log "fold batch $i -> job $jid"
  wait_for "$jid" || true
  left=()
  for d in "${pend[@]}"; do
    [ "$(rows_of "$d/fold_confidence.csv")" -ge "$WANT" ] || left+=("$d")
  done
  [ "${#left[@]}" -eq "${#pend[@]}" ] && { log "WARNING: fold moved nothing; stopping"; break; }
  pend=("${left[@]}")
done

log "################ inventory"
while read -r d; do
  log "  $(basename "$d"): rows=$(rows_of "$d/expB_diffmean_gravy.csv") folded=$(rows_of "$d/fold_confidence.csv")"
done < /tmp/rep_dirs.$$
rm -f /tmp/rep_dirs.$$
log "ALL DONE -- compare against the seed-0 cells with the paired contrast, not the bands"
