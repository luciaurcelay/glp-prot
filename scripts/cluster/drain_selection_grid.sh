#!/bin/bash
# Walk the site-selection grid over PROPERTIES through acc_debug: generate every
# (property, selection) pair, then fold all of them.
#
# Same reason `drain_fold_queue.sh` and `drain_lambda_sweep.sh` exist (read those
# headers first): acc_debug is MaxSubmitJobsPU=1 AND MaxJobsPU=1 counting pending plus
# running, so no --dependency chain and no self-submitting job can queue this. Something
# outside the scheduler holds the list. This runs on the LOGIN NODE and only sleeps and
# submits -- every GPU second is inside the submitted jobs, so the login-node CPU-time
# ulimit is not a concern.
#
# Order: all generation first, then one fold drain over everything. Folding is the long
# pole (~10 vs ~6 min/cell), so an interruption mid-sweep leaves less unmeasured that
# way. Within generation the SELECTIONS are ordered so the pair that answers the
# question lands first: `off_manifold` and `random` are the contrast every panel is
# built on, and §39's deferred experiment is exactly off-manifold on charge (where pTM
# discriminates instead of being blind as it is on GRAVY). If this is killed halfway,
# what is on disk is still a usable comparison rather than two thirds of one.
#
# Usage, from the repo root (normally backgrounded):
#   scripts/cluster/drain_selection_grid.sh charge instability
#   GLP_SELECTIONS="off_manifold random" scripts/cluster/drain_selection_grid.sh charge
#
# Stop it by killing it; nothing is lost. Generation cells already written are NOT
# resumed (run_steering does not resume) -- drop their property/selection from the
# arguments by hand on a re-run. Folding is resumable per sequence.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

POLL="${POLL:-60}"
CELLS_DEFAULT="4:2 4:4 4:8 8:2 8:4 8:8 16:2 16:4 16:8"
CELLS="${GLP_CELLS:-$CELLS_DEFAULT}"
NSEQ="${GLP_NSEQ:-20}"
SELECTIONS="${GLP_SELECTIONS:-off_manifold random relatedness composite}"
ROOT="runs/uniref50_500m_4096_d24_steering"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <property> [<property> ...]   (gravy|charge|instability)" >&2
  exit 2
fi

for P in "$@"; do
  case "$P" in
    gravy|charge|instability) ;;
    *) echo "unknown property '$P' (gravy|charge|instability)" >&2; exit 2 ;;
  esac
done

wait_for_empty_queue() {
  while :; do
    local n
    n="$(squeue -u "$USER" -h -o %i | grep -c . || true)"
    (( n == 0 )) && return 0
    sleep "$POLL"
  done
}

wait_for_job() {
  while squeue -u "$USER" -h -j "$1" -o %i 2>/dev/null | grep -q .; do
    sleep "$POLL"
  done
}

FOLD_LIST=()
for PROP in "$@"; do
  for SEL in $SELECTIONS; do
    echo "[grid] property=$PROP selection=$SEL: waiting for a free slot"
    wait_for_empty_queue
    out="$(GLP_PROPERTY="$PROP" GLP_SELECTION="$SEL" GLP_NSEQ="$NSEQ" \
           GLP_CELLS="$CELLS" \
           sbatch --parsable scripts/cluster/submit_huang_regime.sh 2>&1)"
    if ! [[ "$out" =~ ^[0-9]+$ ]]; then
      echo "[grid] submit failed for $PROP/$SEL: $out" >&2
      exit 1
    fi
    echo "[grid] $PROP/$SEL -> job $out"
    wait_for_job "$out"
    for CELL in $CELLS; do
      R="${CELL%%:*}"; T="${CELL##*:}"
      LEAF_PROP="$PROP"; [[ "$PROP" == gravy ]] && LEAF_PROP="hydro"
      D="$ROOT/steering_diffmean_${LEAF_PROP}_hre_${SEL}_${PROP}_r${R}_t${T}_n${NSEQ}"
      # The generation CSV is named after the property (run_steering.py:2610), so this
      # checks the file that was actually written rather than a gravy-shaped guess.
      if [[ -f "$D/expB_diffmean_${PROP}.csv" ]]; then
        FOLD_LIST+=("$D")
      else
        echo "[grid] WARNING: no generation CSV at $D -- not queued for folding" >&2
      fi
    done
    echo "[grid] $PROP/$SEL generated; ${#FOLD_LIST[@]} cell(s) queued for folding so far"
  done
done

if (( ${#FOLD_LIST[@]} == 0 )); then
  echo "[grid] nothing generated -- not folding." >&2
  exit 1
fi

echo "[grid] generation done; handing ${#FOLD_LIST[@]} cell(s) to the fold drain"
# MAX_ROUNDS defaults to 20 in the fold drain and this list is far longer than one
# job's worth, so raise it rather than have the drain stop mid-list.
exec env MAX_ROUNDS="${MAX_ROUNDS:-60}" scripts/cluster/drain_fold_queue.sh "${FOLD_LIST[@]}"
