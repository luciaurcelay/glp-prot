#!/bin/bash
# Walk the §39 lambda sweep through acc_debug: generate each lambda, then fold both.
#
# Same reason `drain_fold_queue.sh` exists (read its header first): acc_debug is
# MaxSubmitJobsPU=1 AND MaxJobsPU=1 counting pending plus running, so no --dependency
# chain and no self-submitting job can queue this. Something outside the scheduler holds
# the list. This runs on the LOGIN NODE and only sleeps and submits -- every GPU second
# is inside the submitted jobs, so the login-node CPU-time ulimit is not a concern.
#
# Order matters: generation first for BOTH lambdas, then one fold drain over all 18
# cells. Folding is the long pole (~10 min/cell against ~6 min/cell to generate), so
# interleaving would leave the sweep half-measured for hours longer if it is interrupted.
#
# Usage, from the repo root (normally backgrounded):
#   scripts/launchers/drain_lambda_sweep.sh 3 10
#
# Stop it by killing it; nothing is lost. Generation cells already written are skipped
# on a re-run only if you remove them from LAMBDAS by hand -- run_steering does NOT
# resume -- while fold_steering_outputs.py is resumable per sequence.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

POLL="${POLL:-60}"
CELLS_DEFAULT="4:2 4:4 4:8 8:2 8:4 8:8 16:2 16:4 16:8"
CELLS="${GLP_CELLS:-$CELLS_DEFAULT}"
NSEQ="${GLP_NSEQ:-20}"
ROOT="runs/uniref50_500m_4096_d24_steering"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <lambda> [<lambda> ...]" >&2
  exit 2
fi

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

lam_tag() {  # mirrors submit_huang_regime.sh's LAM_TAG so the paths agree
  [[ "$1" == "1.0" || "$1" == "1" ]] && { echo ""; return; }
  echo "_lam$(echo "$1" | tr -d '.')"
}

FOLD_LIST=()
for LAM in "$@"; do
  TAG="$(lam_tag "$LAM")"
  echo "[sweep] lambda=$LAM: waiting for a free slot"
  wait_for_empty_queue
  out="$(GLP_SELECTION=composite GLP_NSEQ="$NSEQ" GLP_CELLS="$CELLS" \
         sbatch --parsable scripts/launchers/submit_huang_regime.sh \
         --selection-lambda "$LAM" 2>&1)"
  if ! [[ "$out" =~ ^[0-9]+$ ]]; then
    echo "[sweep] submit failed for lambda=$LAM: $out" >&2
    exit 1
  fi
  echo "[sweep] lambda=$LAM -> job $out"
  wait_for_job "$out"
  for CELL in $CELLS; do
    R="${CELL%%:*}"; T="${CELL##*:}"
    D="$ROOT/steering_diffmean_hydro_hre_composite_gravy_r${R}_t${T}_n${NSEQ}${TAG}"
    if [[ -f "$D/expB_diffmean_gravy.csv" ]]; then
      FOLD_LIST+=("$D")
    else
      echo "[sweep] WARNING: no generation CSV at $D -- not queued for folding" >&2
    fi
  done
  echo "[sweep] lambda=$LAM generated; ${#FOLD_LIST[@]} cell(s) queued for folding so far"
done

if (( ${#FOLD_LIST[@]} == 0 )); then
  echo "[sweep] nothing generated -- not folding." >&2
  exit 1
fi

echo "[sweep] generation done; handing ${#FOLD_LIST[@]} cell(s) to the fold drain"
exec scripts/launchers/drain_fold_queue.sh "${FOLD_LIST[@]}"
