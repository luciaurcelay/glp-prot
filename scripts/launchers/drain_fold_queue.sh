#!/bin/bash
# Walk a long fold list through acc_debug, one job at a time.
#
# This exists because acc_debug is MaxSubmitJobsPU=1 AND MaxJobsPU=1, counting pending
# plus running, so neither a --dependency chain nor a job submitting its own successor
# works (see submit_fold_many.sh's note, measured 2026-10-20). Something outside the
# scheduler has to hold the list and submit the next job when the queue frees. That is
# all this does: it is a sleep-and-submit loop, not a scheduler.
#
# It runs on the LOGIN NODE and must survive for hours, so it does no work itself --
# every GPU second happens inside the submitted jobs. The login-node CPU-time ulimit
# (300s as of 2026-07-28, see README) is not a concern for a process that only sleeps and
# calls squeue.
#
# Usage, from the repo root (normally backgrounded):
#   scripts/launchers/drain_fold_queue.sh <run-dir> [<run-dir> ...]
#   scripts/launchers/drain_fold_queue.sh $(cat .fold_resume.txt)
#
# Stop it by killing it; nothing is lost, because each submitted job leaves its own
# .fold_resume.txt and fold_steering_outputs.py is resumable per sequence.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

POLL="${POLL:-60}"
RESUME_FILE="${RESUME_FILE:-.fold_resume.txt}"
MAX_ROUNDS="${MAX_ROUNDS:-20}"       # guard against an unnoticed submit loop

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <run-dir> [<run-dir> ...]" >&2
  exit 2
fi

remaining=("$@")
round=0

wait_for_empty_queue() {
  while :; do
    local n
    n="$(squeue -u "$USER" -h -o %i | grep -c . || true)"
    (( n == 0 )) && return 0
    sleep "$POLL"
  done
}

while (( ${#remaining[@]} )); do
  round=$(( round + 1 ))
  if (( round > MAX_ROUNDS )); then
    echo "[drain] $MAX_ROUNDS rounds without finishing the list — stopping." >&2
    printf '  %s\n' "${remaining[@]}" >&2
    exit 1
  fi

  echo "[drain] round $round: ${#remaining[@]} cell(s) left; waiting for a free slot"
  wait_for_empty_queue

  rm -f "$RESUME_FILE"
  out="$(sbatch --parsable scripts/launchers/submit_fold_many.sh "${remaining[@]}" 2>&1)"
  if ! [[ "$out" =~ ^[0-9]+$ ]]; then
    echo "[drain] submit failed: $out" >&2
    exit 1
  fi
  echo "[drain] submitted job $out for ${#remaining[@]} cell(s)"

  # Wait for THIS job specifically, then re-read what it could not finish.
  while squeue -u "$USER" -h -j "$out" -o %i 2>/dev/null | grep -q .; do
    sleep "$POLL"
  done

  if [[ -s "$RESUME_FILE" ]]; then
    mapfile -t remaining < "$RESUME_FILE"
    echo "[drain] job $out left ${#remaining[@]} cell(s)"
  else
    remaining=()
    echo "[drain] job $out finished the list"
  fi
done

echo "[drain] done: every cell folded."
