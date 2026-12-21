#!/bin/bash
#SBATCH --job-name=glp-fold-many
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# submit_fold.sh for SEVERAL run-dirs in one job. The grid ablations produce cells in
# batches of 24, and folding each one as its own job does not work here: acc_debug caps a
# job at 2h and allows ONE job queued at a time, so 24 separate submissions means 24
# manual round-trips. One job folds as many cells as fit in the wall clock instead.
#
# Everything about the environment is identical to submit_fold.sh (ESMFold2 lives in its
# own Python 3.12 venv; see that script's header for why the module block looks duplicated)
# — the only difference is the loop and its budget guard.
#
# Budget, from the measured jobs rather than the per-sequence rate: a 240-row cell takes
# ~21 min wall, so about FOUR fit in a 2h allocation, not the ten the per-sequence
# arithmetic suggests. The loop checks the remaining wall clock before each cell and
# stops cleanly rather than being killed mid-write; fold_steering_outputs.py is
# resumable, so nothing is lost either way. Whatever is left is written to a resume file
# for the next submission; it cannot be self-queued (see the note at the bottom).
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_fold_many.sh <run-dir> [<run-dir> ...]
# or a glob:
#   sbatch scripts/launchers/submit_fold_many.sh runs/.../ *_norep

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if [[ $# -lt 1 ]]; then
  echo "usage: sbatch scripts/launchers/submit_fold_many.sh <run-dir> [<run-dir> ...]" >&2
  exit 2
fi

ESMFOLD2_VENV="${ESMFOLD2_VENV:-/gpfs/projects/bsc70/bsc070332/containers/esmfold2/venv312}"
# Stop starting new cells with less than this left. Measured: a 240-row cell takes ~21
# min wall (glp-fold jobs 47285701/47286810/47289375 all ran 21:1x), not the ~10 the
# header first estimated; a half-folded cell is not wrong (the sidecar resumes), just
# wasted queue time.
RESERVE_SEC="${RESERVE_SEC:-1500}"

module purge
module use /apps/ACC/modulefiles/environment /apps/ACC/modulefiles/compilers \
  /apps/ACC/modulefiles/libs /apps/ACC/modulefiles/applications
module load intel impi mkl hdf5 python/3.12.1-gcc cuda/12.4
unset PYTHONHOME PYTHONPATH

export HF_HOME="${HF_HOME:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# Wall clock left, from SLURM itself rather than from a hardcoded 2h: the job may have been
# submitted with an overridden --time.
deadline_epoch() {
  local left
  left="$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)"
  [[ -z "$left" ]] && { echo 0; return; }
  # %L is [DD-]HH:MM:SS or MM:SS
  local d=0 rest="$left"
  [[ "$rest" == *-* ]] && { d="${rest%%-*}"; rest="${rest#*-}"; }
  local IFS=: ; read -ra p <<<"$rest"
  local s=0
  for x in "${p[@]}"; do s=$((10#$s * 60 + 10#$x)); done
  echo $(( s + d * 86400 ))
}

START="$(date +%s)"
LEFT_AT_START="$(deadline_epoch)"
echo "[fold-many] $# cell(s), ${LEFT_AT_START}s of wall clock, venv=$ESMFOLD2_VENV"

done_n=0 skipped=()
for RUN_DIR in "$@"; do
  left=$(( LEFT_AT_START - ( $(date +%s) - START ) ))
  if (( left < RESERVE_SEC )); then
    echo "[fold-many] ${left}s left (< ${RESERVE_SEC}s reserve) — stopping before $RUN_DIR"
    skipped+=("$RUN_DIR")
    continue
  fi
  echo "[fold-many] ==== $RUN_DIR  (${left}s left) ===="
  "$ESMFOLD2_VENV/bin/python" scripts/fold_steering_outputs.py --run-dir "$RUN_DIR"
  done_n=$(( done_n + 1 ))
done

echo "[fold-many] folded $done_n cell(s) in $(( $(date +%s) - START ))s"

# Leftovers go to a resume file, NOT to a self-submitted follow-up job. Self-chaining
# cannot work here and chain_step.sh's note that it can is wrong for this QOS as it
# stands today: acc_debug is MaxSubmitJobsPU=1 AND MaxJobsPU=1, and that counts pending
# plus running, so a job cannot queue its own successor. Measured 2026-10-20 -- sbatch
# refused with QOSMaxSubmitJobPerUserLimit while the only other job was RUNNING, not
# queued. Resubmitting is therefore a separate action, once the queue is free.
RESUME_FILE="${RESUME_FILE:-.fold_resume.txt}"
if (( ${#skipped[@]} )); then
  printf '%s\n' "${skipped[@]}" > "$RESUME_FILE"
  echo "[fold-many] ${#skipped[@]} cell(s) left, written to $RESUME_FILE"
  printf '  %s\n' "${skipped[@]}"
  echo "[fold-many] resume with:"
  echo "    sbatch $0 \$(cat $RESUME_FILE)"
else
  rm -f "$RESUME_FILE"
  echo "[fold-many] list complete; no resume file."
fi
