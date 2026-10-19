#!/bin/bash
#SBATCH --job-name=glp-foldmany
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# submit_fold.sh over SEVERAL run dirs in one job.
#
# Why: `acc_debug` allows one submitted job at a time (MaxSubmitPU=1), so folding an
# n-cell grid one launcher at a time costs n queue waits for ~12 min of GPU each. This
# loops inside a single allocation and pays the ~60s ESMFold2 model load once per cell
# instead of once per job.
#
# Budget it before submitting: ~2.3 s per 145-residue sequence at --num-sampling-steps 20,
# so a 240-sequence Exp B cell is ~10 min and the 2h cap fits about SIX cells with margin.
# Folding is restartable per sequence (the sidecar is the checkpoint), so if the wall clock
# kills the job mid-cell, resubmitting the same command resumes where it stopped -- but
# resubmission is another queue wait, which is the thing this script exists to avoid, so
# split a long list yourself rather than letting it time out.
#
# Each cell's sidecar lands at <run-dir>/fold_confidence.csv exactly as submit_fold.sh
# writes it; nothing downstream can tell which launcher produced it.
#
# Submit from the repo root, one run dir per argument:
#   sbatch scripts/cluster/submit_fold_many.sh runs/.../cell_a runs/.../cell_b
# Extra fold_steering_outputs.py args go in GLP_FOLD_ARGS (they apply to every cell):
#   GLP_FOLD_ARGS="--limit-per-cell 1" sbatch scripts/cluster/submit_fold_many.sh runs/.../cell_a

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if [ "$#" -lt 1 ]; then
  echo "usage: sbatch scripts/cluster/submit_fold_many.sh <run-dir> [<run-dir> ...]" >&2
  exit 2
fi

# Fail before burning the allocation if a path is wrong -- a typo in cell 6 of 6 would
# otherwise surface 50 minutes in.
for RUN_DIR in "$@"; do
  [ -d "$RUN_DIR" ] || { echo "no such run dir: $RUN_DIR" >&2; exit 2; }
done

# Same module/venv block as submit_fold.sh, and for the same reason: ESMFold2 lives in a
# separate Python 3.12 venv whose interpreter needs its OWN base module on LD_LIBRARY_PATH,
# so env_mn5.sh (which loads python/3.11.5) must NOT be sourced here.
module purge
module use /apps/ACC/modulefiles/environment /apps/ACC/modulefiles/compilers \
  /apps/ACC/modulefiles/libs /apps/ACC/modulefiles/applications
module load intel impi mkl hdf5 python/3.12.1-gcc cuda/12.4
unset PYTHONHOME PYTHONPATH

ESMFOLD2_VENV="${ESMFOLD2_VENV:-/gpfs/projects/bsc70/bsc070332/containers/esmfold2/venv312}"
export HF_HOME="${HF_HOME:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "[fold-many] $# cells, venv=$ESMFOLD2_VENV HF_HOME=$HF_HOME"
i=0
for RUN_DIR in "$@"; do
  i=$((i + 1))
  echo
  echo "=== [$i/$#] folding $RUN_DIR"
  "$ESMFOLD2_VENV/bin/python" scripts/fold_steering_outputs.py \
    --run-dir "$RUN_DIR" ${GLP_FOLD_ARGS:-}
done

echo
echo "=== folded $# cells"
