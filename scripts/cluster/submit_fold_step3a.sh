#!/bin/bash
#SBATCH --job-name=glp-fold-step3a
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Fold all three step 3A arms in one job: acc_debug allows one job at a time, and the
# decision rule needs pTM for every arm before it can be applied at all, so folding them
# one submission at a time would mean three waits for one verdict.
#
# Safe to interrupt: fold_steering_outputs.py flushes fold_confidence.csv per row and
# resumes from it (scripts/fold_steering_outputs.py:211,315), so a 2h timeout just means
# resubmitting to continue. 720 sequences total (240 x 3).
#
# Runs in its own Python 3.12 venv because the project venv has no `esm` -- this is the
# same environment contract as submit_fold.sh, which this delegates to per arm.
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_fold_step3a.sh [tag]        # tag default n20

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

TAG="${1:-n20}"
RUNS_ROOT="${GLP_RUNS_ROOT:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs}"

ESMFOLD2_VENV="${ESMFOLD2_VENV:-/gpfs/projects/bsc70/bsc070332/containers/esmfold2/venv312}"
module purge
module use /apps/ACC/modulefiles/environment /apps/ACC/modulefiles/compilers \
  /apps/ACC/modulefiles/libs /apps/ACC/modulefiles/applications
module load intel impi mkl hdf5 python/3.12.1-gcc cuda/12.4
unset PYTHONHOME PYTHONPATH
export HF_HOME="${HF_HOME:-$RUNS_ROOT/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

for SEL in random off_manifold typical; do
  # Resolve by CONTENT, not by name: RunLogger's redirect leaves an empty directory of the
  # same name at the runs root while the generations land one level deeper, and folding the
  # decoy would silently produce an empty sidecar.
  RUN_DIR="$(find "$RUNS_ROOT" -maxdepth 3 -type d -name "*3a_${SEL}_gravy_${TAG}" \
              -exec sh -c 'ls "$1"/expB_*.csv >/dev/null 2>&1' _ {} \; -print 2>/dev/null | head -1)"
  if [ -z "$RUN_DIR" ]; then
    echo "=== $SEL: no run dir with generations for tag '$TAG' -- skipping"
    continue
  fi
  echo
  echo "=== folding $SEL  <- $RUN_DIR"
  "$ESMFOLD2_VENV/bin/python" scripts/fold_steering_outputs.py --run-dir "$RUN_DIR"
done

echo
echo "=== folding done. Verdict:  python scripts/analyze_step3a_where.py --tag $TAG"
