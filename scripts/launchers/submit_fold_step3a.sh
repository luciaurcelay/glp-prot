#!/bin/bash
#SBATCH --job-name=glp-fold-step3a
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Fold all three step 3A arms in one job: acc_debug allows one job at a time, and the
# decision rule needs pTM for every arm before it can be applied at all, so folding them
# one submission at a time would mean three waits for one verdict.
#
# Safe to interrupt: fold_steering_outputs.py flushes fold_confidence.csv per row and
# resumes from it (scripts/fold_steering_outputs.py:211,315), so a 2h timeout just means
# resubmitting to continue. 720 sequences per (property, rounds) cell (240 x 3 arms).
#
# Runs in its own Python 3.12 venv because the project venv has no `esm` -- this is the
# same environment contract as submit_fold.sh, which this delegates to per arm.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_fold_step3a.sh [tag] [property]   # defaults n20 gravy
#   sbatch scripts/launchers/submit_fold_step3a.sh r10_n20 charge
#   GLP_FOLD_ARMS="3b_glp_adaptive 3b_random_stop" sbatch scripts/launchers/submit_fold_step3a.sh n20 gravy
#
# 240 sequences per arm, 720 per (property, rounds) cell at ~23.5 seq/min measured, so one
# cell folds in ~31 min and three cells of one property do NOT fit the 2h cap -- fold one
# cell per submission, or resubmit and let the per-row resume finish the rest.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

TAG="${1:-n20}"
PROPERTY="${2:-${GLP_PROPERTY:-gravy}}"
RUNS_ROOT="${GLP_RUNS_ROOT:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs}"

# Arm directory stems, as `<step>_<arm>` -- the part of the run-name the launchers build
# before `_<property>_<tag>`. Defaults to step 3A's three; step 3B overrides it rather than
# getting a copy of this file, because the folding contract (resolve by content, resume per
# row, one venv) is the thing that must not fork.
#   GLP_FOLD_ARMS="3b_glp_adaptive 3b_random_stop" sbatch ... r0_n20 gravy
FOLD_ARMS="${GLP_FOLD_ARMS:-3a_random 3a_off_manifold 3a_typical}"

ESMFOLD2_VENV="${ESMFOLD2_VENV:-/gpfs/projects/bsc70/bsc070332/containers/esmfold2/venv312}"
module purge
module use /apps/ACC/modulefiles/environment /apps/ACC/modulefiles/compilers \
  /apps/ACC/modulefiles/libs /apps/ACC/modulefiles/applications
module load intel impi mkl hdf5 python/3.12.1-gcc cuda/12.4
unset PYTHONHOME PYTHONPATH
export HF_HOME="${HF_HOME:-$RUNS_ROOT/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# TAG may be a comma-separated list, so one submission can fold several (property, rounds)
# cells: at ~31 min per cell two fit the 2h cap comfortably, three do not. The per-row
# resume makes over-asking safe rather than wasteful -- a timeout mid-cell just means
# resubmitting the same command.
for TAG in $(echo "$TAG" | tr ',' ' '); do
  for ARM in $FOLD_ARMS; do
    # Resolve by CONTENT, not by name: RunLogger's redirect leaves an empty directory of the
    # same name at the runs root while the generations land one level deeper, and folding the
    # decoy would silently produce an empty sidecar.
    RUN_DIR="$(find "$RUNS_ROOT" -maxdepth 3 -type d -name "*${ARM}_${PROPERTY}_${TAG}" \
                -exec sh -c 'ls "$1"/expB_*.csv >/dev/null 2>&1' _ {} \; -print 2>/dev/null | head -1)"
    if [ -z "$RUN_DIR" ]; then
      echo "=== $PROPERTY/$TAG/$ARM: no run dir with generations -- skipping"
      continue
    fi
    echo
    echo "=== folding $PROPERTY/$TAG/$ARM  <- $RUN_DIR"
    "$ESMFOLD2_VENV/bin/python" scripts/fold_steering_outputs.py --run-dir "$RUN_DIR"
  done
  echo
  echo "=== $PROPERTY/$TAG folded. Verdict:  python scripts/analyze_step3a_where.py --tag $TAG --property $PROPERTY"
done
