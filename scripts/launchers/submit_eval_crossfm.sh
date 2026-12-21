#!/bin/bash
#SBATCH --job-name=glp-eval-crossfm
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Evaluate a CrossFM checkpoint on the held-out eval proteins (scripts/eval_crossfm.py).
# Runs in the training container because the model needs x_transformers, which the project
# venv does not have. A resubmit skips stages whose metrics are already written.
#   sbatch scripts/launchers/submit_eval_crossfm.sh <run-name> [extra eval_crossfm.py args]
# Then quote numbers from $GLP_RUNS_ROOT/crossfm_eval/<run-name>/metrics/.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export GLP_VENV=none
source scripts/launchers/env_mn5.sh

RUN_NAME="${1:?usage: submit_eval_crossfm.sh <run-name> [args]}"; shift
: "${CROSSFM_RUN:=/gpfs/projects/bsc70/bsc070459/glp-prot/glp-prot-runs/uniref50_100m_4096_b12_crossfm}"
: "${CROSSFM_CODE:=/gpfs/projects/bsc70/pipelines/glp-prot/aa176034}"
: "${CROSSFM_SIF:=/gpfs/projects/bsc70/bsc131047/Singularity/mn5_cu1232_20260116.sif}"

module load singularity
singularity exec --nv --bind /gpfs/projects/bsc70:/gpfs/projects/bsc70 \
  --bind /gpfs/scratch/bsc70:/gpfs/scratch/bsc70 \
  --bind "$PWD:$PWD" --pwd "$PWD" --env PYTHONNOUSERSITE=1 "$CROSSFM_SIF" \
  python scripts/eval_crossfm.py \
    --ckpt "$CROSSFM_RUN/checkpoints/crossfm_final_num_epochs_1.pt" \
    --crossfm-code "$CROSSFM_CODE" \
    --out-dir "$GLP_RUNS_ROOT/crossfm_eval/$RUN_NAME" "$@"
