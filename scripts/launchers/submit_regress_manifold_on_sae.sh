#!/bin/bash
#SBATCH --job-name=glp-manifold-sae-regress
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 4 method 3 (scripts/regress_manifold_on_sae.py,
# secondary cross-check): RidgeCV each stable cluster's activation-score onto the
# full InterPLM SAE dictionary, held-out R^2. Needs a GPU only for the SAE forward
# pass over the same rows Step 1 extracted (not for the regression itself).
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_regress_manifold_on_sae.sh <FEATURES_NPZ> \
#       <STABILITY_JSON> <EVAL_DIR> <LAYER> <OUT_DIR> [MODEL_NAME] [SPLIT]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
STABILITY="${2:?stability .json required}"
EVAL_DIR="${3:?eval dir required}"
LAYER="${4:?layer required}"
OUT_DIR="${5:?out dir required}"
MODEL_NAME="${6:-facebook/esm2_t6_8M_UR50D}"
SPLIT="${7:-test}"

record_launch "$(basename "$OUT_DIR")" "$@"

python scripts/regress_manifold_on_sae.py \
  --features "$FEATURES" --stability "$STABILITY" --eval-dir "$EVAL_DIR" \
  --layer "$LAYER" --model-name "$MODEL_NAME" --out-dir "$OUT_DIR" --split "$SPLIT"
