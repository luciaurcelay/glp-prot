#!/bin/bash
#SBATCH --job-name=glp-manifold-diag
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Foundations diagnostics for manifold-region discovery E0/E2
# (scripts/diagnose_manifold_foundations.py). PART=graph is CPU-only (GraphicalLasso
# over 1280 neurons, one fit per alpha + split halves); PART=loss needs the GPU.
#
#   sbatch scripts/launchers/submit_diagnose_manifold.sh graph <TAG> <FEATURES_NPZ> [extra args]
#   sbatch scripts/launchers/submit_diagnose_manifold.sh loss  <TAG> <FEATURES_NPZ> \
#       --rawh-features <RAWH_NPZ> [extra args]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

PART="${1:?part (graph|loss) required}"
TAG="${2:?tag required}"
FEATURES="${3:?features npz required}"
shift 3
OUT_DIR="${DIAG_OUT_DIR:-runs/manifold_regions_500m_d24}"
record_launch "$(basename "$OUT_DIR")" "$PART" "$TAG" "$FEATURES" "$@"

python scripts/diagnose_manifold_foundations.py --part "$PART" --tag "$TAG" \
    --features "$FEATURES" --out-dir "$OUT_DIR" \
    --processed "$GLP_DATA_ROOT/uniref50_100m/swissprot/processed" \
    --config configs/configs_lucia/esm8m_500m_4096_d24.yaml \
    --ckpt "$GLP_RUNS_ROOT/uniref50_500m_4096_d24/checkpoints/glp_final.pt" "$@"
