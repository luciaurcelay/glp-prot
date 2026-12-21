#!/bin/bash
#SBATCH --job-name=glp-fit-maha
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Fit the cheap on-manifold reference (mean + covariance of real activations) that
# run_steering.py --mahalanobis loads. Minutes: the covariance is d x d (320 at 8M,
# 1280 at 650M), so the cost is one pass over a row sample of the activation store.
# No GPU strictly needed; the allocation is here only because acc is the partition
# with the module stack these jobs are built against.
#
# Writes <output_dir>/checkpoints/mahalanobis.pt plus a mahalanobis_fit.json with the
# calibrated quantiles. Read the printed p99/p50 ratio: a Gaussian gives ~1.1, and the
# uniref50_500m store gives 3.05, i.e. the activation distribution is much
# heavier-tailed than this fit assumes and d_M is a cruder on-manifold test than its own
# calibration suggests. That is expected -- it is the cheap baseline, not the truth.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_fit_mahalanobis.sh [config] [extra fit_mahalanobis.py args]
# e.g. to point at a store a teammate built:
#   sbatch scripts/launchers/submit_fit_mahalanobis.sh \
#     configs/configs_lucia/esm8m_500m_4096_d24.yaml \
#     --store-dir /gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_500m/train_store

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
shift $(( $# < 1 ? $# : 1 ))

OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"
record_launch "$RUN_NAME" "$CONFIG" "$@"

python scripts/fit_mahalanobis.py --config "$CONFIG" "$@"
