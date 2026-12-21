#!/bin/bash
#SBATCH --job-name=glp-sp-extract
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# ESM-2-8M activations (layers 2/4/6 by default) for the Swiss-Prot pool built by
# submit_build_swissprot_pool.sh, aligned per residue via index.tsv. Resumable:
# resubmit the same command after a timeout and it skips finished batches.
#   sbatch scripts/launchers/submit_extract_swissprot_pool.sh [LAYERS...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh
record_launch swissprot_pool_esm8m "$@"

LAYERS=("${@:-2 4 6}")
python scripts/extract_swissprot_pool_activations.py \
  --pool-tsv "$GLP_DATA_ROOT/swissprot/pool/pool.tsv.gz" \
  --out-dir "$GLP_DATA_ROOT/swissprot/pool/esm2_t6_8M" \
  --layers ${LAYERS[@]}
