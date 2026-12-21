#!/bin/bash
#SBATCH --job-name=glp-guided-scaled
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:45:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Scaled-up manifold-guided generation smoke test (scripts/adhoc_guided_generation_scaled.py):
# all 40 real held-out low-GRAVY starts, three arms (naive SDEdit, guided-metaneuron,
# guided-diffmean), fully seeded for a clean paired comparison. Not part of the paper --
# proof of concept only.
#   sbatch scripts/cluster/submit_adhoc_guided_generation_scaled.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_guided_generation_scaled.py
