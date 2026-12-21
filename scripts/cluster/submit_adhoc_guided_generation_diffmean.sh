#!/bin/bash
#SBATCH --job-name=glp-guided-diffmean
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Minimal smoke test (scripts/adhoc_guided_generation_diffmean.py): does manifold-guided
# steering toward the validated diff-of-means GRAVY vector raise REAL decoded-sequence
# GRAVY, vs plain SDEdit correction re-run on the same 10 held-out starts. Variant of
# submit_adhoc_guided_generation.sh (which guides on one meta-neuron instead) -- checks
# whether that run's foldability cost was specific to guiding a narrow meta-neuron rather
# than the broader property direction. Not part of the paper -- proof of concept only.
#   sbatch scripts/cluster/submit_adhoc_guided_generation_diffmean.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_guided_generation_diffmean.py
