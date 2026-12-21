#!/bin/bash
#SBATCH --job-name=glp-guidance-cluster
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Two minimal smoke-test experiments (scripts/adhoc_manifold_guidance_and_clustering.py),
# not part of the paper: (A) per-step classifier-style guidance on the GRAVY meta-neuron
# vs plain generation, (B) activation-pattern correlation/clustering across the winning
# GLP meta-neurons for 40 Swiss-Prot concepts. Both against the canonical 24-block/500M
# checkpoint. Submit from the repo root:
#   sbatch scripts/cluster/submit_adhoc_guidance_clustering.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_manifold_guidance_and_clustering.py
