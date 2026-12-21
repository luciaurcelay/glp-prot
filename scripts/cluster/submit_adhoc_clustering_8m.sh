#!/bin/bash
#SBATCH --job-name=glp-cluster-8m
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Scaled-up clustering smoke test (scripts/adhoc_clustering_scaled_8m.py): all 104
# concepts, GLP meta-neurons vs ESM's own raw_mlp neurons, same protein pool (n=800),
# same clustering method -- head-to-head, does GLP show MORE family-like clustering
# than ESM's native units? Not part of the paper -- proof of concept only.
#   sbatch scripts/cluster/submit_adhoc_clustering_8m.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_clustering_scaled_8m.py
