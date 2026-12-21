#!/bin/bash
#SBATCH --job-name=glp-deepsol-pub
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:40:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Re-execute the PUBLISHED DeepSol1 solubility predictor from Khurana et al.'s deposited
# Keras 2.0.4/Theano weights (ported to PyTorch -- glp_plm/eval/deepsol_published.py) and
# verify it against the paper's own test accuracy before anything uses it as an oracle.
#
# Read the printed verdict. Near 0.771 => the port is sound and the model can score
# generated sequences; near 0.5 => the port is wrong (encoding or kernel convention) and
# every downstream number from it would be noise.
#
# Needs a GPU node, not for speed but for memory: the 14 parallel convolutions over
# 1,200 positions OOM a login node.
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_published_deepsol.sh
#   sbatch scripts/cluster/submit_published_deepsol.sh --score-csv <run>/expB_*.csv

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/run_published_deepsol.py --out-dir "${GLP_DEEPSOL_OUT:-runs/published_deepsol}" "$@"
