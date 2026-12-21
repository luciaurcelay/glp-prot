#!/bin/bash
#SBATCH --job-name=glp-dloss-guided
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# GLP's own flow-matching loss on the RE-EMBEDDED finished sequences from both guided-
# generation smoke tests (scripts/adhoc_diffusion_loss_guided_gen.py) -- naive SDEdit vs
# guided, for both the meta-neuron and diffmean-vector guidance targets. Not part of the
# paper -- proof of concept only.
#   sbatch scripts/cluster/submit_adhoc_diffusion_loss_guided_gen.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_diffusion_loss_guided_gen.py
