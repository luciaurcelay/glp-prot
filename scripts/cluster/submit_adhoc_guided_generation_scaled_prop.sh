#!/bin/bash
#SBATCH --job-name=glp-guided-scaled-prop
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:45:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# scripts/adhoc_guided_generation_scaled_prop.py --property {gravy,charge,instability}
#   sbatch scripts/cluster/submit_adhoc_guided_generation_scaled_prop.sh <property>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_guided_generation_scaled_prop.py --property "${1:?property required: gravy|charge|instability}"
