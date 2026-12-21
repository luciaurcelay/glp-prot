#!/bin/bash
#SBATCH --job-name=glp-guided-gen
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Minimal smoke test (scripts/adhoc_guided_generation_gravy.py): does manifold-guided
# steering raise REAL decoded-sequence GRAVY, on the same 10 real held-out low-GRAVY
# starts + same Exp B recipe as the canonical hydro steering run, vs plain SDEdit
# correction re-run on the identical starts for a paired comparison. Not part of the
# paper -- proof of concept only.
#   sbatch scripts/cluster/submit_adhoc_guided_generation.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

python scripts/adhoc_guided_generation_gravy.py
