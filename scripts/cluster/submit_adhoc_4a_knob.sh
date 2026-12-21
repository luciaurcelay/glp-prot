#!/bin/bash
#SBATCH --job-name=glp-4a-knob
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 4A's knob diagnostic: does guidance move the activation along v, with no decoder
# in the loop? Run this BEFORE any full 4A run -- the pilot's only mechanistic column is
# measured on the re-embedded sequence and so cannot tell a broken knob from a decoder
# that ate the effect. See scripts/adhoc_4a_guidance_knob.py's docstring.
#
#   sbatch scripts/cluster/submit_adhoc_4a_knob.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"

python scripts/adhoc_4a_guidance_knob.py \
  --config "$CONFIG" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --contrast "$CONTRAST" \
  --etas "${GLP_ETAS:-0,1,5,20,50,200}" \
  --n-seqs "${GLP_NSEQ:-8}" \
  "$@"
