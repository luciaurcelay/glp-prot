#!/bin/bash
#SBATCH --job-name=glp-mn-attr
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Meta-neuron attribution (scripts/adhoc_meta_neuron_attribution.py): an exact budget of
# which meta-neurons move an activation along a concept direction, and at which diffusion
# time. Validates the decomposition against the model's own forward pass FIRST and exits
# if it does not close -- everything else is void if it doesn't.
#
#   sbatch scripts/cluster/submit_adhoc_mn_attribution.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
OUT="${GLP_ATTR_OUT:-$GLP_RUNS_ROOT/mn_attribution_gravy.npz}"

python scripts/adhoc_meta_neuron_attribution.py \
  --config "$CONFIG" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --contrast "$CONTRAST" \
  --n-seqs "${GLP_NSEQ:-8}" \
  --out "$OUT" \
  "$@"
