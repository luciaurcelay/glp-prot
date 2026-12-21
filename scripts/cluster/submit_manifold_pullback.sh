#!/bin/bash
#SBATCH --job-name=glp-mfpb
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Wurgaft et al. (arXiv:2605.05115) on ESM-2: is the property-ordered activation curve
# isometric to the output-distribution curve? That is their SS2 and the precondition for
# manifold and pullback steering, so it runs before either.
#
# Cheap: one forward pass per protein, n_bins * per_bin of them, no optimisation.
#
#   sbatch scripts/cluster/submit_manifold_pullback.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"

for stage in ${GLP_STAGES:-isometry steering}; do
  for prop in ${GLP_PROPS:-gravy charge instability}; do
    out="$GLP_RUNS_ROOT/manifold_${stage}_${prop}.npz"
    if [ -f "$out" ]; then echo "### have $out -- skipping"; continue; fi
    echo
    echo "################ $stage / $prop"
    python scripts/adhoc_manifold_pullback.py --stage "$stage" \
      --config "$CONFIG" \
      --ckpt "$TRAINED/checkpoints/glp_final.pt" \
      --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
      --property "$prop" --out "$out" "$@"
  done
done
