#!/bin/bash
#SBATCH --job-name=glp-maha-sel
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh
TRAINED="$GLP_RUNS_ROOT/uniref50_500m_4096_d24"
python scripts/run_steering.py \
  --config configs/configs_lucia/esm8m_500m_4096_d24.yaml \
  --experiment B --exp-name hre_off_manifold_maha_gravy_r8_t4_n20 \
  --alphas 0,1,5 --max-heldout 20 --property gravy --directions up,down \
  --mask-selection off_manifold --density-source mahalanobis \
  --mahalanobis "$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/checkpoints/mahalanobis.pt" \
  --n-mutations 4 --n-rounds 8 --temperature 1.0 --t-start 0.7 \
  --contrast "$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" \
  --eval-dir "$GLP_DATA_ROOT/uniref50_100m/swissprot/processed" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt"
