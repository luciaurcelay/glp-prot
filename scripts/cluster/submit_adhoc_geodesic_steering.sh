#!/bin/bash
#SBATCH --job-name=glp-geosteer
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Geodesic steering vs the chord, both formulations (scripts/adhoc_geodesic_steering.py).
# Measured in BEHAVIOUR space -- expected hydropathy under p(aa) from one forward pass --
# so neither arm goes through the masked-Gibbs loop and neither is bounded by its fixed
# point. Validates its differentiable ESM head against the model's own logits first.
#
#   sbatch scripts/cluster/submit_adhoc_geodesic_steering.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"

common=(--config "$CONFIG" --contrast "$CONTRAST"
        --ckpt "$TRAINED/checkpoints/glp_final.pt"
        --scaler "$TRAINED/checkpoints/rep_statistics.pt"
        --n-seqs "${GLP_NSEQ:-12}")

echo "=== MODE 1/2: geodesic (same direction v, corrected every step)"
python scripts/adhoc_geodesic_steering.py "${common[@]}" --mode geodesic "$@"

echo
echo "=== MODE 2/2: level set (nearest typical point with the chord's own gravy)"
python scripts/adhoc_geodesic_steering.py "${common[@]}" --mode levelset "$@"
