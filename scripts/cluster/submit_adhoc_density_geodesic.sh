#!/bin/bash
#SBATCH --job-name=glp-geodesic
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Does the straight line between two real activations leave the manifold, and does a
# density geodesic avoid it? (scripts/adhoc_density_geodesic.py). Runs the GLP energy and
# then the Gaussian control, so the parity question is answered in the same job.
#
#   sbatch scripts/cluster/submit_adhoc_density_geodesic.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"

common=(--config "$CONFIG" --contrast "$CONTRAST"
        --ckpt "$TRAINED/checkpoints/glp_final.pt"
        --scaler "$TRAINED/checkpoints/rep_statistics.pt"
        --n-pairs "${GLP_NPAIRS:-24}")

echo "=== ARM 1/2: density geodesic shaped by the GLP"
python scripts/adhoc_density_geodesic.py "${common[@]}" --energy glp "$@"

echo
echo "=== ARM 2/2: same, shaped by a Gaussian (parity control)"
python scripts/adhoc_density_geodesic.py "${common[@]}" --energy gauss "$@"
