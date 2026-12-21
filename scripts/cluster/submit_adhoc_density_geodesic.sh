#!/bin/bash
#SBATCH --job-name=glp-geodesic
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Does the straight line between two real activations leave the manifold, and does a
# density geodesic avoid it? (scripts/adhoc_density_geodesic.py). Runs the GLP energy and
# scored additionally by a model-free k-NN referee, which is the control that counts.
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

# The Gaussian arm is NOT run by default. Its result is derivable on paper -- a Gaussian's
# high-density set is an ellipsoid, chords between interior points stay interior, so its
# density geodesic has nothing to curve toward -- and measuring it confirmed exactly that
# (1.0% of the bulge removed, +0.0% detour, run 47463240). It also cannot serve as the
# control it was cast as, since both arms were scored by the GLP's own metric. The real
# control is --knn-referee, which scores waypoints by distance to real held-out
# activations and so belongs to neither model. Add --energy gauss by hand if a reviewer
# asks for the number again.
python scripts/adhoc_density_geodesic.py "${common[@]}" --energy glp \
  --knn-referee "${GLP_KNN:-10}" "$@"
