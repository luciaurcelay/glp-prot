#!/bin/bash
#SBATCH --job-name=glp-manifold-discover0
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 0 (scripts/discover_density_regions.py):
# density-driven discovery straight from GLP's own diffusion loss, independent of
# Step 2's neuron-graph clustering. Needs the GLP model + a GPU for every mode
# (diffusion loss IS a GLP forward pass). `--mode topology` is O(n^2) in
# --max-points (default 100 -> ~4950 pairs, each several forward passes) — the
# slowest of the three; raise --time before raising --max-points past a couple
# hundred.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_discover_density_regions.sh <MODE> <CONFIG> <CKPT> \
#       <OUT_DIR> [FEATURES_NPZ] [RAWH_NPZ] [extra discover_density_regions.py args...]
#   sbatch scripts/launchers/submit_discover_density_regions.sh ridges \
#       configs/configs_lucia/esm8m_500m_4096_d24_steering_crg.yaml \
#       /gpfs/.../uniref50_500m_4096_d24/checkpoints/glp_final.pt \
#       runs/manifold_regions_500m_d24 \
#       runs/manifold_regions_500m_d24/metrics/manifold_regions_glp_u0.9_block12_residue_n8.npz \
#       runs/manifold_regions_500m_d24/metrics/manifold_regions_rawh_residue.npz
#   sbatch scripts/launchers/submit_discover_density_regions.sh boundary \
#       configs/configs_lucia/esm8m_500m_4096_d24_steering_crg.yaml <CKPT> \
#       runs/manifold_regions_500m_d24 "" "" --n-synthetic 500 --u 0.9 --block 12
#   sbatch scripts/launchers/submit_discover_density_regions.sh topology \
#       configs/configs_lucia/esm8m_500m_4096_d24_steering_crg.yaml <CKPT> \
#       runs/manifold_regions_500m_d24 <FEATURES_NPZ> <RAWH_NPZ> --max-points 100

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

MODE="${1:?mode (ridges|boundary|topology) required}"
CONFIG="${2:?config yaml required}"
CKPT="${3:?ckpt required}"
OUT_DIR="${4:?out dir required}"
FEATURES="${5:-}"
RAWH="${6:-}"
shift $(( $# < 6 ? $# : 6 ))

record_launch "$(basename "$OUT_DIR")" "$MODE" "$CONFIG" "$CKPT" "$OUT_DIR" "$FEATURES" "$RAWH" "$@"

ARGS=(--mode "$MODE" --config "$CONFIG" --ckpt "$CKPT" --out-dir "$OUT_DIR")
[ -n "$FEATURES" ] && ARGS+=(--features "$FEATURES")
[ -n "$RAWH" ] && ARGS+=(--rawh-features "$RAWH")

python scripts/discover_density_regions.py "${ARGS[@]}" "$@"
