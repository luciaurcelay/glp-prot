#!/bin/bash
#SBATCH --job-name=glp-typicality-base
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 2 of the selector experiment: add the cheap Mahalanobis baseline to the three
# canonical Exp B runs, on the SAME protocol as their diffusion loss, then rebuild the
# comparison table.
#
# Run only because Step 1B's GLP arm worked: ranking generations by ascending GLP
# diffusion loss cuts degeneracy from 2.2% to 0.4% at k=0.20 and survives stratification
# by (alpha, arm, direction) at p=7e-05. The question now is whether a ~90x cheaper
# Gaussian statistic (Zhang et al. arXiv:2608.18597 App. F) does the same job -- if it
# ties, flow matching earns nothing as a selector and the paper must say so.
#
# Each run is re-embedded and rescored; the script prints a self-check correlating its
# recomputed diffusion loss against the stored column, and a Spearman below 0.95 means
# the protocols differ and the comparison is void. Read it.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_typicality_baselines.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_TYP_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The fitted on-manifold reference. Lives with the steering run it was fit for.
MAHA="${GLP_MAHA:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/checkpoints/mahalanobis.pt}"

# steering_crg/* belong to crg562661 and are read-only to us (group r-x ACL), which is
# what killed job 47397932 on write. The augmented CSVs go here instead; the analyzer
# looks here first.
TYP_DIR="${GLP_TYPICALITY_DIR:-$GLP_RUNS_ROOT/typicality_rescored}"

RUNS=(
  "steering_crg/steering_diffmean_hydro_bidir_n40"
  "steering_crg/steering_diffmean_charge_rel_charge_n40"
  "steering_crg/steering_diffmean_instability_rel_instability_n40"
)

for rel in "${RUNS[@]}"; do
  echo "=== rescoring $rel"
  python scripts/rescore_typicality_baselines.py \
    --run-dir "$GLP_RUNS_ROOT/$rel" \
    --config "$CONFIG" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    --mahalanobis "$MAHA" \
    --out-dir "$TYP_DIR/$(basename "$rel")" "$@"
done

echo "=== rebuilding the selector comparison (now with the Mahalanobis arm)"
python scripts/analyze_typicality_selector.py --out-dir runs/typicality_selector \
  --typicality-dir "$TYP_DIR"
