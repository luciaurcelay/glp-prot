#!/bin/bash
#SBATCH --job-name=glp-typicality-650m
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 2 at 650M: the Mahalanobis baseline on the three held-out 650M steering runs of §23.
# At 8M (§24) the Gaussian tied the GLP in every selector direction (Spearman ~0.95). 650M
# is where glp_high was good on both axes, so this is the scale that decides whether the
# selector subsection can claim parity there too. Parity is the claim, not an advantage:
# the GLP's distinct value is on-manifold editing/generation, which d_M cannot do.
#
# Three steps in one job (acc_debug allows one job at a time):
#   1. fit d_M on the 650M layer-18 store (CPU-cheap: one pass over a 600k-row sample);
#   2. re-embed and rescore each run, printing the protocol self-check (Spearman of
#      recomputed vs stored loss must be >= 0.95 or the comparison is void);
#   3. rebuild the selector table, including the new maha_resid_high arm.
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_typicality_baselines_650m.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_TYP_CONFIG:-configs/esm650m_100m_4096_d24_steer.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/esm650m_100m_4096_d24}"
STEER="$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer"
MAHA="${GLP_MAHA:-$STEER/checkpoints/mahalanobis.pt}"
TYP_DIR="${GLP_TYPICALITY_DIR:-$GLP_RUNS_ROOT/typicality_rescored_650m}"

RUNS=(
  "steering_diffmean_hydro_650m_hydro_up_n40"
  "steering_diffmean_charge_650m_charge_bidir_n40"
  "steering_diffmean_instability_650m_instability_bidir_n40"
)

if [ ! -f "$MAHA" ]; then
  echo "=== fitting Mahalanobis on the 650M store -> $MAHA"
  python scripts/fit_mahalanobis.py --config "$CONFIG" --out "$MAHA"
fi

for leaf in "${RUNS[@]}"; do
  echo "=== rescoring $leaf"
  python scripts/rescore_typicality_baselines.py \
    --run-dir "$STEER/$leaf" \
    --config "$CONFIG" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    --mahalanobis "$MAHA" \
    --out-dir "$TYP_DIR/$leaf" "$@"
done

echo "=== rebuilding the 650M selector comparison (now with the Mahalanobis arm)"
python scripts/analyze_typicality_selector.py --out-dir runs/typicality_selector_650m \
  --typicality-dir "$TYP_DIR" \
  --runs hydrophobicity="$STEER/${RUNS[0]}" charge="$STEER/${RUNS[1]}" \
         instability="$STEER/${RUNS[2]}"
