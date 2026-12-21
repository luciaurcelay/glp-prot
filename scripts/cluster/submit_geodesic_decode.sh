#!/bin/bash
#SBATCH --job-name=glp-geodec
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Does the single-pass geodesic result survive the decoder?
#
# The geodesic has only ever been measured as one edit (SS32/SS35). This runs it as the
# steer_fn inside the real masked-Gibbs loop, at 1 and 10 rounds, against the chord cells
# already on disk and folded: 3a_random_gravy_r1_n20 and _r10_n20 (same config, same
# contrast, same 20 held-out starts, byte-identical except --steer-mode).
#
# Expect little at 1 round: efficacy there is 0.25 divergence at alpha=5 and the
# single-pass geodesic deviates from the chord by 2-4%, so 1 round is the best cell for
# foldability and the worst for resolving a difference. The accumulation hypothesis the
# arm was written for lives at 10.
#
# The geodesic's alpha=0 is NOT the identity (the corrector runs with no predictor), so it
# carries its own drift and must be differenced against its own alpha=0 -- which is why 0
# stays in the grid.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env_mn5.sh

CONFIG="configs/configs_lucia/esm8m_500m_4096_d24.yaml"
TRAINED="$GLP_RUNS_ROOT/uniref50_500m_4096_d24"
EVAL_DIR="$GLP_DATA_ROOT/uniref50_100m/swissprot/processed"
CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
PROPERTY=gravy
ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"

for ROUNDS in $(echo "${GLP_ROUNDS_LIST:-1,10}" | tr ',' ' '); do
  NAME="geodec_${PROPERTY}_r${ROUNDS}_n${NSEQ}"
  echo
  echo "=== geodesic in the decode loop: $ROUNDS rounds -> steering_$NAME"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$NAME" \
    --alphas "$ALPHAS" \
    --max-heldout "$NSEQ" \
    --property "$PROPERTY" \
    --directions up,down \
    --steer-mode geodesic \
    --mask-selection random \
    --mask-fraction 0.10 \
    --n-rounds "$ROUNDS" \
    --temperature 1.0 \
    --t-start 0.7 \
    --contrast "$CONTRAST" \
    --eval-dir "$EVAL_DIR" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    "$@"
done

echo
echo "=== done. Next: sbatch scripts/cluster/submit_fold.sh for each cell, then compare"
echo "    against steering_diffmean_hydro_3a_random_gravy_r{1,10}_n20 (chord, already folded)."
