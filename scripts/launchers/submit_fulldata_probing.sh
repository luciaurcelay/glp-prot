#!/bin/bash
#SBATCH --job-name=glp-fulldata-probing
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Two loose ends from the "is this on the full data?" question (2026-10-17), in one job
# because acc_debug allows one at a time.
#
# STEP 1 (minutes) -- the Mahalanobis fit used 500k of the 650M store's 100M rows. 500k
# rows for a 1280x1280 covariance is ample on paper and was never checked, so refit at 2M
# to a SEPARATE path: overwriting mahalanobis.pt would silently change what SS25 was
# computed from. Compare the printed quantiles against SS25's (p50 34.085, p95 50.074,
# p99 61.475, p99/p50 1.80); a shift means the 500k fit was undersampled.
#
# STEP 2 (the long one, ~40min estimated) -- probing on the WHOLE eval set. Both the
# headline 0.8969 and SS22's control ran on --n-shards-per-split 1, i.e. shard_0 +
# shard_4, ~1.26M of 5.05M residues (25%). That default comes from
# submit_probing_pipeline.sh:46 and existed to bound a cache on a 16GB Mac. All three arms
# (glp, glp_rand, sae) saw the same residues, so the COMPARISON was always fair; what is
# unverified is whether either absolute AUC holds on the other 75%.
#
# Writes --metrics-suffix _full, so SS22's probing_randinit*.json are untouched and the two
# can be diffed. Resumable from metrics/probing_partial_full.jsonl: if the 2h cap kills it,
# resubmit and it continues (Step 1 is skipped once its output exists).
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_fulldata_probing.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

M650_CONFIG="${GLP_650M_CONFIG:-configs/esm650m_100m_4096_d24_steer.yaml}"
MAHA_2M="$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer/checkpoints/mahalanobis_2m.pt"

if [ ! -f "$MAHA_2M" ]; then
  echo "=== STEP 1: refitting d_M at 2M rows (SS25 used 500k) -> $MAHA_2M"
  python scripts/fit_mahalanobis.py --config "$M650_CONFIG" \
    --max-sample 2000000 --holdout 100000 --out "$MAHA_2M"
else
  echo "=== STEP 1: $MAHA_2M exists, skipping"
fi

echo
echo "=== STEP 2: probing on the full eval set (4+4 shards) -- glp, glp_rand, sae"
# run_probing.py is called directly rather than through submit_randinit_probing.sh:
# nesting the launchers would re-source the env and re-run record_launch, which moves
# this job's own .out/.err while it is still writing to them.
CONFIG="${GLP_RANDINIT_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"

record_launch "randinit_control_d24" "$CONFIG" "$@"

python scripts/run_probing.py \
  --config "$CONFIG" \
  --methods glp,glp_rand,sae \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --n-shards-per-split 4 \
  --metrics-suffix _full \
  --skip-leakage-check \
  "$@"
