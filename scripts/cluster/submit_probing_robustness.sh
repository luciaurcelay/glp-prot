#!/bin/bash
#SBATCH --job-name=glp-probe-robust
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Two probing robustness controls, both against the unrotated full-eval-set run
# (randinit_control_d24/metrics/probing_full.json: GLP 0.9026 / SAE 0.8453).
#
#  PASS 1 --rotate-basis: is the NEURON BASIS privileged, or would any direction in the
#    same subspace do? Rotates within contiguous groups of 1280 columns, preserving each
#    group's span. Run on glp AND sae: the SAE's basis is DESIGNED to be privileged, so
#    if rotation does not hurt it either, the test has no power and says nothing about GLP.
#  PASS 2 --probe-noise-seed: the bank is a function of one (t, eps) draw, so the probing
#    features are stochastic. Varying the draw and nothing else prices that variation.
#
# Cheap pass first, so a 2h timeout cannot cost both.
#
#   sbatch scripts/cluster/submit_probing_robustness.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_RANDINIT_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"

record_launch "randinit_control_d24" "$CONFIG" "$@"

common=(--config "$CONFIG" --eval-dir "$EVAL_DIR"
        --ckpt "$TRAINED/checkpoints/glp_final.pt"
        --scaler "$TRAINED/checkpoints/rep_statistics.pt"
        --n-shards-per-split 4 --skip-leakage-check)

echo "=== PASS 2/2 first (cheaper): noise-draw variation, glp only"
python scripts/run_probing.py "${common[@]}" \
  --methods glp --probe-noise-seed "${GLP_NOISE_SEED:-4242}" \
  --metrics-suffix _noiseseed "$@"

echo
echo "=== PASS 1/2: rotated basis, glp + sae"
python scripts/run_probing.py "${common[@]}" \
  --methods glp,sae --rotate-basis "${GLP_ROT_SEED:-0}" \
  --rotate-group-width "${GLP_ROT_WIDTH:-1280}" \
  --metrics-suffix _rotated "$@"
