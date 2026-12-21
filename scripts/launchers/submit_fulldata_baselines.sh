#!/bin/bash
#SBATCH --job-name=glp-fulldata-base
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# The two baselines the full-data run (SS26) did not cover: ESM's own FFN neurons
# (raw_mlp) and the raw residual stream (raw_layer). Without them the paper's 8M probing
# column cannot be moved to the full evaluation set at all -- three of five arms on 100%
# and two on 25% is a mixed-basis table, which is worse than one honest footnote.
#
# Writes --metrics-suffix _full_base, NOT _full. Sharing the suffix would resume from
# SS26's partial file and then rewrite probing_full.json with an `aggregate` block covering
# only the two methods requested here, dropping the glp/sae/glp_rand aggregates
# (run_probing.py:304 aggregates over `methods`, not over every row it loaded). A separate
# suffix keeps SS26 intact; the two files are merged at analysis time.
#
# raw_mlp builds a per-residue FFN bank first and caches it on disk as
# <processed>/cache/raw_mlp_{valid,test}_s4.npy -- 2.53M x 1280 fp16 = ~6.5 GB per split,
# ~13 GB total, on scratch (which has headroom; gpfs_projects is currently over its group
# quota). That pass is what --n-shards-per-split was originally capping, on a 16 GB laptop.
# The cache is built once and reused, so a resubmit after a timeout is cheap.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_fulldata_baselines.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_RANDINIT_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"

record_launch "randinit_control_d24" "$CONFIG" "$@"

python scripts/run_probing.py \
  --config "$CONFIG" \
  --methods raw_mlp,raw_layer \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --n-shards-per-split 4 \
  --metrics-suffix _full_base \
  --skip-leakage-check \
  "$@"
