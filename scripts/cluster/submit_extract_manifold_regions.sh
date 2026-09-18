#!/bin/bash
#SBATCH --job-name=glp-manifold-extract
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Manifold Region Discovery Step 1 (scripts/extract_manifold_regions.py): meta-neuron
# activations for the held-out Swiss-Prot eval split, one fixed (u, block) per job —
# submit once per u/block you want to study, never mix them in one matrix.
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_extract_manifold_regions.sh <CONFIG> <U> <BLOCK> [UNIT] \
#       [N_NOISE] [MAX_PROTEINS] [OUT_DIR] [EVAL_DIR] [CKPT] [SCALER]
#   sbatch scripts/cluster/submit_extract_manifold_regions.sh \
#       configs/esm650m_100m_4096_d24_steer.yaml 0.9 12 protein 8 2000

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${1:?config yaml required}"
U="${2:?--u required}"
BLOCK="${3:?--block required}"
UNIT="${4:-protein}"
N_NOISE="${5:-8}"
MAX_PROTEINS="${6:-2000}"
OUT_DIR="${7:-}"
EVAL_DIR="${8:-}"
CKPT="${9:-}"
SCALER="${10:-}"

RUN_OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$RUN_OUT_DIR")"
record_launch "$RUN_NAME" "$@"

ARGS=(--config "$CONFIG" --u "$U" --block "$BLOCK" --unit "$UNIT" --n-noise "$N_NOISE"
      --max-proteins "$MAX_PROTEINS")
[ -n "$OUT_DIR" ] && ARGS+=(--out-dir "$OUT_DIR")
[ -n "$EVAL_DIR" ] && ARGS+=(--eval-dir "$EVAL_DIR")
[ -n "$CKPT" ] && ARGS+=(--ckpt "$CKPT")
[ -n "$SCALER" ] && ARGS+=(--scaler "$SCALER")

python scripts/extract_manifold_regions.py "${ARGS[@]}"
