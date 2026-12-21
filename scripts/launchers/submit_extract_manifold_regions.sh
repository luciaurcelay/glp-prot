#!/bin/bash
#SBATCH --job-name=glp-manifold-extract
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 1 (+ Step 2b's activation source,
# scripts/extract_manifold_regions.py): features for the held-out Swiss-Prot eval
# split from ONE arm (--source glp|sae|rawh). For --source glp, one fixed (u, block)
# per job — submit once per u/block you want to study, never mix them in one matrix.
# --u/--block are ignored (and not required) for --source sae|rawh.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_extract_manifold_regions.sh <CONFIG> <SOURCE> [U] [BLOCK] \
#       [UNIT] [N_NOISE] [MAX_PROTEINS] [OUT_DIR] [EVAL_DIR] [CKPT] [SCALER] [MODEL_NAME]
#   sbatch scripts/launchers/submit_extract_manifold_regions.sh \
#       configs/esm650m_100m_4096_d24_steer.yaml glp 0.9 12 protein 8 2000
#   sbatch scripts/launchers/submit_extract_manifold_regions.sh \
#       configs/esm650m_100m_4096_d24_steer.yaml sae "" "" protein
#   sbatch scripts/launchers/submit_extract_manifold_regions.sh \
#       configs/esm650m_100m_4096_d24_steer.yaml rawh "" "" protein

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:?config yaml required}"
SOURCE="${2:?--source (glp|sae|rawh) required}"
U="${3:-}"
BLOCK="${4:-}"
UNIT="${5:-protein}"
N_NOISE="${6:-8}"
MAX_PROTEINS="${7:-2000}"
OUT_DIR="${8:-}"
EVAL_DIR="${9:-}"
CKPT="${10:-}"
SCALER="${11:-}"
MODEL_NAME="${12:-}"

RUN_OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$RUN_OUT_DIR")"
record_launch "$RUN_NAME" "$@"

ARGS=(--config "$CONFIG" --source "$SOURCE" --unit "$UNIT" --n-noise "$N_NOISE"
      --max-proteins "$MAX_PROTEINS")
[ -n "$U" ] && ARGS+=(--u "$U")
[ -n "$BLOCK" ] && ARGS+=(--block "$BLOCK")
[ -n "$OUT_DIR" ] && ARGS+=(--out-dir "$OUT_DIR")
[ -n "$EVAL_DIR" ] && ARGS+=(--eval-dir "$EVAL_DIR")
[ -n "$CKPT" ] && ARGS+=(--ckpt "$CKPT")
[ -n "$SCALER" ] && ARGS+=(--scaler "$SCALER")
[ -n "$MODEL_NAME" ] && ARGS+=(--model-name "$MODEL_NAME")

python scripts/extract_manifold_regions.py "${ARGS[@]}"
