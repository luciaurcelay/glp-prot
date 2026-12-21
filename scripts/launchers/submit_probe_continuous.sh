#!/bin/bash
#SBATCH --job-name=glp-probe-continuous
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Continuous-property 1-D probing (scripts/probe_continuous.py) — the Spearman-rho
# counterpart to submit_run_probing.sh's discrete AUC pass, for whichever host/config
# is given. Written to fill the 650M gap in Table 1 (paper currently has continuous
# rho at 8M only); reuses the same checkpoint/eval-dir plumbing as the completed
# discrete 650M probing run (runs/esm650m_100m_4096_d24/metrics/probing.json).
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_probe_continuous.sh
#   sbatch scripts/launchers/submit_probe_continuous.sh configs/esm650m_100m_4096_d24.yaml \
#     /gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm650m_pilot_l18/swissprot/processed

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/esm8m_h100.yaml}"
EVAL_DIR="${2:-}"
CKPT="${3:-}"
SCALER="${4:-}"

OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"
record_launch "$RUN_NAME" "$@"

ARGS=(--config "$CONFIG")
[ -n "$EVAL_DIR" ] && ARGS+=(--eval-dir "$EVAL_DIR")
[ -n "$CKPT" ] && ARGS+=(--ckpt "$CKPT")
[ -n "$SCALER" ] && ARGS+=(--scaler "$SCALER")

# Anything past arg 4 is forwarded verbatim (e.g. --max-proteins, --skip-leakage-check).
# NB probe_continuous.py has no --metrics-suffix: it overwrites metrics/probing_continuous
# .json in place, so copy a published one aside before re-running at a different
# --max-proteins (the _n2000 file is that convention).
python scripts/probe_continuous.py "${ARGS[@]}" "${@:5}"
