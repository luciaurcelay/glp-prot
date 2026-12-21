#!/bin/bash
#SBATCH --job-name=glp-loc
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Concept localization per meta-neuron: winners (probing join) vs a seeded random sample
# of the bank. See scripts/autointerp_localization.py for the design and, in particular,
# for why the best-concept AUC must be read against the permutation null and never
# against 0.5.
#
# Cost. One activation pass per distinct timestep over the corpus; the pass is priced by
# the corpus and the batch size, not by the number of units (meta_neuron_bank builds the
# whole bank per batch and we slice it), so asking for 1000 random units is nearly free
# on top of the winners. Defaults (1 shard, 1 draw) are sized for the acc_debug 2h cap.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_autointerp_localization.sh                     # 650M frozen-110
#   sbatch scripts/launchers/submit_autointerp_localization.sh <config> <eval_dir> <probing> <out>
#   MAX_UNITS=5 N_RANDOM=20 N_PERM=3 sbatch scripts/launchers/submit_autointerp_localization.sh  # smoke
# Anything past arg 4 is forwarded verbatim to the python script.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/esm650m_100m_4096_d24.yaml}"
EVAL_DIR="${2:-$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed}"
PROBING="${3:-$GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl}"
OUT="${4:-docs/autointerp/650m_localization}"

OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
record_launch "$(basename "$OUT_DIR")" "$@"

echo "=== localization: config=$CONFIG"
echo "    eval_dir=$EVAL_DIR"
echo "    probing=$PROBING"
echo "    out=$OUT  shards=${N_SHARDS:-1} draws=${DRAWS:-1} random=${N_RANDOM:-1000}"

python scripts/autointerp_localization.py \
  --config "$CONFIG" --eval-dir "$EVAL_DIR" --probing "$PROBING" --out "$OUT" \
  --split "${SPLIT:-test}" --n-shards "${N_SHARDS:-1}" --draws "${DRAWS:-1}" \
  --n-random "${N_RANDOM:-1000}" --u-random "${U_RANDOM:-0.9}" \
  --top-proteins "${TOP_PROTEINS:-20}" \
  --n-random-proteins "${N_RANDOM_PROTEINS:-50}" \
  --n-perm "${N_PERM:-10}" --max-units "${MAX_UNITS:-0}" \
  --batch-size "${BATCH_SIZE:-1024}" "${@:5}"
