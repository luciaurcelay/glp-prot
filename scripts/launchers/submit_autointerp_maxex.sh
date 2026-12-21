#!/bin/bash
#SBATCH --job-name=glp-maxex
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Maximally activating proteins per GLP meta-neuron — Luo et al. §5.3 / Table 5, ported
# to proteins. See scripts/autointerp_max_examples.py for what this does and the three
# ways the protein/meta-neuron case differs from theirs (per-unit `u`, stochastic
# activations, signed units).
#
# Needs a GPU: the bank is 24 blocks x d_mlp 5120 and the corpus is ~1.3M residues, so
# one draw is ~1.3 PFLOP. Defaults (1 shard, 3 draws, 101 units) are sized to fit the
# acc_debug 2h cap with room to spare.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_autointerp_maxex.sh                      # 650M frozen-110
#   sbatch scripts/launchers/submit_autointerp_maxex.sh <config> <eval_dir> <probing_jsonl> <out>
#   MAX_UNITS=5 DRAWS=1 sbatch scripts/launchers/submit_autointerp_maxex.sh  # smoke
# Anything past arg 4 is forwarded verbatim to the python script.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/esm650m_100m_4096_d24.yaml}"
EVAL_DIR="${2:-$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed}"
PROBING="${3:-$GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl}"
OUT="${4:-docs/autointerp/650m_frozen110}"

OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"
record_launch "$RUN_NAME" "$@"

echo "=== maxex: config=$CONFIG"
echo "    eval_dir=$EVAL_DIR"
echo "    probing=$PROBING"
echo "    out=$OUT  shards=${N_SHARDS:-1} draws=${DRAWS:-3} max_units=${MAX_UNITS:-0}"

python scripts/autointerp_max_examples.py \
  --config "$CONFIG" --eval-dir "$EVAL_DIR" --probing "$PROBING" --out "$OUT" \
  --split "${SPLIT:-test}" --n-shards "${N_SHARDS:-1}" --draws "${DRAWS:-3}" \
  --max-units "${MAX_UNITS:-0}" --batch-size "${BATCH_SIZE:-1024}" "${@:5}"
