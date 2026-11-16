#!/bin/bash
#SBATCH --job-name=glp-explain
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Stage B of the autointerp port: describe meta-neurons with a local open model.
#
# MODE=control (the default) runs the POSITIVE CONTROL first and only that: the 20
# winners whose concept localization Stage A already measured as near-perfect, with the
# known concept printed beside the model's description. Read it before paying for the
# full run -- if the model cannot describe units we know mark a domain, the pipeline is
# unusable and this costs minutes instead of an hour. MODE=explain does every unit in
# the bundle.
#
# The model is read from disk (scratch, from the nla_sae project) and nothing is
# downloaded: compute nodes have no network, and env_mn5.sh sets HF_HUB_OFFLINE=1 for
# exactly that reason. gemma-3-27b-it is 52 GB in bf16, which fits an 80 GB H100 with
# room for the ~4k-token prompts; GLP_LLM_PATH=gemma2-2b-it is the fast plumbing check.
#
# Needs Stage A's outputs, so submit it with a dependency on that job:
#   sbatch --dependency=afterok:<stage-A-jobid> scripts/cluster/submit_autointerp_explain.sh
# Args: <bundle.json> <localization.csv> <out-dir>, all defaulted to the 650M run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

BUNDLE="${1:-docs/autointerp/650m_localization/explainer_bundle.json}"
LOC="${2:-docs/autointerp/650m_localization/localization.csv}"
OUT="${3:-docs/autointerp/650m_explain}"
MODE="${MODE:-control}"

for f in "$BUNDLE" "$LOC"; do
  [ -s "$f" ] || { echo "missing or empty: $f -- did Stage A finish?" >&2; exit 2; }
done

echo "=== explain: mode=$MODE model=${GLP_LLM_PATH:-gemma3-27b-it}"
echo "    bundle=$BUNDLE"
echo "    out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ "$MODE" = "control" ]; then
  python scripts/autointerp_explain.py positive-control \
    --bundle "$BUNDLE" --localization "$LOC" --out "$OUT" \
    --n "${N_CONTROL:-20}" --batch-size "${BATCH_SIZE:-4}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-256}" ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
else
  python scripts/autointerp_explain.py explain \
    --bundle "$BUNDLE" --out "$OUT" --batch-size "${BATCH_SIZE:-4}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-256}" ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
fi
