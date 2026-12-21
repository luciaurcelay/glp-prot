#!/bin/bash
#SBATCH --job-name=glp-explain
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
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
# exactly that reason. gemma-3-27b-it is 52 GB in bf16; GLP_LLM_PATH=gemma2-2b-it is the
# fast plumbing check.
#
# BATCH_SIZE IS 1, and that is not conservatism. MN5's acc H100s are the 64 GB SXM part,
# not the 80 GB one this header used to assume: the node reports 65247 MiB, so 52 GB of
# weights leave ~11 GB, and four concurrent ~4k-token prompts do not fit. Job 49111402
# (2026-11-16) died at BATCH_SIZE=4 with `OutOfMemory: tried to allocate 894.00 MiB` in
# Gemma3's MLP during the FIRST chunk's prefill. Raise it only with --gres=gpu:2.
#
# Needs Stage A's outputs, so submit it with a dependency on that job:
#   sbatch --dependency=afterok:<stage-A-jobid> scripts/launchers/submit_autointerp_explain.sh
# Args: <bundle.json> <localization.csv> <out-dir>, all defaulted to the 650M run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

# 52 GB of weights in a 64 GB card leaves little headroom, so hand the allocator back the
# reserved-but-unallocated blocks instead of letting fragmentation turn into an OOM (the
# 49111402 traceback's own suggestion: 1.78 GB was reserved and unused when it died).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BUNDLE="${1:-docs/autointerp/650m_localization/explainer_bundle.json}"
LOC="${2:-docs/autointerp/650m_localization/localization.csv}"
OUT="${3:-docs/autointerp/650m_explain}"
MODE="${MODE:-control}"
# BLIND=1 runs Gate 1b (plan §7.1): the same units with the Swiss-Prot annotations
# withheld, so the judge cannot read the concept name off its own prompt. Point it at a
# different OUT than the unblinded run -- the two files are not row-comparable.
BLIND_FLAG=""
[ "${BLIND:-0}" = "1" ] && BLIND_FLAG="--blind"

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
    --n "${N_CONTROL:-20}" --batch-size "${BATCH_SIZE:-1}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-256}" $BLIND_FLAG \
    ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
else
  python scripts/autointerp_explain.py explain \
    --bundle "$BUNDLE" --out "$OUT" --batch-size "${BATCH_SIZE:-1}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-256}" $BLIND_FLAG \
    ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
fi
