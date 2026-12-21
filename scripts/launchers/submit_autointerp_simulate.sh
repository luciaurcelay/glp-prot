#!/bin/bash
#SBATCH --job-name=glp-simulate
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Stage C of the autointerp port: SCORE the descriptions Stage B wrote, by how well they
# predict activation on proteins the explainer never saw. This is the step that turns a
# description into a measurement, and it is the metric InterPLM and Banerjee et al. share
# -- Luo et al. have no simulator, so their 1-5 judge scores are an opinion.
#
# Needs a bundle carrying `heldout_proteins`, i.e. Stage A run with
# --bundle-heldout-per-band (default 4 -> 20 held-out per unit, half `select` and half
# `report`). A bundle written before that flag existed has none, and the driver EXITS
# rather than scoring on the shown proteins -- which would measure recall of the prompt.
#
# Cost, which is the whole reason this is a separate job from Stage B: one call per
# (unit x held-out protein x level). The 20-unit control is ~20x10x2 = 400 calls, minutes.
# The 1000-unit random sample is ~20k calls / ~17M prefill tokens, i.e. 1-1.5 h of H100 on
# a 27B model -- so either two 2 h jobs, or drop to --bundle-heldout-per-band 2.
#
# BATCH_SIZE IS 1 for the same reason as Stage B: MN5's acc H100s are the 64 GB SXM part
# and gemma-3-27b-it is 52 GB in bf16. The simulator's prompts are much shorter than the
# explainer's (one protein, no activations), so 2-4 will usually fit -- measure before
# assuming, and read the Stage B header for what happened to job 49111402.
#
# Args: <bundle.json> <explanations.jsonl> <out-dir>, all defaulted to the 650M run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BUNDLE="${1:-docs/autointerp/650m_localization/explainer_bundle.json}"
EXPL="${2:-docs/autointerp/650m_explain/explanations.jsonl}"
OUT="${3:-docs/autointerp/650m_simulate}"

for f in "$BUNDLE" "$EXPL"; do
  [ -s "$f" ] || { echo "missing or empty: $f" >&2; exit 2; }
done
python - "$BUNDLE" <<'PY' || exit 2
import json, sys
u = json.load(open(sys.argv[1]))["units"]
n = sum(1 for x in u if x.get("heldout_proteins"))
print(f"=== bundle: {len(u)} units, {n} with heldout_proteins")
if not n:
    sys.exit("this bundle has no heldout_proteins -- re-run Stage A with "
             "--bundle-heldout-per-band, or Stage C would score on the shown proteins")
PY

echo "=== simulate: model=${GLP_LLM_PATH:-gemma3-27b-it} levels=${LEVELS:-protein,residue}"
echo "    bundle=$BUNDLE"
echo "    explanations=$EXPL"
echo "    out=$OUT"
[ -n "${PERMUTE_SEED:-}" ] && echo "    PERMUTED-DESCRIPTION NULL, seed=$PERMUTE_SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/autointerp_explain.py simulate \
  --bundle "$BUNDLE" --explanations "$EXPL" --out "$OUT" \
  --levels "${LEVELS:-protein,residue}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-64}" \
  ${PERMUTE_SEED:+--permute-descriptions "$PERMUTE_SEED"} \
  ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
