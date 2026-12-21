#!/bin/bash
#SBATCH --job-name=glp-facets
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Can a richer explainer describe a meta-neuron whose top proteins span two families?
# (2026-12-02; the RING/kinase unit 57394 is the case that prompted it: its explainer saw
# 2 RING proteins on top and wrote "RING", while 7 of its 8 held-out top/high proteins are
# kinases, so the simulator scored -0.10.)
#
# A 2x2 over (what the explainer sees) x (what it may write), plus Banerjee et al.'s
# candidate selection, on the probe WINNERS of BOTH arms, with every variant scored on
# the SAME held-out proteins as the baseline:
#
#   base   / single   the existing runs (650m_explain_ho1000, 650m_sae_explain_pilot100)
#   extra  / single   +8 shown proteins in each of the top and high bands
#   base   / multi    --prompt multi: may name up to three groups
#   extra  / multi    both
#   base   / cand5    5 sampled candidates, chosen on `select`, reported on `report`
#
# The held-out set is identical by construction (extra proteins are drawn after it,
# bundle_unit) and checked here against the baseline bundles before anything is spent.
#
# Idempotent: every step resumes, a finished step exits before loading a model, and the
# job writes $OUT/DONE only when every step has completed. chain_logs/chain_autointerp_
# facets.sh resubmits it until DONE appears (acc_debug's 2 h cap).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT=docs/autointerp/facets
CONFIG=configs/esm650m_100m_4096_d24.yaml
EVAL_DIR="$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed"
PROBING="$GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl"
BASE_GLP=docs/autointerp/650m_localization_ho1000/explainer_bundle.json
BASE_SAE=docs/autointerp/650m_sae_localization_pilot100/explainer_bundle.json
EXTRA=8
DUMP=24
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# ------------------------------------------------------------------ 1. bundles (GPU, ~5 min each)
for ARM in glp sae; do
  B="$OUT/${ARM}_extra/explainer_bundle.json"
  if [ ! -s "$B" ]; then
    echo "=== [facets] bundle $ARM (extra=$EXTRA, dump top $DUMP)"
    python scripts/autointerp_localization.py \
      --config "$CONFIG" --eval-dir "$EVAL_DIR" --probing "$PROBING" \
      --out "$OUT/${ARM}_extra" --split test --n-shards 1 --draws 1 \
      --n-random 0 --u-random 0.9 --bundle-only --arm "$ARM" \
      --bundle-per-band 2 --bundle-heldout-per-band 4 \
      --bundle-extra-per-band "$EXTRA" --bundle-dump-top "$DUMP"
  fi
done

# ------------------------------------------------------------------ 2. gate + base bundles (CPU)
# The new bundles' held-out proteins (and their truth) and non-extra shown proteins must
# equal the baseline bundles' for every winner, or a variant would be scored on other
# proteins than the baseline it is compared with. The base bundles for the other
# variants are the BASELINE files filtered to winners, so their prompts are the
# baseline's prompts byte for byte.
python - "$OUT" "$BASE_GLP" "$BASE_SAE" <<'PY'
import json, sys
out, base = sys.argv[1], {"glp": sys.argv[2], "sae": sys.argv[3]}
strip = lambda p: {k: v for k, v in p.items() if k != "extra"}
for arm in ("glp", "sae"):
    old = json.load(open(base[arm]))
    new = json.load(open(f"{out}/{arm}_extra/explainer_bundle.json"))
    ob = {u["unit_index"]: u for u in old["units"] if u["group"] == "winner"}
    nb = {u["unit_index"]: u for u in new["units"] if u["group"] == "winner"}
    if set(ob) != set(nb):
        sys.exit(f"GATE FAILED [{arm}]: winner sets differ: {len(ob)} vs {len(nb)}")
    bad = [i for i in ob if ob[i]["heldout_proteins"] != nb[i]["heldout_proteins"]
           or ob[i]["proteins"] != [strip(p) for p in nb[i]["proteins"] if not p.get("extra")]]
    if bad:
        sys.exit(f"GATE FAILED [{arm}]: {len(bad)} units differ from baseline, e.g. {bad[:3]}")
    n_extra = sum(sum(bool(p.get("extra")) for p in u["proteins"]) for u in nb.values())
    print(f"gate ok [{arm}]: {len(nb)} winners, held-out identical to baseline, "
          f"{n_extra / len(nb):.1f} extra shown proteins per unit")
    keep = dict(old); keep["units"] = [ob[i] for i in sorted(ob)]
    json.dump(keep, open(f"{out}/{arm}_base_bundle.json", "w"))
PY

# ------------------------------------------------------------------ 3. explain + simulate
# Most informative first, so a chain that dies late still leaves the main contrasts.
#   name        bundle   prompt  candidates  explain batch
STEPS="extra_single extra single 1 1
base_multi   base  multi  1 1
extra_multi  extra multi  1 1
base_cand5   base  single 5 4"
while read -r NAME BUN PROMPT M BS; do
  for ARM in glp sae; do
    if [ "$BUN" = extra ]; then B="$OUT/${ARM}_extra/explainer_bundle.json"
    else B="$OUT/${ARM}_base_bundle.json"; fi
    echo "=== [facets] $ARM $NAME: explain (prompt=$PROMPT, candidates=$M)"
    python scripts/autointerp_explain.py explain --bundle "$B" \
      --out "$OUT/${ARM}_${NAME}" --prompt "$PROMPT" --n-candidates "$M" \
      --batch-size "$BS" --max-new-tokens 256 ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
    echo "=== [facets] $ARM $NAME: simulate"
    python scripts/autointerp_explain.py simulate --bundle "$B" \
      --explanations "$OUT/${ARM}_${NAME}/explanations.jsonl" \
      --out "$OUT/${ARM}_${NAME}_sim" --levels protein --batch-size 4 \
      --max-new-tokens 64 ${GLP_LLM_PATH:+--model "$GLP_LLM_PATH"}
  done
done <<< "$STEPS"

date > "$OUT/DONE"
echo "=== [facets] ALL STEPS DONE"
