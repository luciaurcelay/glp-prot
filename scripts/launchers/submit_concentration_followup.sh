#!/bin/bash
#SBATCH --job-name=glp-concentration
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# The "meta-neurons concentrate what the dictionary spreads" follow-up, both stages in
# ONE job (acc_debug allows one submission at a time, and stage 2 reads stage 1's output):
#   1. test_nonlinearity.py  -> falsification.json      (R^2 of each winning meta-neuron
#                                                        on the full SAE dictionary)
#   2. probe_sae_topk.py     -> probing_sae_topk.json   (joint SAE probe over the top-k
#                                                        features, k=2,5,10,20)
#
# Both stages take their concept pool from PROBING_JSON's GLP-vs-SAE wins, so point them
# at the SAME probing run the paper's table quotes. The 2026-08-17 outputs were seeded by
# a probing.json computed on 1 of 4 eval shards (submit_pipeline.sh's N_SHARDS_PER_SPLIT
# default of 1) — 104 concepts / 94 wins — while the table now reports the full split
# (110 / 104). Hence the default below.
#
# N_SHARDS_PER_SPLIT is left EMPTY on purpose: unset means all shards in both scripts.
#
# EVAL_DIR, CKPT and SCALER must all be passed: the scripts derive them from the config's
# own output_dir leaf (uniref50_500m_4096_d24_steering), which holds neither the eval store
# nor the model. The defaults below are exactly what job 48299571 (the probing run this
# table quotes) used — the uniref50_500m_4096 store and the uniref50_500m_4096_d24
# checkpoints. probe_sae_topk.py needs no model: it only fits SAE logistic regressions and
# reads GLP's AUCs out of PROBING_JSON.
#
# probe_sae_topk.py defaults --out-dir to <output_dir>_probing, a DIFFERENT RunLogger leaf;
# it is pinned to the run dir below so both stages land in one metrics/ (as in 2026-08).
# Both stages now take --restart, and both TRUNCATE the partial when given it.
#
# Both stages write fixed filenames (falsification.json, probing_sae_topk.json) AND
# resume from a *_partial.jsonl that they APPEND to — a stale partial from a different
# concept pool is silently reused. Move the old ones aside before resubmitting.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_concentration_followup.sh
#   sbatch scripts/launchers/submit_concentration_followup.sh <CONFIG> <PROBING_JSON> \
#       <R2_THRESHOLD> <KS> <N_SHARDS_PER_SPLIT> <EVAL_DIR>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
PROBING_JSON="${2:-runs/uniref50_500m_4096_d24_steering/metrics/probing_full4shards.json}"
R2_THRESHOLD="${3:-1.01}"   # 1.01 = probe every winning concept, not just low-R^2 ones
KS="${4:-2,5,10,20}"
N_SHARDS_PER_SPLIT="${5:-}"
S1_RESTART="${9:-1}"   # 0 = let stage 1 resume from falsification_partial.jsonl
EVAL_DIR="${6:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"
CKPT_DIR="$GLP_RUNS_ROOT/uniref50_500m_4096_d24/checkpoints"
CKPT="${7:-$CKPT_DIR/glp_final.pt}"
SCALER="${8:-$CKPT_DIR/rep_statistics.pt}"

RUN_OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$RUN_OUT_DIR")"
record_launch "$RUN_NAME" "$@"

COMMON=(--config "$CONFIG" --probing-json "$PROBING_JSON")
[ -n "$N_SHARDS_PER_SPLIT" ] && COMMON+=(--n-shards-per-split "$N_SHARDS_PER_SPLIT")
[ -n "$EVAL_DIR" ] && COMMON+=(--eval-dir "$EVAL_DIR")

echo "[concentration] stage 1/2 — test_nonlinearity.py (R^2 on the SAE dictionary)"
S1_ARGS=(--ckpt "$CKPT" --scaler "$SCALER")
[ "$S1_RESTART" = "1" ] && S1_ARGS+=(--restart)
python scripts/test_nonlinearity.py "${COMMON[@]}" "${S1_ARGS[@]}"

echo "[concentration] stage 2/2 — probe_sae_topk.py (joint top-k SAE probe)"
python scripts/probe_sae_topk.py "${COMMON[@]}" \
    --out-dir "$RUN_OUT_DIR" --r2-threshold "$R2_THRESHOLD" --ks "$KS" --restart
