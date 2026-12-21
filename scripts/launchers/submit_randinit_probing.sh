#!/bin/bash
#SBATCH --job-name=glp-randinit-probe
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Experiment 1A: is the probing claim (paper Tab. 2 / §3.2) about what GLP LEARNED, or
# about its candidate-search budget?
#
# GLP searches n_blocks*d_mlp*|u_grid| = 24*1280*3 = 92,160 candidates and selects on a
# validation split; the SAE offers 10,240. A 9x larger pool plus val selection can win on
# its own, and nothing in the headline run separates that from learned structure. This
# probes the SAME architecture at INITIALIZATION (`glp_rand`) through the identical
# pipeline.
#
# Runs three arms in ONE job -- glp, glp_rand, sae -- so the control is compared against a
# freshly re-derived trained number rather than a stored one. The trained arm should
# reproduce 0.8969 (and sae 0.8416); if it does not, the setup differs from the headline
# run and the control is not yet interpretable.
#
# Decision (preregistered):
#   glp_rand clearly below glp  -> §3.2 stands as a result.
#   glp_rand close to glp       -> rewrite §3.2 as a methodological caveat: the candidate
#                                  budget, not the training, is doing the work.
#
# --skip-leakage-check is required because this legacy store has no train_manifest.json;
# the eval store is unchanged from the headline run, so the fairness properties are
# whatever that run already had.
#
# Resumable (metrics/probing_partial_randinit.jsonl). Submit from the repo root:
#   sbatch scripts/launchers/submit_randinit_probing.sh [extra run_probing.py args]
#
# GLP_N_SHARDS   shards per split (default 1 = the 25% the headline and SS22 both used;
#                4 = the whole eval set, ~5.05M residues)
# GLP_SUFFIX     metrics suffix, so a full-data run does not overwrite SS22's files

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_RANDINIT_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"

record_launch "randinit_control_d24" "$CONFIG" "$@"

python scripts/run_probing.py \
  --config "$CONFIG" \
  --methods glp,glp_rand,sae \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --n-shards-per-split "${GLP_N_SHARDS:-1}" \
  --metrics-suffix "${GLP_SUFFIX:-_randinit}" \
  --skip-leakage-check \
  "$@"
