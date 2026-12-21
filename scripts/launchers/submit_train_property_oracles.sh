#!/bin/bash
#SBATCH --job-name=glp-prop-oracles
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Train the two learned property oracles (Zhang et al. arXiv:2608.18597 App. A recipe):
# frozen ESM-2 650M mean-pooled features + an MLP head, on DeepSol (binary solubility)
# and FLIP/meltome median Tm (thermostability regression).
#
# Why these exist: the registry's `solubility` and `thermostability` scores are
# compositional one-liners, so steering a compositional axis and scoring it with the same
# formula is circular -- and the measured-data benchmark (docs/steering_history.md §20)
# showed the solubility proxy is indistinguishable from len(seq). These oracles read a
# learned representation instead, so they are an independent readout.
#
# NOT a referee of success on their own. The paper's headline is that a collapsed
# glycine homopolymer scores 0.99 on the solubility oracle while pLDDT falls to 0.35.
# Always report an oracle score next to pLDDT/pTM, the degeneracy gate, and a typicality
# statistic.
#
# Cost: ~100k sequences through 650M (one forward pass each, no grad) dominates; the heads
# train in seconds. Features are cached to <out>/features/*.npy, so a re-run that only
# changes the head is nearly free.
#
# Prerequisites:
#   scripts/fetch_property_benchmarks.sh     (login node -- compute nodes are offline)
#   ESM-2 650M in the HF cache               (already present; prefetch_weights.sh otherwise)
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_train_property_oracles.sh
#   sbatch scripts/launchers/submit_train_property_oracles.sh --layer 17
#   sbatch scripts/launchers/submit_train_property_oracles.sh --tasks solubility

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

OUT_DIR="${GLP_ORACLE_OUT:-runs/property_oracles}"
python scripts/train_property_oracles.py --out-dir "$OUT_DIR" "$@"
