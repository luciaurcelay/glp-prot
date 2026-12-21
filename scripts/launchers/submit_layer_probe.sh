#!/bin/bash
#SBATCH --job-name=glp-layerprobe
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Layer-decodability diagnostic (scripts/probe_layer_decodability.py).
#
# A CHECK, NOT AN EXPERIMENT: no GLP, no steering, no generation, no folding. It trains
# sklearn logistic regressions on CPU over per-layer whole-sequence mean activations, to
# locate the layer at which each property is most linearly decodable -- the layer Huang et
# al. §3.3's own procedure would have selected -- and report how far our hooked layers
# (4/6 at 8M, 18/33 at 650M) sit from it.
#
# Why it needs a GPU at all: the 650M half is ~200-560 forward passes of ESM-2-650M. That
# is minutes on an H100 and tediously slow on CPU. The 8M half is trivial either way.
#
# Why it needs 2 h rather than minutes: the `heldin` probe set re-derives the 100+100
# sequences the steering vectors were built from, which the contrast JSONs do NOT store.
# That means one reservoir pass over the ~8.8 GB gzipped UniRef50 (a read of a file already
# on disk -- no download). Pass --probe-sets heldout to skip it entirely and probe the 40+40
# stored held-out starts instead; that path needs no UniRef50 and runs in a couple of
# minutes, with wider error bars.
#
# Usage:
#   sbatch scripts/launchers/submit_layer_probe.sh                      # both probe sets
#   sbatch scripts/launchers/submit_layer_probe.sh --probe-sets heldout # fast, no UniRef50
#   sbatch scripts/launchers/submit_layer_probe.sh --hosts ESM-2-8M     # one host
#
# Outputs (written into the repo, not into a run dir -- this is a documentation artifact,
# not a run): docs/data/layer_probe_accuracy.csv, docs/figures/layer_probe_accuracy.png
set -euo pipefail

source scripts/launchers/env_mn5.sh
record_launch "layer_probe" "$@"

echo "[layer_probe] starting $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
python scripts/probe_layer_decodability.py "$@"
echo "[layer_probe] done $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
