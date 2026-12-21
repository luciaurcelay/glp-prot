#!/bin/bash
#SBATCH --job-name=glp-bench-stream
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Throughput benchmark before a long streamed run (scripts/bench_stream.py): producer
# acts/s, trainer s/step on 1 GPU and under DDP on 2 and 4 GPUs (global batch fixed),
# and the real topology (1 producer + 2-GPU DDP trainer running concurrently).
#   sbatch scripts/launchers/submit_bench_stream.sh configs/esm650m_1b_stream_d24.yaml
# Results: $GLP_RUNS_ROOT/bench_stream/<config-stem>_<jobid>.jsonl

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:?usage: submit_bench_stream.sh <config>}"
OUT_DIR="$GLP_RUNS_ROOT/bench_stream"; mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/$(basename "$CONFIG" .yaml)_${SLURM_JOB_ID:-manual}.jsonl"
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
echo "[bench] gpus=${GPUS[*]} out=$OUT"
B="python scripts/bench_stream.py"
TR="python -m torch.distributed.run --standalone"

# 1. each half alone
CUDA_VISIBLE_DEVICES=${GPUS[0]} $B producer --config "$CONFIG" --out "$OUT" --label alone --seconds 150
CUDA_VISIBLE_DEVICES=${GPUS[0]} $B train --config "$CONFIG" --out "$OUT" --label alone
# 2. DDP scaling, global batch unchanged
CUDA_VISIBLE_DEVICES=${GPUS[0]},${GPUS[1]} $TR --nproc_per_node 2 scripts/bench_stream.py train --config "$CONFIG" --out "$OUT" --label ddp
(( ${#GPUS[@]} >= 4 )) && CUDA_VISIBLE_DEVICES=${GPUS[0]},${GPUS[1]},${GPUS[2]},${GPUS[3]} \
  $TR --nproc_per_node 4 scripts/bench_stream.py train --config "$CONFIG" --out "$OUT" --label ddp
# 3. the candidate topology, concurrently: producer on GPU0, 2-GPU DDP on GPU1-2
CUDA_VISIBLE_DEVICES=${GPUS[0]} $B producer --config "$CONFIG" --out "$OUT" --label concurrent \
  --embed-batch-sizes 64 --seconds 240 &
P=$!
sleep 30   # let the producer get past model load
CUDA_VISIBLE_DEVICES=${GPUS[1]},${GPUS[2]} $TR --nproc_per_node 2 scripts/bench_stream.py train \
  --config "$CONFIG" --out "$OUT" --label concurrent --seconds 150
wait $P
echo "[bench] done -> $OUT"
cat "$OUT"
