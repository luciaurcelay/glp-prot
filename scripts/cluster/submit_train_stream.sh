#!/bin/bash
#SBATCH --job-name=glp-stream
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Producer-consumer GLP training (`data.store_mode: stream`): producer on one GPU, trainer
# on the other. Every job resumes where the last stopped, so a long run is a sequence of
# these (see drain_train_stream.sh).
#   sbatch scripts/cluster/submit_train_stream.sh configs/esm8m_1b_stream_d24.yaml

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${1:?usage: submit_train_stream.sh <config>}"
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
record_launch "$(basename "$OUT_DIR")" "$@"

# Trace every command to GPFS. Slurm's own .out/.err proved unreliable for diagnosing
# this wrapper's exit status (two runs finished their work yet reported exit 1 with the
# shell's final echo missing from the log), so the trace must not share that channel.
TRACE_DIR="$GLP_RUNS_ROOT/$(basename "$OUT_DIR")/launches/${SLURM_JOB_ID:-manual}"
if mkdir -p "$TRACE_DIR" 2>/dev/null; then
  exec 3>"$TRACE_DIR/stream_trace.log"
  export BASH_XTRACEFD=3
  export PS4='+ [${BASH_SOURCE##*/}:${LINENO}] '
  set -x
fi

EVAL_TSV="$GLP_DATA_ROOT/swissprot/swissprot_annotated_eval_20000.tsv"
[[ -f "$EVAL_TSV" ]] || { echo "[stream] missing eval TSV $EVAL_TSV" >&2; exit 1; }

# A finished run must be a no-op, so a dependency chain submitted up front can have
# spare jobs at the end: once glp_final.pt exists the periodic checkpoint is gone, so
# a further job would restart at step 0 and then die on shards the buffer has dropped.
if [[ -f "$GLP_RUNS_ROOT/$(basename "$OUT_DIR")/checkpoints/glp_final.pt" ]]; then
  echo "[stream] $(basename "$OUT_DIR") already has glp_final.pt; nothing to do"
  exit 0
fi

IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
# GPU 0 = producer; the next N_TRAIN GPUs = data-parallel trainer (global batch unchanged,
# so the checkpoint resumes under any N_TRAIN that divides train.batch_size).
N_TRAIN="${GLP_TRAIN_GPUS:-2}"
(( ${#GPUS[@]} >= N_TRAIN + 1 )) || { echo "[stream] need $((N_TRAIN + 1)) GPUs, got $CUDA_VISIBLE_DEVICES" >&2; exit 1; }
TRAIN_GPUS="$(IFS=,; echo "${GPUS[*]:1:$N_TRAIN}")"

# Stop the trainer early enough to write a large checkpoint before the wall-clock kill.
REMAINING="$(squeue -h -j "$SLURM_JOB_ID" -o %L)"
WALL_SEC="$(python - "$REMAINING" <<'PY'
import sys
s = sys.argv[1]
days, s = s.split("-") if "-" in s else ("0", s)
parts = [int(x) for x in s.split(":")]
while len(parts) < 3:
    parts.insert(0, 0)
print(int(days) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])
PY
)"
STOP_AFTER=$(( WALL_SEC - 420 ))
echo "[stream] gpus=${GPUS[*]} producer=${GPUS[0]} trainers=$TRAIN_GPUS wall=${WALL_SEC}s stop_after=${STOP_AFTER}s"

CUDA_VISIBLE_DEVICES="${GPUS[0]}" python scripts/produce_activations.py \
  --config "$CONFIG" --exclude-from "$EVAL_TSV" &
PROD=$!
if (( N_TRAIN > 1 )); then
  CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python -m torch.distributed.run --standalone \
    --nproc_per_node "$N_TRAIN" scripts/train_glp.py \
    --config "$CONFIG" --stop-after-seconds "$STOP_AFTER" &
else
  CUDA_VISIBLE_DEVICES="${GPUS[1]}" python scripts/train_glp.py \
    --config "$CONFIG" --stop-after-seconds "$STOP_AFTER" &
fi
TRAIN=$!

# No EXIT trap here on purpose. record_launch already owns it (it relocates Slurm's
# .out/.err), every other launcher leaves that alone, and the two variants tried here
# both ended with the job reporting exit 1 after finishing its work, with the xtrace
# stopping inside the trap. Slurm tears down the job step's process group anyway, so
# the leftover producer is killed explicitly below instead.

# A dead producer would leave the trainer idling on an empty buffer until the deadline.
TRC=""
while :; do
  if ! kill -0 "$TRAIN" 2>/dev/null; then
    wait "$TRAIN"; TRC=$?
    break
  fi
  if [[ -n "$PROD" ]] && ! kill -0 "$PROD" 2>/dev/null; then
    wait "$PROD"; PRC=$?
    PROD=""
    echo "[stream] producer exited $PRC"
    if (( PRC != 0 )); then
      echo "[stream] producer failed; stopping trainer" >&2
      kill "$TRAIN" 2>/dev/null
      wait "$TRAIN" 2>/dev/null
      exit "$PRC"
    fi
  fi
  sleep 15
done
if [[ -n "$PROD" ]]; then
  kill "$PROD" 2>/dev/null
  wait "$PROD" 2>/dev/null
  PROD=""
fi
echo "[stream] trainer exited $TRC"
# Durable record of what this script MEANT to exit with: if Slurm still reports a
# different code, the cause is outside the script rather than in its own control flow.
echo "$TRC" > "$TRACE_DIR/exit_code.txt" 2>/dev/null || true
exit "$TRC"
