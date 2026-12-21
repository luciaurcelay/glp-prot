#!/bin/bash
# Resubmit submit_train_stream.sh, one job at a time, until the run has a final model.
# acc_debug allows a single queued job, so a --dependency chain cannot be used. Run on a
# login node inside tmux:  bash scripts/launchers/drain_train_stream.sh <config>
# Stops rather than retries if a job fails, or after three jobs with no new checkpoint.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/launchers/cluster.env

CONFIG="${1:?usage: drain_train_stream.sh <config>}"
RUN="$(basename "$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")")"
CKPT_DIR="$GLP_RUNS_ROOT/$RUN/checkpoints"
stalled=0; last=""

while [[ ! -f "$CKPT_DIR/glp_final.pt" ]]; do
  while [[ -n "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; do sleep 60; done
  JOB="$(sbatch --parsable scripts/launchers/submit_train_stream.sh "$CONFIG")" || exit 1
  echo "[drain] $(date +%H:%M) submitted $JOB for $RUN"
  while [[ -n "$(squeue -h -j "$JOB" -o %i 2>/dev/null)" ]]; do sleep 60; done
  STATE="$(sacct -j "$JOB" -X -n -o State | tr -d ' ')"
  # Checkpoint progress, not Slurm's state, is the authority on whether the chain is
  # advancing: submit_train_stream.sh has reported exit 1 on jobs that completed their
  # work correctly (cause unresolved), and hard-stopping on that would strand the run
  # after its first job. A genuinely broken job still stops the chain via `stalled`.
  now="$(stat -c %Y "$CKPT_DIR/glp_ckpt.pt" 2>/dev/null)"
  if [[ "$now" == "$last" ]]; then stalled=$((stalled + 1)); else stalled=0; fi
  last="$now"
  [[ "$STATE" == COMPLETED* ]] || echo "[drain] WARNING: $JOB ended $STATE (checkpoint stall count: $stalled)"
  (( stalled < 3 )) || { echo "[drain] no checkpoint progress in 3 jobs; stopping"; exit 1; }
done
echo "[drain] $RUN finished"
