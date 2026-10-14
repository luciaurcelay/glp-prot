#!/bin/bash
#SBATCH --job-name=glp-chain
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# One stage of the on-manifold chain, which submits the NEXT stage on success.
#
# Why self-submission rather than --dependency=afterok: acc_debug enforces
# QOSMaxSubmitJobPerUserLimit, i.e. a limit on jobs SUBMITTED, not just running — so the
# second job of a dependency chain is rejected at submit time and a chain cannot be
# queued up front at all (measured: sbatch refused stage 1 with
# "QOSMaxSubmitJobPerUserLimit" while stage 0 was still the only job). A running job does
# not occupy the submit slot, so each stage queues its successor just before it exits.
#
# Failure semantics match afterok: `set -e` aborts before the next sbatch, so a failed
# stage stops the whole chain. Resume with:
#   sbatch scripts/cluster/chain_step.sh <failed-stage-index>
#
# Each stage must fit acc_debug's 2h cap on its own; that is what the reduced N values in
# chain_manifold_experiments.sh buy.
#
# Not normally submitted by hand — chain_manifold_experiments.sh starts the chain.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

STEP="${1:?stage index required}"
DRIVER=scripts/cluster/chain_manifold_experiments.sh
# `tail -n1` on purpose: the driver sources env_mn5.sh, whose banner once landed on
# stdout and made this arithmetic fail ("operand expected") AFTER the stage's own work had
# already succeeded. The driver now sends that to stderr; this is the second line of
# defence, because the failure mode is a chain that silently stops.
N_STAGES="$(bash "$DRIVER" --count | tail -n1)"
case "$N_STAGES" in
  ''|*[!0-9]*) echo "[chain] driver --count did not return a number: '$N_STAGES'" >&2; exit 1 ;;
esac

echo "[chain] ===== stage $STEP/$((N_STAGES - 1)) starting (job ${SLURM_JOB_ID:-?}) ====="
bash "$DRIVER" --exec "$STEP"
echo "[chain] ===== stage $STEP finished ====="

NEXT=$((STEP + 1))
if [ "$NEXT" -lt "$N_STAGES" ]; then
  # Submitted from inside the running job, so the submit slot this job no longer holds is
  # free. Deliberately the last thing that happens: anything that fails above must stop
  # the chain rather than hand it on.
  jid="$(sbatch --parsable "$0" "$NEXT")"
  echo "[chain] queued stage $NEXT as job ${jid%%;*}"
else
  echo "[chain] chain complete ($N_STAGES stages)."
fi
