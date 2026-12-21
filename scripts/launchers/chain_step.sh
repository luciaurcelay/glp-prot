#!/bin/bash
#SBATCH --job-name=glp-chain
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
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
#   sbatch scripts/launchers/chain_step.sh <failed-stage-index>
#
# Each stage must fit acc_debug's 2h cap on its own; that is what the reduced N values in
# chain_manifold_experiments.sh buy.
#
# Not normally submitted by hand — chain_manifold_experiments.sh starts the chain.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

STEP="${1:?stage index required}"
DRIVER=scripts/launchers/chain_manifold_experiments.sh
# `tail -n1` on purpose: the driver sources env_mn5.sh, whose banner once landed on
# stdout and made this arithmetic fail ("operand expected") AFTER the stage's own work had
# already succeeded. The driver now sends that to stderr; this is the second line of
# defence, because the failure mode is a chain that silently stops.
N_STAGES="$(bash "$DRIVER" --count | tail -n1)"
case "$N_STAGES" in
  ''|*[!0-9]*) echo "[chain] driver --count did not return a number: '$N_STAGES'" >&2; exit 1 ;;
esac

echo "[chain] ===== stage $STEP/$((N_STAGES - 1)) starting (job ${SLURM_JOB_ID:-?}) ====="

# Each stage gets its OWN log, for two reasons. (a) The stage scripts were written to BE
# the job: each sources env_mn5.sh, which installs an EXIT trap that moves
# `$SLURM_JOB_NAME-$SLURM_JOB_ID.{out,err}` into the run's launches/ dir. Run inline, that
# trap relocates THIS chain job's own log while the chain is still writing to it, which is
# how stage 2 ended up with its work done and no trace of what happened after. (b) A
# per-stage file means a failure is attributable to a stage without reading one interleaved
# log. (c) `set -e` is lifted around the call so the status is REPORTED rather than
# aborting the script silently -- the previous version made a non-zero exit indistinguishable
# from a crash in the chain logic itself.
STAGE_LOG="${GLP_RUNS_ROOT:-.}/chain_logs/stage${STEP}-${SLURM_JOB_ID:-local}.log"
mkdir -p "$(dirname "$STAGE_LOG")"
echo "[chain] stage log -> $STAGE_LOG"

# A pipeline, not process substitution: the shell does not wait for a `>(tee …)` process,
# so the tail of the log -- the part that says how the stage died -- can be truncated at
# exit, which is the exact failure this logging exists to fix. `pipefail` is still set, so
# `$?` after the pipeline is the stage's own status and not tee's.
set +e
bash "$DRIVER" --exec "$STEP" 2>&1 | tee -a "$STAGE_LOG"
rc=$?
set -e

echo "[chain] ===== stage $STEP finished rc=$rc ====="
if [ "$rc" -ne 0 ]; then
  echo "[chain] stage $STEP FAILED (rc=$rc); queueing nothing. Inspect $STAGE_LOG, then" >&2
  echo "[chain] resume with: sbatch scripts/launchers/chain_step.sh $STEP" >&2
  exit "$rc"
fi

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
