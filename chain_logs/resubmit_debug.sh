#!/bin/bash
# Drain the stalled 2026-11-10 backlog through acc_debug by RESUBMITTING it, one job at
# a time.
#
# Why resubmit and not promote. The first attempt used `scontrol update jobid=... qos=
# acc_debug timelimit=02:00:00` on the pending jobs. That is wrong on this cluster and
# the failure is silent: the QOS change takes effect for the *limits* applied to the job
# but the multifactor plugin does not recompute the job's stored QOS priority factor.
# Measured, 2026-11-13: promoted 48872311 sat at priority 13449 -- byte-identical to its
# still-bsccs sibling 48872312 -- for 2.5 h, while every job submitted natively to
# acc_debug on 11-12/13 got 106000-112000 and started within 5-20 min. With
# PriorityWeightQOS=1000000 the QOS factor IS ~100k of those ~110k, so a promoted job is
# in acc_debug by name and competing with bsccs priority. It never runs.
# => A QOS change after submit is cosmetic here. Resubmit.
#
# Why the configs are inline below. The six glp-huangreg jobs carried their entire
# configuration in environment variables (submit_huang_regime.sh reads GLP_STEER_CONFIG /
# GLP_TRAINED_RUN / GLP_PROPERTY / GLP_SELECTION / GLP_NAME_TAG), and sbatch records
# none of that -- their SubmitLine is the bare script path. The mapping below was
# recovered from the 2026-11-10 session transcript, which echoed job id -> (property,
# selection) at submit time. Do not "simplify" these into a loop over a different order:
# the ids in the comments are the provenance link to §-whatever writes these cells up.
#
# Why one job at a time. acc_debug is MaxSubmitPU=1 AND MaxJobsPU=1, counting pending
# plus running, so no --dependency chain and no self-submitting job can queue this.
# Something outside the scheduler has to hold the list -- this script, on the login node,
# where it only sleeps and submits (every GPU second is inside the submitted jobs, so the
# login-node CPU-time ulimit is not a concern).
#
# Time budget. submit_huang_regime.sh's own header costs one selection's 9 cells at ~55
# min (84 round-units + model load), so its `#SBATCH --time=02:00:00` is the designed
# budget and the 03:00:00 those six were submitted with was the override, not the plan.
# run_steering does NOT resume, so a cell killed at the wall is lost -- but at ~55 min
# against a 2 h cap there is ~2x headroom.
#
# The two probing jobs asked for 6 h and 5 h, which no acc_debug job can have. They are
# driven differently: resubmit the SAME line until the final artifact appears, because
# both resume per concept from a partial jsonl (run_probing.py:284 probing_partial.jsonl,
# probe_continuous.py:206 probing_continuous_partial.jsonl -- both append, only --restart
# clears them). A wall-clock kill costs the concept in flight, not the sweep. The loop's
# stop condition is the artifact, not a pass count; MAX_PASSES is a runaway guard only.
#
# Usage, from the repo root (normally backgrounded with setsid nohup):
#   chain_logs/resubmit_debug.sh
# Stop it by killing it; nothing is lost beyond an in-flight job's current cell/concept.

set -uo pipefail
cd /gpfs/home/bsc/bsc070332/projects/glp-prot

POLL="${POLL:-60}"
MAX_PASSES="${MAX_PASSES:-8}"
R=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
METRICS="$R/esm8m_1b_stream_d24/metrics"
EVAL=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_500m_4096/swissprot/processed
CKPT="$R/esm8m_1b_stream_d24/checkpoints/glp_final.pt"
STATS="$R/esm8m_1b_stream_d24/checkpoints/rep_statistics.pt"
MANIFEST=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm8m_1b_stream_d24/act_buffer/train_manifest.json

log() { echo "[$(date +%H:%M:%S)] $*"; }

# The constraint is per-QOS, so wait on acc_debug only -- a job of mine elsewhere is not
# in the way, and a debug job I launched by hand correctly blocks this.
wait_for_debug_slot() {
  while [ "$(squeue -u "$USER" -h -q acc_debug -o %i 2>/dev/null | grep -c .)" -gt 0 ]; do
    sleep "$POLL"
  done
}

wait_for_job() {
  while squeue -u "$USER" -h -j "$1" -o %i 2>/dev/null | grep -q .; do
    sleep "$POLL"
  done
}

# submit_one <label> <env-assignments...> -- <sbatch args...>
run_huangreg() {
  local label="$1" prop="$2" sel="$3" j
  wait_for_debug_slot
  j="$(GLP_STEER_CONFIG=configs/esm8m_1b_stream_d24.yaml \
       GLP_TRAINED_RUN="$R/esm8m_1b_stream_d24" \
       GLP_PROPERTY="$prop" GLP_SELECTION="$sel" GLP_NAME_TAG=_8m1b \
       sbatch --qos=acc_debug --time=02:00:00 --parsable \
         scripts/launchers/submit_huang_regime.sh 2>&1)"
  if ! [[ "$j" =~ ^[0-9]+$ ]]; then
    log "SUBMIT FAILED $label: $j"
    return 1
  fi
  log "$label -> job $j"
  wait_for_job "$j"
  log "$label done (job $j left the queue)"
}

# drain_until <label> <stop-artifact> -- <sbatch argv...>
drain_until() {
  local label="$1" stop="$2"; shift 3   # shift past the literal --
  local pass=0 j
  while [ ! -f "$stop" ]; do
    pass=$((pass + 1))
    if [ "$pass" -gt "$MAX_PASSES" ]; then
      log "$label: GIVING UP after $MAX_PASSES passes, $stop still missing"
      return 1
    fi
    wait_for_debug_slot
    j="$("$@" 2>&1)"
    if ! [[ "$j" =~ ^[0-9]+$ ]]; then
      log "SUBMIT FAILED $label pass $pass: $j"
      return 1
    fi
    log "$label pass $pass -> job $j"
    wait_for_job "$j"
  done
  log "$label complete: $stop exists"
}

log "=== resubmitting the 11-10 backlog into acc_debug, serially"

# Six cells of the GPS-0 x Huang-regime grid on the 1B-activation 8M checkpoint.
# Order is the original submit order, so the ids line up with the recovered mapping.
run_huangreg "gravy/off_manifold       (was 48872311)" gravy       off_manifold
run_huangreg "gravy/random            (was 48872312)" gravy       random
run_huangreg "charge/off_manifold     (was 48872313)" charge      off_manifold
run_huangreg "charge/random           (was 48872314)" charge      random
run_huangreg "instability/off_manifold (was 48872315)" instability off_manifold
run_huangreg "instability/random      (was 48872316)" instability random

log "=== huangreg grid drained; moving to probing"

drain_until "probing_auc (was 48871413)" "$METRICS/probing.json" -- \
  sbatch --qos=acc_debug --time=02:00:00 --parsable \
    scripts/launchers/submit_run_probing.sh configs/esm8m_1b_stream_d24.yaml auc "" \
    "$EVAL" "$CKPT" "$STATS" --train-manifest "$MANIFEST"

drain_until "probing_continuous (was 48871414)" "$METRICS/probing_continuous.json" -- \
  sbatch --qos=acc_debug --time=02:00:00 --parsable \
    scripts/launchers/submit_probe_continuous.sh configs/esm8m_1b_stream_d24.yaml \
    "$EVAL" "$CKPT" "$STATS" --train-manifest "$MANIFEST"

log "=== all done"
