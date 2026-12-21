#!/bin/bash
# Drain the acc_bsccs backlog through acc_debug, ONE job at a time.
#
# Why: these eight have sat in (Priority) on acc_bsccs since 2026-11-10 and are not
# being scheduled. acc_debug schedules, but MaxSubmitPU=MaxJobsPU=1 and MaxWall=2h,
# hence the serial loop and the timelimit drop.
#
# Two different mechanisms, deliberately:
#
#  * glp-huangreg (PROMOTE): `scontrol update`, never cancel+resubmit. Their whole
#    configuration lives in environment variables captured at submission
#    (GLP_SELECTION, GLP_PROPERTY, GLP_CELLS, GLP_NU_GRID, ...) and their SubmitLine
#    carries no arguments, so the config cannot be reconstructed if the job is
#    destroyed. scontrol keeps the job record and its environment. 2h is
#    submit_huang_regime.sh's own #SBATCH --time -- the 3h they were submitted with was
#    an override -- so this restores the designed budget rather than squeezing them.
#
#  * probing (PROMOTE, then RESUBMIT until done): these ask 5-6h and will hit the 2h
#    wall. Both resume -- run_probing.py from probing_partial.jsonl, probe_continuous.py
#    from probing_continuous_partial.jsonl (both append per concept, and only --restart
#    discards) -- so a wall-clock kill costs the current concept, not the sweep. Their
#    SubmitLine IS complete (recovered with `sacct -P`, which unlike the default width
#    does not truncate), so a fresh sbatch reproduces them exactly. The loop stops on
#    the FINAL artifact, not on an attempt count, so it cannot quietly give up early
#    nor spin after the work is done.
#
# Dropping a TimeLimit cannot be undone, which is why every job here was checked to be
# resumable or already designed for 2h first.
#
#   setsid nohup bash chain_logs/promote_to_debug.sh \
#     > chain_logs/promote_$(date +%Y%m%d_%H%M%S).log 2>&1 &
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
METRICS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm8m_1b_stream_d24/metrics

PROMOTE=(48872312 48872313 48872314 48872315 48872316)

log()  { echo "[promote] $(date '+%F %H:%M') $*"; }
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }
queued() { [[ -n "$(squeue -h -j "$1" -o %i 2>/dev/null)" ]]; }
wait_gone() { while queued "$1"; do sleep 120; done
              log "job $1 ended $(sacct -j "$1" -X -n -o State,Elapsed | xargs)"; }

for J in "${PROMOTE[@]}"; do
  until free; do sleep 120; done
  if ! queued "$J"; then log "$J no longer queued -- skipping"; continue; fi
  if scontrol update jobid="$J" qos=acc_debug timelimit=02:00:00; then
    log "$J -> acc_debug, 2h"
  else
    log "$J promotion REFUSED -- left on acc_bsccs"; continue
  fi
  sleep 60
  wait_gone "$J"
done
log "huangreg backlog done; starting the probing jobs"

# (job id to promote first, final artifact, full submit line minus qos/time)
drain() {
  local J="$1" DONE="$2"; shift 2
  local -a CMD=("$@")
  for ((i=1; i<=12; i++)); do
    if [[ -f "$DONE" ]]; then log "$(basename "$DONE") exists -- complete"; return 0; fi
    until free; do sleep 120; done
    if queued "$J"; then
      scontrol update jobid="$J" qos=acc_debug timelimit=02:00:00 \
        && log "$J -> acc_debug, 2h (pass $i)" \
        || { log "$J promotion refused"; return 1; }
    else
      J=$("${CMD[@]}") || { log "resubmit failed"; return 1; }
      log "resubmitted as $J (pass $i)"
    fi
    sleep 60
    wait_gone "$J"
  done
  log "gave up after 12 passes; $DONE still missing"
  return 1
}

drain 48871413 "$METRICS/probing.json" \
  sbatch --qos=acc_debug --time=02:00:00 --parsable \
    scripts/launchers/submit_run_probing.sh configs/esm8m_1b_stream_d24.yaml auc "" \
    /gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_500m_4096/swissprot/processed \
    /gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm8m_1b_stream_d24/checkpoints/glp_final.pt \
    /gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm8m_1b_stream_d24/checkpoints/rep_statistics.pt \
    --train-manifest /gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm8m_1b_stream_d24/act_buffer/train_manifest.json

drain 48871414 "$METRICS/probing_continuous.json" \
  sbatch --qos=acc_debug --time=02:00:00 --parsable \
    scripts/launchers/submit_probe_continuous.sh configs/esm8m_1b_stream_d24.yaml \
    /gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_500m_4096/swissprot/processed \
    /gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm8m_1b_stream_d24/checkpoints/glp_final.pt \
    /gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm8m_1b_stream_d24/checkpoints/rep_statistics.pt \
    --train-manifest /gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm8m_1b_stream_d24/act_buffer/train_manifest.json

log "all done"
