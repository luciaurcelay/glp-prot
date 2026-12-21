#!/bin/bash
# Depth-scan cell b48 (ESM-2-8M, 100M acts, 48 blocks, 158.8M params), on acc_debug.
#
# Same two-phase structure as watch8m_b42.sh, and for the same reason: running train and
# eval in ONE acc_debug job is unsafe, because train_glp.py deletes glp_ckpt.pt as soon as
# it writes glp_final.pt, so a timeout in the EVAL half leaves nothing to resume from and
# the next attempt retrains ~72 min from scratch only to time out in the same place.
# Each phase is keyed on its own artifact instead:
#   - glp_final.pt missing     -> train only (submit_train_glp.sh, resumes from glp_ckpt.pt)
#   - fd_vs_steps.json missing -> eval only  (submit_eval_generation.sh)
# acc_debug is MaxSubmitPU=1, so the loop waits for the queue to clear before each submit.
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/cluster.env
CFG=configs/esm8m_100m_4096_b48.yaml
RUN=uniref50_100m_4096_b48
CK=$GLP_RUNS_ROOT/$RUN/checkpoints
MET=$GLP_RUNS_ROOT/$RUN/metrics
log() { echo "[b48] $(date '+%F %H:%M') $*"; }
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }

until free; do sleep 60; done
log "debug queue clear; starting"

for ((i=1; i<=6; i++)); do
  [[ -f $MET/fd_vs_steps.json ]] && { log "b48 complete"; exit 0; }
  until free; do sleep 60; done
  if [[ ! -f $CK/glp_final.pt ]]; then
    J=$(sbatch --parsable --qos=acc_debug --time=02:00:00 \
        scripts/launchers/submit_train_glp.sh $CFG) || { log "train sbatch failed"; exit 1; }
    log "train try $i: job $J"
  else
    J=$(sbatch --parsable --qos=acc_debug --time=02:00:00 \
        scripts/launchers/submit_eval_generation.sh $CFG 50000) \
      || { log "eval sbatch failed"; exit 1; }
    log "eval try $i: job $J"
  fi
  while [[ -n "$(squeue -h -j "$J" -o %i 2>/dev/null)" ]]; do sleep 60; done
  log "job $J ended $(sacct -j "$J" -X -n -o State,Elapsed | xargs)"
done
log "gave up after 6 attempts"
