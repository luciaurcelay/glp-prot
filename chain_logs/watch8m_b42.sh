#!/bin/bash
# Follow-up watcher for the b42 cell, replacing chain8m_fd100m_b42.sh's second step.
#
# Why it exists: that step submitted submit_train_eval_generation.sh, which runs
# train_glp.py and then eval_generation.py in ONE acc_debug job. train_glp.py deletes
# glp_ckpt.pt as soon as it writes glp_final.pt, so a timeout during the EVAL half leaves
# nothing to resume from and the next attempt retrains all ~80 min from scratch — and
# would then time out at the same place. b42 is estimated at ~100 min against a 120 min
# wall, so that is a live risk, not a theoretical one.
#
# This watcher instead keys each phase on its own artifact:
#   - glp_final.pt missing  -> train only  (submit_train_glp.sh, resumes from glp_ckpt.pt)
#   - fd_vs_steps.json missing -> eval only (submit_eval_generation.sh)
# so neither phase can cost the other's work.
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/cluster.env
CFG=configs/esm8m_100m_4096_b42.yaml
RUN=uniref50_100m_4096_b42
CK=$GLP_RUNS_ROOT/$RUN/checkpoints
MET=$GLP_RUNS_ROOT/$RUN/metrics
log() { echo "[b42] $(date '+%F %H:%M') $*"; }
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }

# Let the in-flight train+eval job (48957311) finish on its own first.
while [[ -n "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; do sleep 60; done
log "debug queue clear; final=$([[ -f $CK/glp_final.pt ]] && echo yes || echo no) " \
    "fd=$([[ -f $MET/fd_vs_steps.json ]] && echo yes || echo no)"

for ((i=1; i<=6; i++)); do
  [[ -f $MET/fd_vs_steps.json ]] && { log "b42 complete"; exit 0; }
  until free; do sleep 60; done
  if [[ ! -f $CK/glp_final.pt ]]; then
    J=$(sbatch --parsable --qos=acc_debug --time=02:00:00 \
        scripts/launchers/submit_train_glp.sh $CFG) || { log "train sbatch failed"; exit 1; }
    log "train try $i: job $J"
  else
    J=$(sbatch --parsable scripts/launchers/submit_eval_generation.sh $CFG 50000) \
      || { log "eval sbatch failed"; exit 1; }
    log "eval try $i: job $J"
  fi
  while [[ -n "$(squeue -h -j "$J" -o %i 2>/dev/null)" ]]; do sleep 60; done
  log "job $J ended $(sacct -j "$J" -X -n -o State,Elapsed | xargs)"
done
log "gave up after 6 attempts"
