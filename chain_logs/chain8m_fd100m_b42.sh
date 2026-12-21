#!/bin/bash
# Two acc_debug jobs, run one after the other (MaxSubmitPU=1 rejects a second):
#   1. FD of the 8M 1B model against the 100M run's store -> puts both 8M points of
#      docs/figures/fd_budget_8m_650m.png on ONE reference, so the 100M-vs-1B comparison
#      needs no floor normalisation (the 8M floors disagree with the pool variances; see
#      configs/esm8m_1b_stream_d24_fdref100m.yaml). ~10 min at d=320.
#   2. Train + eval the 42-block cell of the 8M depth scan on the 100M store. 139M params
#      vs b24's 80M, so ~90 min against acc_debug's 2h wall; resubmitted on a timeout,
#      where train_glp.py auto-resumes from its checkpoint.
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/cluster.env
CK=$GLP_RUNS_ROOT/esm8m_1b_stream_d24/checkpoints
log() { echo "[8m-chain] $(date '+%F %H:%M') $*"; }
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }
run_job() {  # run_job <label> <done-file or ""> <max tries> sbatch-args...
  local label=$1 done=$2 tries=$3; shift 3
  for ((i=1; i<=tries; i++)); do
    [[ -n "$done" && -f "$done" ]] && { log "$label already done"; return 0; }
    until free; do sleep 60; done
    J=$(sbatch --parsable "$@") || { log "$label sbatch failed"; return 1; }
    log "$label try $i: job $J"
    while [[ -n "$(squeue -h -j "$J" -o %i 2>/dev/null)" ]]; do sleep 60; done
    log "$label job $J ended $(sacct -j "$J" -X -n -o State,Elapsed | xargs)"
    [[ -z "$done" ]] && return 0
  done
  [[ -f "$done" ]] || { log "$label NOT done after $tries tries"; return 1; }
}

run_job "FD 1B vs 100M store" "runs/esm8m_1b_stream_d24_fd100m/metrics/fd_vs_steps.json" 2 \
  --time=00:30:00 scripts/launchers/submit_eval_generation.sh \
  configs/esm8m_1b_stream_d24_fdref100m.yaml 50000 \
  --ckpt $CK/glp_final.pt --scaler $CK/rep_statistics.pt

run_job "b42 train+eval" "runs/uniref50_100m_4096_b42/metrics/fd_vs_steps.json" 4 \
  scripts/launchers/submit_train_eval_generation.sh configs/esm8m_100m_4096_b42.yaml 50000

log "chain done"
