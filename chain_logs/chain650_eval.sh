#!/bin/bash
# After esm650m_1b_stream_d24 finishes: own-pool FD -> AUC probing (frozen110) ->
# continuous probing (10k proteins) -> FD vs the 100M d24's reference store.
# One acc_debug job at a time (MaxSubmitPU=1); resumable steps are resubmitted until done.
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/cluster.env
RUN=esm650m_1b_stream_d24
CK=$GLP_RUNS_ROOT/$RUN/checkpoints
EVAL=$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed
MAN=$GLP_DATA_ROOT/$RUN/act_buffer/train_manifest.json
log() { echo "[eval650] $(date '+%F %H:%M') $*"; }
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

until [[ -f $CK/glp_final.pt ]] && free; do sleep 300; done
log "training finished: $(ls -l $CK/glp_final.pt)"

if [[ ! -f $GLP_DATA_ROOT/$RUN/fd_ref_store/meta.json ]]; then
  log "building own-pool FD reference"
  source scripts/launchers/env_mn5.sh >/dev/null 2>&1
  python scripts/build_stream_fd_reference.py --max-acts 2000000 \
    --buffer $GLP_DATA_ROOT/$RUN/act_buffer --out $GLP_DATA_ROOT/$RUN/fd_ref_store 2>&1 | tail -n 3
fi

run_job "FD own-pool" "runs/${RUN}_fdown/metrics/fd_vs_steps.json" 2 \
  scripts/launchers/submit_eval_generation.sh configs/${RUN}_fdref_own.yaml 50000 \
  --ckpt $CK/glp_final.pt --scaler $CK/rep_statistics.pt
run_job "AUC probing" "runs/$RUN/metrics/probing_frozen110.json" 4 \
  scripts/launchers/submit_run_probing.sh configs/$RUN.yaml auc "" $EVAL $CK/glp_final.pt $CK/rep_statistics.pt \
  --metrics-suffix _frozen110 --train-manifest $MAN
run_job "continuous probing" "runs/$RUN/metrics/probing_continuous.json" 4 \
  --qos=acc_debug --time=02:00:00 scripts/launchers/submit_probe_continuous.sh configs/$RUN.yaml $EVAL $CK/glp_final.pt $CK/rep_statistics.pt \
  --max-proteins 10000 --train-manifest $MAN
run_job "FD vs 100M-d24 store" "runs/$RUN/metrics/fd_vs_steps.json" 2 \
  scripts/launchers/submit_eval_generation.sh configs/$RUN.yaml 50000
log "chain done"
