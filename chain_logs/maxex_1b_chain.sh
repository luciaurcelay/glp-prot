#!/bin/bash
# Luo et al. Table 5 (autointerp_max_examples.py) on the two 24-block / 1B-activation GLPs,
# plus the SAE arm at each host. Serial: acc_debug allows one job at a time.
# 650M SAE winners are identical across the 100M and 1B probing files (110/110), so the
# already-queued job WAIT_FIRST covers the 650M SAE arm for both.
# 2026-11-23. Log: chain_logs/maxex_1b_<ts>.log
set -uo pipefail
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/env_mn5.sh >/dev/null 2>&1
LOG=chain_logs/maxex_1b_$(date +%Y%m%d_%H%M%S).log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
R=$GLP_RUNS_ROOT
D=$GLP_DATA_ROOT
WAIT_FIRST=${WAIT_FIRST:-49334980}

wait_job() {   # block until a job reaches a terminal state; echo it
  local s
  while :; do
    s=$(sacct -j "$1" -X -n -o State 2>/dev/null | head -n1 | tr -d ' ')
    [[ "$s" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL|PREEMPTED) ]] && { echo "$s"; return; }
    sleep 60
  done
}

submit() {     # retry sbatch while the per-user submit limit is hit
  local out
  while :; do
    out=$(sbatch "$@" 2>&1)
    if [[ "$out" =~ Submitted\ batch\ job\ ([0-9]+) ]]; then echo "${BASH_REMATCH[1]}"; return; fi
    log "  sbatch refused: $out -- retry in 2 min"; sleep 120
  done
}

run_until() {  # name artifact max_tries -- sbatch args...
  local name=$1 art=$2 tries=$3; shift 4
  for t in $(seq 1 "$tries"); do
    [[ -e "$art" ]] && { log "$name: artifact present"; return 0; }
    local j; j=$(submit "$@"); log "$name: job $j (try $t)"
    local s; s=$(wait_job "$j"); log "$name: job $j -> $s"
  done
  [[ -e "$art" ]] && return 0
  log "$name: FAILED after $tries tries"; return 1
}

log "=== waiting for 650M SAE maxex $WAIT_FIRST"
log "650M SAE: $(wait_job "$WAIT_FIRST")"

run_until "650M-1B GLP maxex" docs/autointerp/650m1b_frozen110_full/max_examples.json 2 -- \
  scripts/launchers/submit_autointerp_maxex.sh configs/esm650m_1b_stream_d24.yaml \
  "$D/esm650m_pilot_l18/swissprot/processed" \
  "$R/esm650m_1b_stream_d24/metrics/probing_partial_frozen110.jsonl" \
  docs/autointerp/650m1b_frozen110_full

E8=$D/uniref50_500m_4096/swissprot/processed
run_until "8M-1B probing" "$R/esm8m_1b_stream_d24/metrics/probing_frozen110.json" 5 -- \
  scripts/launchers/submit_run_probing.sh configs/esm8m_1b_stream_d24.yaml auc "" "$E8" \
  "$R/esm8m_1b_stream_d24/checkpoints/glp_final.pt" \
  "$R/esm8m_1b_stream_d24/checkpoints/rep_statistics.pt" \
  --metrics-suffix _frozen110 \
  --train-manifest "$D/esm8m_1b_stream_d24/act_buffer/train_manifest.json" || exit 1

P8=$R/esm8m_1b_stream_d24/metrics/probing_partial_frozen110.jsonl
run_until "8M-1B GLP maxex" docs/autointerp/8m1b_frozen110_full/max_examples.json 2 -- \
  scripts/launchers/submit_autointerp_maxex.sh configs/esm8m_1b_stream_d24.yaml "$E8" "$P8" \
  docs/autointerp/8m1b_frozen110_full

run_until "8M SAE maxex" docs/autointerp/8m_sae_frozen110_full/max_examples.json 2 -- \
  scripts/launchers/submit_autointerp_maxex.sh configs/esm8m_1b_stream_d24.yaml "$E8" "$P8" \
  docs/autointerp/8m_sae_frozen110_full --arm sae

log "=== all done"
