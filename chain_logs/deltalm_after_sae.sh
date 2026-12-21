#!/bin/bash
# 2026-11-23: submit the Delta LM Loss job once the SAE Table 5 job (49334980) leaves acc_debug.
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
LOG=chain_logs/deltalm_after_sae_$(date +%Y%m%d_%H%M%S).log
until [[ "$(sacct -j 49334980 -X -n -o State | head -n1 | tr -d ' ')" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL) ]]; do sleep 60; done
echo "[$(date +%H:%M:%S)] 49334980 done" >> "$LOG"
until out=$(sbatch scripts/launchers/submit_delta_lm.sh 2>&1); [[ "$out" =~ Submitted ]]; do echo "[$(date +%H:%M:%S)] $out" >> "$LOG"; sleep 120; done
echo "[$(date +%H:%M:%S)] $out" >> "$LOG"
