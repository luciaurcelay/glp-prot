#!/bin/bash
# Submit the maxex smoke as soon as acc_debug's MaxSubmitPU=1 slot frees up.
# Cancelled jobs stay counted against the limit until the controller purges them
# (MinJobAge), so sbatch rejects for a while after a scancel even though squeue looks
# empty. Retries for up to an hour rather than guessing the delay.
set -uo pipefail
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
for i in $(seq 1 60); do
  out="$(MAX_UNITS=5 DRAWS=1 sbatch --parsable scripts/launchers/submit_autointerp_maxex.sh 2>&1)"
  if [[ "$out" =~ ^[0-9]+$ ]]; then
    echo "[$(date +%H:%M:%S)] submitted job $out after $i attempt(s)"
    exit 0
  fi
  echo "[$(date +%H:%M:%S)] attempt $i: $(echo "$out" | head -n 1)"
  sleep 60
done
echo "[$(date +%H:%M:%S)] GAVE UP after 60 attempts"
exit 1
