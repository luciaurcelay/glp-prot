#!/bin/bash
export GLP_DATA_ROOT=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
export GLP_RUNS_ROOT=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
# Submit the maxex smoke as soon as acc_debug's MaxSubmitPU=1 slot frees, wait for it,
# then print enough of the output to judge whether the table is right.
#
# Why a retry loop: the eight stale jobs were cancelled but stay counted against
# MaxSubmitPU until the controller purges them (MinJobAge), so sbatch rejects for some
# minutes after the scancel even though squeue is already empty. Retrying beats
# guessing the delay.
#
# Smoke only (5 units, 1 draw). The full 101-unit / 3-draw run is NOT launched from
# here on purpose: if the smoke's table is wrong, three draws over 101 units is 40 min
# of GPU spent on a format nobody has read yet.
set -uo pipefail
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
OUT=docs/autointerp/650m_frozen110_smoke

J=""
for i in $(seq 1 40); do
  out="$(MAX_UNITS=5 DRAWS=1 sbatch --parsable scripts/launchers/submit_autointerp_maxex.sh \
         configs/esm650m_100m_4096_d24.yaml \
         "$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed" \
         "$GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl" \
         "$OUT" 2>&1)"
  if [[ "$out" =~ ^[0-9]+$ ]]; then J="$out"; echo "[$(date +%H:%M:%S)] submitted $J (attempt $i)"; break; fi
  echo "[$(date +%H:%M:%S)] attempt $i: $(echo "$out" | head -n 1)"
  sleep 30
done
[ -z "$J" ] && { echo "GAVE UP submitting"; exit 1; }

while squeue -u "$USER" -h -j "$J" -o %i 2>/dev/null | grep -q .; do sleep 30; done
echo "[$(date +%H:%M:%S)] job $J left the queue"
echo "=== sacct ==="
sacct -j "$J" -X -o JobID,State,Elapsed,MaxRSS -P
echo "=== stderr tail ==="
tail -n 25 "glp-maxex-$J.err" 2>/dev/null || echo "(no .err here -- env_mn5 relocates it)"
echo "=== stdout tail ==="
tail -n 30 "glp-maxex-$J.out" 2>/dev/null || echo "(no .out here -- env_mn5 relocates it)"
echo "=== markdown head ==="
head -n 60 "$OUT/max_examples.md" 2>/dev/null || echo "(no markdown written)"
