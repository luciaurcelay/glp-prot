#!/bin/bash
# wait FD -> bench (one acc_debug job) -> drain the 650M 1B training run
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }
until free; do sleep 60; done
J=$(sbatch --parsable scripts/launchers/submit_bench_stream.sh configs/esm650m_1b_stream_d24.yaml) || { echo "[chain] bench sbatch failed"; }
echo "[chain] $(date '+%F %H:%M') bench job $J"
while [[ -n "$J" && -n "$(squeue -h -j "$J" -o %i 2>/dev/null)" ]]; do sleep 60; done
echo "[chain] $(date '+%F %H:%M') bench left queue: $(sacct -j "$J" -X -n -o State,Elapsed)"
echo "[chain] starting drain for esm650m_1b_stream_d24"
bash scripts/launchers/drain_train_stream.sh configs/esm650m_1b_stream_d24.yaml 2>&1 | tee -a runs/esm650m_1b_stream_d24/drain.log
echo "[chain] $(date '+%F %H:%M') drain exited"
