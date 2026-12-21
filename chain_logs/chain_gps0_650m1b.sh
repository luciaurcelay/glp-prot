#!/bin/bash
# GPS-0's 2x2 at ESM-2-650M on the 1B-activation checkpoint: generation -> folding.
#
# Three stages, each keyed on its own artifact so a resubmit after a timeout never redoes
# a finished one (the acc_debug 2h cap and MaxSubmitPU=1 are the reason this is a chain
# and not one job):
#   1. generation (submit_gps0_650m.sh with the 1B overrides) -> <cell>/expB_diffmean_gravy.csv
#   2. folding    (submit_fold_many.sh on both cells)         -> <cell>/fold_confidence.csv
# (artifact names read off the §56 cells on disk, not assumed)
# §56's equivalents took 18m57s and 20m47s, so each stage fits the cap with ~4x headroom;
# the loop exists for the queue wait, not for the runtime.
#
# Launch detached from a login node:
#   cd /gpfs/home/bsc/bsc070332/projects/glp-prot
#   setsid nohup bash chain_logs/chain_gps0_650m1b.sh \
#     > chain_logs/gps0_650m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/cluster.env

TAG=_650m1b
CELLS=(
  "$GLP_RUNS_ROOT/steering_diffmean_hydro_hre_off_manifold_gravy_r8_t4_n20${TAG}"
  "$GLP_RUNS_ROOT/steering_diffmean_hydro_hre_random_gravy_r8_t4_n20${TAG}"
)
# run_steering.py writes the CSV under the CONFIG's output_dir, while RunLogger redirects
# metrics/figures to $GLP_RUNS_ROOT/<leaf>/ -- two different trees for one cell, so both
# stage gates below check the CSV tree, which is where folding also lands its output.
CSV_DIRS=(
  "$GLP_RUNS_ROOT/esm650m_1b_stream_d24_steer/steering_diffmean_hydro_hre_off_manifold_gravy_r8_t4_n20${TAG}"
  "$GLP_RUNS_ROOT/esm650m_1b_stream_d24_steer/steering_diffmean_hydro_hre_random_gravy_r8_t4_n20${TAG}"
)

log() { echo "[gps0-1b] $(date '+%F %H:%M') $*"; }
free() { [[ -z "$(squeue -h -u "$USER" -q acc_debug -o %i)" ]]; }
gen_done()  { for d in "${CSV_DIRS[@]}"; do [[ -f "$d/expB_diffmean_gravy.csv" ]] || return 1; done; }
fold_done() { for d in "${CSV_DIRS[@]}"; do [[ -s "$d/fold_confidence.csv"      ]] || return 1; done; }

wait_job() { while [[ -n "$(squeue -h -j "$1" -o %i 2>/dev/null)" ]]; do sleep 60; done
             log "job $1 ended $(sacct -j "$1" -X -n -o State,Elapsed | xargs)"; }

for ((i=1; i<=8; i++)); do
  if fold_done; then log "generation + folding complete"; break; fi
  until free; do sleep 60; done

  if ! gen_done; then
    J=$(GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml \
        GLP_OUT_DIR=runs/esm650m_1b_stream_d24_steer \
        GLP_TRAINED_RUN=$GLP_RUNS_ROOT/esm650m_1b_stream_d24 \
        GLP_NAME_TAG=$TAG sbatch --parsable scripts/launchers/submit_gps0_650m.sh) \
      || { log "generation sbatch failed"; exit 1; }
    log "generation try $i: job $J"
  else
    J=$(sbatch --parsable scripts/launchers/submit_fold_many.sh "${CSV_DIRS[@]}") \
      || { log "fold sbatch failed"; exit 1; }
    log "fold try $i: job $J"
  fi
  wait_job "$J"
done

fold_done || { log "gave up before folding completed"; exit 1; }
log "folded; now build the panel:"
log "  python scripts/plots/plot_gps0_650m1b_tradeoff.py"
