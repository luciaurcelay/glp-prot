#!/bin/bash
#SBATCH --job-name=glp-deltalm
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Delta LM Loss, GLP vs SAE (Luo et al. Table 2) -- scripts/delta_lm_loss.py.
# Default: both 24-block / 1B-activation GLPs, 8M then 650M, in one job.
#   sbatch scripts/launchers/submit_delta_lm.sh
#   N_SEQ=50 sbatch scripts/launchers/submit_delta_lm.sh      # smaller
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh
record_launch esm650m_1b_stream_d24 "$@"

N_SEQ="${N_SEQ:-500}"
run() {  # config eval_dir out
  echo "=== delta_lm: $1 -> $3"
  python scripts/delta_lm_loss.py --config "$1" --eval-dir "$2" --out "$3" \
    --n-sequences "$N_SEQ" --batch-size "${BATCH_SIZE:-8}" "${@:4}"
}
run configs/esm8m_1b_stream_d24.yaml "$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed" \
    docs/delta_lm/8m1b "$@"
run configs/esm650m_1b_stream_d24.yaml "$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed" \
    docs/delta_lm/650m1b "$@"
