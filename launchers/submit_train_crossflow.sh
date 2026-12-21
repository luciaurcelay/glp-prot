#!/bin/bash
#SBATCH --job-name=cross-train
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=slurm_output/out.txt
#SBATCH --error=slurm_output/err.txt
#

export GLP_DATA_ROOT=/gpfs/scratch/bsc70/bsc070459/glp-prot/glp-prot-data    # ~28TB scratch, periodically purged
export GLP_RUNS_ROOT=/gpfs/projects/bsc70/bsc070459/glp-prot/glp-prot-runs   # durable project storage
export GLP_VENV=none

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source launchers/env_mn5.sh

CONFIG="${1:-configs/esm8m_h100_crossfm.yaml}"
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"

# Group this attempt's logs under runs/<run>/launches/<job_id>/, append the per-run
# launch ledger, and relocate Slurm's .out/.err there on exit (env_mn5.sh).
record_launch "$RUN_NAME" "$@"

module load singularity
singularity exec --nv --bind /gpfs/projects/bsc70:/gpfs/projects/bsc70 \
/gpfs/projects/bsc70/bsc131047/Singularity/mn5_cu1232_20260116.sif \
  python scripts/train_crossflow.py --config "$CONFIG"
