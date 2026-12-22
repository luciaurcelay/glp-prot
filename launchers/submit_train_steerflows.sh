#!/bin/bash
#SBATCH --job-name=steerfields-train
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_output/out.txt
#SBATCH --error=slurm_output/err.txt
#
# Train the property-conditioned ("steerfields") UniSteer flow model in STREAM
# mode: activations are extracted on the fly from data.train_fasta by a producer
# thread (scripts/train_steerfields.py), conditioned per residue on the parent
# sequence's global properties (gravy / charge / instability), and discarded
# after each batch — nothing is pre-cached, so this is the 1B-scale launcher.
#
# Submit from the repo root:
#   sbatch launchers/submit_train_steerflows.sh                          # default config
#   sbatch launchers/submit_train_steerflows.sh configs/esm8m_h100_steerfields.yaml
#   sbatch launchers/submit_train_steerflows.sh <config> --restart       # ignore the periodic ckpt
#
# RESUME: train_steerfields.py checkpoints atomically every train.ckpt_every
# steps (model_train + EMA + optimizer + running Scaler/property stats) and
# auto-resumes from it on startup. acc_bsccs caps wall time at 2 days — if the
# step budget outlives it, just `sbatch` this script again with the SAME config
# (no --restart) and the run continues from the last checkpoint.
# NOTE: a resumed run re-reads the FASTA from the beginning (the stream is not
# seekable); the LR schedule re-anchors at the resumed step, so the cost is a
# partial data re-pass, not a correctness issue.

export GLP_DATA_ROOT=/gpfs/scratch/bsc70/bsc070459/glp-prot/glp-prot-data    # ~28TB scratch, periodically purged
export GLP_RUNS_ROOT=/gpfs/projects/bsc70/bsc070459/glp-prot/glp-prot-runs   # durable project storage (writable root)
export GLP_VENV=none

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source launchers/env_mn5.sh

CONFIG="${1:-configs/esm8m_h100_steerfields.yaml}"
ARGS="$*"
if [ "$#" -gt 0 ]; then shift; fi          # remaining args go to train_steerfields.py (--restart, ...)
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"

# Group this attempt's logs under runs/<run>/launches/<job_id>/, append the per-run
# launch ledger, and relocate Slurm's .out/.err there on exit (env_mn5.sh).
record_launch "$RUN_NAME" "$ARGS"

module load singularity
singularity exec --nv --bind /gpfs/projects/bsc70:/gpfs/projects/bsc70 \
/gpfs/projects/bsc70/hpai/storage/data/pablo/singularity/mn5_cu1232_glp.sif \
  python scripts/train_steerfields.py --config "$CONFIG" "$@"
