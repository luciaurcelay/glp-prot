#!/bin/bash
#SBATCH --job-name=glp-freeze-concepts
#SBATCH --account=bsc70
#SBATCH --qos=gp_debug
#SBATCH --partition=gpp
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# ⚠ FAIRNESS (PLAN §7): freeze the headline concept set BEFORE any probing run.
# CPU-only (no GLP forward pass here), so this runs on the gpp partition, not acc.
# Submit from the repo root:  sbatch scripts/launchers/submit_freeze_concepts.sh
#   sbatch scripts/launchers/submit_freeze_concepts.sh configs/esm8m_h100.yaml
#   sbatch scripts/launchers/submit_freeze_concepts.sh <config> <eval_dir> [extra args]
#
# Arg 2 (eval_dir) exists because a config whose own output_dir holds no eval store
# would otherwise freeze nothing: the 650M cells share the pilot-L18 store and declare
# no data.eval_dir, so that store had NO frozen_concepts.json and run_probing.py silently
# fell through to its unfiltered fallback concept list (residue one-hots included, 100
# positives instead of 500). Pass the store explicitly rather than relying on the default.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${1:-configs/esm8m_h100.yaml}"
EVAL_DIR="${2:-}"
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
RUN_NAME="$(basename "$OUT_DIR")"

# Group this attempt's logs under runs/<run>/launches/<job_id>/, append the per-run
# launch ledger, and relocate Slurm's .out/.err there on exit (env_mn5.sh).
record_launch "$RUN_NAME" "$@"

# Eval store resolved by the script: config data.eval_dir (reuse a shared store), else
# the per-run <output_dir>/swissprot/processed default.
EVAL_ARGS=()
[ -n "$EVAL_DIR" ] && EVAL_ARGS=(--eval-dir "$EVAL_DIR")
python scripts/freeze_concepts.py --config "$CONFIG" "${EVAL_ARGS[@]}" "${@:3}"
