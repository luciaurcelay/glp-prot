#!/bin/bash
#SBATCH --job-name=glp-sp-pool
#SBATCH --account=bsc70
#SBATCH --qos=gp_debug
#SBATCH --cpus-per-task=112
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Eval-disjoint, MMseqs2-homology-filtered Swiss-Prot training pool (CPU / GPP node).
#   sbatch scripts/launchers/submit_build_swissprot_pool.sh [EVAL_TSV]
# Then extract activations: scripts/launchers/submit_extract_swissprot_pool.sh
# Stdlib-only Python, so no venv / env_mn5.sh (that loads the ACC GPU module stack).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/cluster.env
# Static MMseqs2 release (github soedinglab/MMseqs2, mmseqs-linux-avx2) — MN5's
# mmseqs2 modules are MPI builds that segfault in MPI_Init outside srun.
export PATH="$GLP_DATA_ROOT/tools/mmseqs/bin:$PATH"

SP="$GLP_DATA_ROOT/swissprot"
python3 scripts/build_swissprot_pool.py \
  --full-tsv "$SP/swissprot_full.tsv.gz" \
  --eval-tsv "${1:-$SP/swissprot_annotated_eval_20000.tsv}" \
  --out-dir "$SP/pool" --threads "${SLURM_CPUS_PER_TASK:-112}"
