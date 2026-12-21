#!/bin/bash
#SBATCH --job-name=glp-tandem-coil
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Ad hoc: fold 6 coiled-coil-steering sequences as monomer and as seq-GGGGG-seq tandem
# constructs (scripts/adhoc_tandem_linker_fold.py), to check whether pepcoil-hit sequences
# pack against a second copy of themselves -- since ESMFold2's prepare_protein_features is
# hardcoded single-chain, there is no native multimer input; the tandem-linker construct is
# the standard low-effort way to probe homodimer-like packing with a monomer-only folder.
# Same separate-venv reasoning as submit_fold.sh (ESMFold2 needs Python 3.12 + `esm`, not in
# the 3.11 project venv) -- see that script's header comment for the full module story.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

ESMFOLD2_VENV="${ESMFOLD2_VENV:-/gpfs/projects/bsc70/bsc070332/containers/esmfold2/venv312}"

module purge
module use /apps/ACC/modulefiles/environment /apps/ACC/modulefiles/compilers \
  /apps/ACC/modulefiles/libs /apps/ACC/modulefiles/applications
module load intel impi mkl hdf5 python/3.12.1-gcc cuda/12.4
unset PYTHONHOME PYTHONPATH

export HF_HOME="${HF_HOME:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

OUT_DIR="${1:-runs/adhoc_scripts/tandem_linker_coiledcoil}"
mkdir -p "$OUT_DIR"

echo "[submit_adhoc_tandem] out_dir=$OUT_DIR venv=$ESMFOLD2_VENV HF_HOME=$HF_HOME"
"$ESMFOLD2_VENV/bin/python" scripts/adhoc_tandem_linker_fold.py "$OUT_DIR"
