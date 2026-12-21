#!/bin/bash
#SBATCH --job-name=glp-aniso
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh
R="$GLP_RUNS_ROOT/steering_crg"
declare -A C=( [gravy]="$R/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
               [charge]="$R/steering_diffmean_charge/charge_contrast.json"
               [instability]="$R/steering_diffmean_instability/instability_contrast.json" )
T="$GLP_RUNS_ROOT/uniref50_500m_4096_d24"
for p in gravy charge instability; do
  echo; echo "################ anisotropy / $p"
  python scripts/adhoc_density_anisotropy.py \
    --config configs/configs_lucia/esm8m_500m_4096_d24.yaml \
    --ckpt "$T/checkpoints/glp_final.pt" --scaler "$T/checkpoints/rep_statistics.pt" \
    --contrast "${C[$p]}" --property "$p" \
    --out "$GLP_RUNS_ROOT/density_anisotropy_${p}.npz"
done
