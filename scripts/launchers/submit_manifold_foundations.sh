#!/bin/bash
#SBATCH --job-name=glp-manifold-found
#SBATCH --account=bsc70
#SBATCH --qos=acc_bsccs
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Full-scale foundations run for manifold-region discovery E0/E2, after the 200-protein
# diagnostics showed protein identity dominates everything at that scale
# (scripts/diagnose_manifold_foundations.py). STAGE=extract_e0: extract rawh + GLP
# blocks 4/12/23 (u=0.9, n_noise=1 — N=1 vs N=8 was indistinguishable) for 2000 test
# proteins capped at 64 residues each, then the E0 loss + topology diagnostics.
# STAGE=graphs: the E2 graph diagnostics on those extractions, raw and protein-centered.
#
#   J=$(sbatch --parsable scripts/launchers/submit_manifold_foundations.sh extract_e0)
#   sbatch --dependency=afterok:$J --time=02:00:00 scripts/launchers/submit_manifold_foundations.sh graphs
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

STAGE="${1:?stage (extract_e0|graphs) required}"
NP=2000; NR=64; U=0.9; BLOCKS="4 12 23"
RUN=runs/manifold_foundations_p${NP}
CONFIG=configs/configs_lucia/esm8m_500m_4096_d24.yaml
CK=$GLP_RUNS_ROOT/uniref50_500m_4096_d24/checkpoints
EV=$GLP_DATA_ROOT/uniref50_100m/swissprot/processed
M=$RUN/metrics
SUF=p${NP}_r${NR}
export DIAG_OUT_DIR=$RUN
record_launch "$(basename "$RUN")" "$STAGE"

extract() {
  python scripts/extract_manifold_regions.py --config $CONFIG --unit residue --n-noise 1 \
      --max-proteins $NP --max-residues-per-protein $NR --split test --eval-dir $EV \
      --ckpt $CK/glp_final.pt --scaler $CK/rep_statistics.pt --out-dir $RUN "$@"
}

if [ "$STAGE" = extract_e0 ]; then
  extract --source rawh
  for b in $BLOCKS; do extract --source glp --u $U --block $b; done
  RIDGE=$(for b in $BLOCKS; do printf "%s," "$M/manifold_regions_glp_u${U}_block${b}_residue_n1_${SUF}.npz"; done)
  bash scripts/launchers/submit_diagnose_manifold.sh loss p${NP} "$M/manifold_regions_rawh_residue_${SUF}.npz" \
      --rawh-features "$M/manifold_regions_rawh_residue_${SUF}.npz" --ridge-features "${RIDGE%,}"
  bash scripts/launchers/submit_diagnose_manifold.sh topology p${NP} "$M/manifold_regions_rawh_residue_${SUF}.npz" \
      --rawh-features "$M/manifold_regions_rawh_residue_${SUF}.npz" --max-points 200
elif [ "$STAGE" = graphs ]; then
  for b in $BLOCKS; do
    F="$M/manifold_regions_glp_u${U}_block${b}_residue_n1_${SUF}.npz"
    bash scripts/launchers/submit_diagnose_manifold.sh graph b${b}_${SUF} "$F" --alphas 0.15,0.24,0.4,0.6
    bash scripts/launchers/submit_diagnose_manifold.sh graph b${b}_${SUF}_centered "$F" --alphas 0.15,0.24,0.4,0.6 --center-protein
  done
fi
