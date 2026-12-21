#!/bin/bash
#SBATCH --job-name=glp-geoup
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Does the geodesic beat the chord at LONGER range? (steering_history.md SS32)
#
# WHY. At the canonical alpha=0.257 the geodesic is null on behaviour: it retains 94-98%
# of the chord's effect over 96-98% of the distance. The bulge diagnostic (commit 71f6720)
# measured the premise on a DIFFERENT scale -- between two real activations, where the
# chord leaves the manifold by +0.109 and a 2.4% detour removes it, peaking MID-PATH. A
# steering edit of |dh|/|h| ~ 0.25 does not get near mid-path, so there may simply be no
# bulge to correct at the operating point we tested. If that reading is right the geodesic's
# margin must GROW with alpha; if it stays flat at alpha=2 the distance explanation is dead
# and the limit is the property/vector, not the range.
#
# This is the real geodesic arm (n-steps default), unlike submit_geodesic_alpha_sweep.sh,
# whose --n-steps 1 makes it a chord-only control at bracketing alphas.
#
# Both hosts. The 650M readout needs this more than 8M does: at matched relative
# perturbation its per-pass directional effect is ~5x weaker (+0.024 vs +0.124 E[GRAVY]),
# which puts the DECODED column below the argmax's discrete resolution floor. Read 650M's
# continuous column; its decoded column only becomes meaningful if alpha lifts it off zero.
#
#   sbatch scripts/cluster/submit_geodesic_alpha_up.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

NSEQ="${GLP_NSEQ:-40}"
PROP="${GLP_PROP:-gravy}"
R="$GLP_RUNS_ROOT"

# host: config | trained run | contrast
declare -A CFG=(
  [8m]="configs/configs_lucia/esm8m_500m_4096_d24.yaml"
  [650m]="configs/esm650m_100m_4096_d24_steer.yaml"
)
declare -A TRAINED=(
  [8m]="$R/uniref50_500m_4096_d24"
  [650m]="$R/esm650m_100m_4096_d24"
)
declare -A CONTRAST=(
  [8m]="$R/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
  [650m]="$R/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"
)

# 8M first and cheapest-alpha first, so a 2h timeout costs the tail and not the comparison.
for host in ${GLP_HOSTS:-8m 650m}; do
  for alpha in ${GLP_ALPHAS:-0.5 1.0 2.0}; do
    out="$R/geoup_${host}_${PROP}_a${alpha}.npz"
    if [ -f "$out" ]; then echo "### have $out -- skipping"; continue; fi
    echo
    echo "################ $host / $PROP / geodesic  alpha=$alpha  (n=$NSEQ)"
    python scripts/adhoc_geodesic_steering.py \
      --config "${CFG[$host]}" --contrast "${CONTRAST[$host]}" \
      --ckpt "${TRAINED[$host]}/checkpoints/glp_final.pt" \
      --scaler "${TRAINED[$host]}/checkpoints/rep_statistics.pt" \
      --property "$PROP" --mode geodesic --n-seqs "$NSEQ" \
      --alpha "$alpha" \
      --out "$out" "$@"
  done
done
