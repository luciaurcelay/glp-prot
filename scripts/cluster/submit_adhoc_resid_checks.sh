#!/bin/bash
#SBATCH --job-name=glp-resid
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# §74 checks 1, 2, 5, 6 (scripts/adhoc_resid_site_checks.py): is resid(L | pppl) usable as
# a Gibbs SITE rule, and does the L x s_p intersection select anything new? Scoring only --
# no steering, no generation, no folding. Both hosts in ONE job under acc_debug's
# one-job-at-a-time limit. alpha does not enter these four checks (every quantity is read
# off the real protein before any push), so there is no alpha loop.
#
#   sbatch scripts/cluster/submit_adhoc_resid_checks.sh [extra args...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

# The contrast vector is host-dimensional (320 vs 1280), so each host needs its own file
# -- the 8M one on the 650M host is caught by the script's dim guard, not silently used.
C8M="${GLP_CONTRAST_8M:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
C650M="${GLP_CONTRAST_650M:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json}"

# The 1B prior, always: config and checkpoint named together so the pair cannot
# half-resolve to the 500M one (notebook §64).
for HOST in ${GLP_HOSTS:-8m 650m}; do
  case "$HOST" in
    8m)   CONFIG=configs/esm8m_1b_stream_d24_steer.yaml;   TRAINED="$GLP_RUNS_ROOT/esm8m_1b_stream_d24";   CONTRAST="$C8M" ;;
    650m) CONFIG=configs/esm650m_1b_stream_d24_steer.yaml; TRAINED="$GLP_RUNS_ROOT/esm650m_1b_stream_d24"; CONTRAST="$C650M" ;;
  esac
  [ -f "$TRAINED/checkpoints/glp_final.pt" ] || { echo "no checkpoint at $TRAINED" >&2; exit 2; }
  echo; echo "################ resid site checks 1/2/5/6 / $HOST"
  python scripts/adhoc_resid_site_checks.py \
    --config "$CONFIG" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    --contrast "$CONTRAST" --host "$HOST" \
    --out "${GLP_OUT:-$GLP_RUNS_ROOT/resid_checks}" "$@"
done
