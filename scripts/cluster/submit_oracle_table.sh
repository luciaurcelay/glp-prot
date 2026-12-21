#!/bin/bash
#SBATCH --job-name=glp-oracle
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# The per-residue oracle table (`scripts/build_oracle_table.py`) for both steering
# directions of one property's held-out set.
#
# Why this is a job and not a loop on the login node: the table needs the GLP (SDEdit, 20
# steps) and ESM over a batch of L masked variants per protein, and the login node's CPU
# watchdog kills that after ~3 sequences -- the failure mode that forced the 2026-10-23
# n=42 run to be chunked by hand and aggregated afterwards.
#
# Both directions in ONE job on purpose. `acc_debug` allows one job at a time
# (MaxSubmitPU=1), so two submissions would serialise anyway, and the analysis pairs
# up-steering against down-steering on the same residues -- a half-finished pair is not
# analysable, while a half-finished table is (the script flushes per protein, so a
# timeout still leaves every completed protein usable).
#
# Usage:
#   sbatch scripts/cluster/submit_oracle_table.sh                 # gravy, alpha=5, n=40
#   GLP_ALPHA=1 sbatch scripts/cluster/submit_oracle_table.sh     # the alpha=1 cell
#   SMOKE=1 sbatch scripts/cluster/submit_oracle_table.sh         # 3 proteins/direction
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/cluster/env_mn5.sh

PROPERTY="${GLP_PROPERTY:-gravy}"
if [ "$PROPERTY" != "gravy" ]; then
  echo "build_oracle_table.py is GRAVY-only: the instability index is a sum over" >&2
  echo "DIPEPTIDES and has no per-residue form, and charge_at_pH's terminal terms do" >&2
  echo "not decompose. See the script's module docstring." >&2
  exit 2
fi

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
ALPHA="${GLP_ALPHA:-5}"
NPROT="${GLP_NPROT:-40}"
# t_start 0.7 is Exp B's value. 0.5-0.6 is the pathological band (most drift, +11pp
# composition damage, best pseudo-perplexity -- the tell), so the table has to be built at
# the same operating point the generations it is meant to predict will use.
TSTART="${GLP_TSTART:-0.7}"

if [ "${SMOKE:-0}" = "1" ]; then
  NPROT=3
  echo "=== SMOKE MODE: $NPROT proteins/direction"
fi

OUT_DIR="${GLP_ORACLE_DIR:-$GLP_RUNS_ROOT/oracle_tables}"
mkdir -p "$OUT_DIR"
# Alpha reaches the filename: the whole point of a second cell is comparing alphas, and a
# fixed name would have alpha=1 overwrite alpha=5 exactly as the unnamed-run bug did.
TAG="${PROPERTY}_a$(echo "$ALPHA" | tr -d '.')_n${NPROT}"

echo "=== oracle table: property=$PROPERTY alpha=$ALPHA n=$NPROT/direction t_start=$TSTART"
echo "=== contrast: $CONTRAST"

for DIR in up down; do
  OUT="$OUT_DIR/oracle_${TAG}_${DIR}.tsv"
  echo "--- direction=$DIR -> $OUT"
  python scripts/build_oracle_table.py \
    --config "$CONFIG" \
    --contrast "$CONTRAST" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    --n-proteins "$NPROT" \
    --alpha "$ALPHA" \
    --t-start "$TSTART" \
    --direction "$DIR" \
    --out "$OUT"
done

echo "=== done; tables in $OUT_DIR"
