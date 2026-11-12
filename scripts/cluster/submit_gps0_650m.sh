#!/bin/bash
#SBATCH --job-name=glp-gps0-650m
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# GPS-0's 2x2 at ESM-2-650M: does the baseline conjunction (§46) reproduce at another
# model scale? Two cells -- {random, off_manifold} selection, each carrying both arms
# (naive/corrected) in one run -- read afterwards by `scripts/adhoc_gps0_transfer.py`,
# which was written for exactly this pair of run dirs.
#
# This is a WRAPPER, not a second copy of the grid. The cells come from
# submit_huang_regime.sh invoked as a plain script (it only cds, sources env_mn5.sh and
# calls run_steering.py), so the flags, contrast resolution, name tagging and LEAF_PROP
# handling stay defined in one place. Two selections do not fit in one huangreg job at
# the full 9-cell grid, but ONE cell each does, and acc_debug's MaxSubmitJobsPU=1 makes
# a single job the only way to get both without hand-walking the queue.
#
# Why the flags match the 8M cell exactly (alphas 0,1,5 RAW, r8 x t4, n=20/direction,
# T=1.0, t_start 0.7, both directions, masking with replacement): every contrast in the
# 2x2 is within-host and within-alpha, so what has to be identical is the 8M cell's
# protocol, and §53.3's seed warning makes any flag that changes a block's row count a
# pairing break. Raw alpha survives the cross-host read on its own numbers: the edit is
# renormalised to ||h|| (`diffmean_clamp`, §55.1 item 2), and ||v||/mean||h|| is 0.129 at
# 8M (3.704/28.75) against 0.101 at 650M (27.296/269.66), i.e. alpha=1 is ~13% of ||h||
# there and ~10% here. `--alpha-mode relative` would have forced a different alpha grid
# and with it a different row count, buying a 27% norm correction at the price of the
# pairing. The residual 27% belongs in the write-up, not in a flag.
#
# The two hosts also share their inits: both gravy contrasts are built from the same 200
# proteins and the same 40 held-out starts at seed 0 (identical prop_high_mean /
# prop_heldout_* in the two contrast JSONs), so the 8M and 650M tables are over the same
# starting proteins, not merely the same protocol.
#
# GLP_NAME_TAG=_650m is mandatory and not cosmetic: RunLogger keys metrics/figures on the
# run-dir leaf alone, so an untagged 650M re-run would overwrite the 8M cells' metrics
# (submit_huang_regime.sh's NAME_TAG note).
#
#   sbatch scripts/cluster/submit_gps0_650m.sh
#   SMOKE=1 sbatch scripts/cluster/submit_gps0_650m.sh      # 2 starts, R4, alphas 0,5
#
# The same 2x2 against the 1B-activation 650M checkpoint (loss 0.7491 vs the 100M run's
# 0.8713). Everything the steerer reads is identical -- same host, layer 18, d=1280,
# 24 blocks, the SAME gravy contrast and therefore the same 40 held-out starts -- so the
# two families are paired per init and differ only in the GLP's training budget:
#   GLP_STEER_CONFIG=configs/esm650m_1b_stream_d24_steer.yaml \
#   GLP_OUT_DIR=runs/esm650m_1b_stream_d24_steer \
#   GLP_TRAINED_RUN=/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm650m_1b_stream_d24 \
#   GLP_NAME_TAG=_650m1b sbatch scripts/cluster/submit_gps0_650m.sh
#
# Cost: the 2026-10-29 smoke (16 rows, R=4) took 85 s wall including model load, so a
# cell's 240 rows x 8 rounds is ~30x its generation -> ~25 min/cell, ~55 min for both
# inside the 2h cap.
#
# Folding is a SEPARATE stage and neither cell enters a pLDDT panel without it:
#   sbatch scripts/cluster/submit_fold_many.sh <the two dirs printed at the end>
# (`drain_fold_queue.sh` waits for a globally empty squeue, so it stalls while anything
# of yours is pending on another QOS -- submit the fold job directly in that case.)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

CONFIG="${GLP_STEER_CONFIG:-configs/esm650m_100m_4096_d24_steer.yaml}"
RUNS_ROOT_DEFAULT=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA_ROOT_DEFAULT=/gpfs/scratch/bsc70/bsc070332/glp-prot-data

# The 650M checkpoint is crg562661's and group-readable; the config's output_dir is
# redirected to a directory we own (see its header). Contrast and eval dir are the 650M
# ones -- the huangreg default contrast is the 8M vector and has the wrong dimension here
# (320 vs 1280), so it must be passed explicitly.
export GLP_STEER_CONFIG="$CONFIG"
export GLP_TRAINED_RUN="${GLP_TRAINED_RUN:-$RUNS_ROOT_DEFAULT/esm650m_100m_4096_d24}"
export GLP_EVAL_DIR_STEER="${GLP_EVAL_DIR_STEER:-$DATA_ROOT_DEFAULT/esm650m_pilot_l18/swissprot/processed}"
export GLP_CONTRAST="${GLP_CONTRAST:-$RUNS_ROOT_DEFAULT/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json}"
export GLP_PROPERTY=gravy
# MUST differ per checkpoint: RunLogger keys metrics/figures on the cell leaf alone, so
# re-running this 2x2 against another 650M checkpoint under the SAME tag would overwrite
# the §56 cells' metrics in place while its own CSV looked fine. `_650m` = the 100M-act
# checkpoint (§56); `_650m1b` = the 1B-act one.
export GLP_NAME_TAG="${GLP_NAME_TAG:-_650m}"
export GLP_CELLS="${GLP_CELLS:-8:4}"
export GLP_ALPHAS="${GLP_ALPHAS:-0,1,5}"
export GLP_NSEQ="${GLP_NSEQ:-20}"

CELL_TAG="$([ "${SMOKE:-0}" = "1" ] && echo smoke || echo "r${GLP_CELLS%%:*}_t${GLP_CELLS##*:}_n${GLP_NSEQ}")"
# Only used for the fold/read paths printed at the end; must track CONFIG's output_dir.
OUT_DIR="${GLP_OUT_DIR:-runs/esm650m_100m_4096_d24_steer}"
DIRS=()

date
for SEL in off_manifold random; do
  echo
  echo "######## GPS-0 2x2 at 650M: selection=$SEL"
  GLP_SELECTION="$SEL" bash scripts/cluster/submit_huang_regime.sh "$@"
  DIRS+=("$OUT_DIR/steering_diffmean_hydro_hre_${SEL}_gravy_${CELL_TAG}_650m")
done
date

echo
echo "=== done. Both cells need folding before any pLDDT column:"
echo "    sbatch scripts/cluster/submit_fold_many.sh ${DIRS[*]}"
echo
echo "=== then the 2x2 (8M first for the side-by-side):"
echo "    python scripts/adhoc_gps0_transfer.py"
echo "    python scripts/adhoc_gps0_transfer.py --runs-root $OUT_DIR --name-tag _650m"
