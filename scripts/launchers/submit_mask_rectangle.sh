#!/bin/bash
#SBATCH --job-name=glp-maskrect
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Complete the rounds x mask-fraction RECTANGLE: {1,2,3,5,7,10,30} x {2.5,5,10,20}%.
#
# Why: the grid so far is L-shaped. The 10% column is a full rounds axis, but 2.5% and 5%
# have exactly ONE cell each (r10) and 20% has two. A fraction measured at one rounds
# setting is a point, and a point cannot be read as a trend -- it cannot say whether the
# foldability minimum near r7, or the corrector's crossover at alpha=5, move with the mask
# fraction or are properties of the 10% column alone. Every statement about the mask axis
# currently rests on those lone points.
#
# The 17 cells this fills (the 11 already on disk are NOT re-run -- they are what the new
# ones are read against, and regenerating them under the same names would overwrite the
# comparison):
#
#        rounds:   1    2    3    5    7   10   30
#   2.5%           .    .    .    .    .    X    .
#   5%             .    .    .    .    .    X    .
#   10%            X    X    X    X    X    X    X
#   20%            .    .    .    X    .    X    .
#
# Fraction text form matters: the tag is built with `sed 's/^0\.//'`, so 0.20 becomes m20
# and 0.2 would become m2 -- a different directory that no existing cell pairs with. The
# list below writes 0.025 / 0.05 / 0.20 exactly.
#
# Budget: the 12-cell relatedness grid took 25:44 and the 5-cell mask block 11:27, but
# three of these are r30, which is the expensive setting (~12 min each). Estimate 50-70
# min, inside the 2h cap. If it does time out, run_steering resumes per cell from the
# partial CSV; splitting with GLP_CELLS is cheaper than a second queue wait.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_mask_rectangle.sh
#   GLP_CELLS="1:0.025 2:0.025" sbatch scripts/launchers/submit_mask_rectangle.sh   # a slice
#
# Afterwards each new cell needs the fold stage before it can enter the pLDDT panels:
# 17 cells is three submit_fold_many.sh jobs at six per allocation.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# The 17 holes, in the fraction's exact text form. Ordered cheap-first so a job that does
# hit the wall clock has completed whole fractions rather than a scattered front.
DEFAULT_CELLS="\
1:0.025 2:0.025 3:0.025 5:0.025 7:0.025 30:0.025 \
1:0.05 2:0.05 3:0.05 5:0.05 7:0.05 30:0.05 \
1:0.20 2:0.20 3:0.20 7:0.20 30:0.20"

export GLP_CELLS="${GLP_CELLS:-$DEFAULT_CELLS}"
export GLP_PROPERTY="${GLP_PROPERTY:-gravy}"
export GLP_SELECTION="${GLP_SELECTION:-random}"

echo "=== mask rectangle: $(echo "$GLP_CELLS" | wc -w) cells, selection $GLP_SELECTION"
date
bash scripts/launchers/submit_mask_windows.sh "$@"
date
echo
echo "=== fold the new cells (six per allocation), then:"
echo "    python scripts/plots/plot_rounds_mask_grid.py --natural .../natural_starts_hydro"
