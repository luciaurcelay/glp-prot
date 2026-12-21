#!/bin/bash
#SBATCH --job-name=glp-s3sharedt
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# S3 (§76): `off_manifold` with the shared-t density estimator, in an arm.
#
# §72 measured that the selector has been running at ICC 0.32 with only ~0.20 of the
# selected set reproducible, because a per-position t scores each position at a different
# point of the loss surface. §72.1 showed shared-t lifts that to 0.34 (8M) / 0.54 (650M) at
# the operating budget, with Spearman +0.938 between the two estimators' 160-draw means --
# the same ranking, at lower variance. The rule itself has NEVER been run with the fix.
#
# The cell is chosen to be an exact re-run of one already on disk, so the only difference
# is the estimator: r10 / mask-fraction 0.025 / alphas 0,1,5 / both arms / both directions /
# 20 held-out starts / t_start 0.7 / seed 0 / 1B prior / gibbs, i.e. the parent runs
#   8M   steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b
#   650M steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b
# and their `random` counterparts, which stay as the reference the rule is judged against.
# f=2.5% is where §72.1's reliability gap is largest and is the closest grid point to the
# ~3% operating budget.
#
# The identity test runs FIRST and the job aborts if it fails: every steering run on disk
# used the per-position estimator, so the default path has to keep reproducing byte-for-byte
# (§43's prescreen identity smoke caught a real bug this way).
#
#   sbatch scripts/launchers/submit_s3_sharedt.sh [8m|650m] [extra run_steering.py args...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

HOST="${1:?host required: 8m or 650m}"; shift || true

echo "################ identity guard: the default path must not have moved"
python -m pytest tests/test_shared_t_identity.py -q

case "$HOST" in
  8m)
    CONFIG=configs/esm8m_1b_stream_d24_steer.yaml
    CONTRAST=/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json
    EVAL_DIR=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_100m/swissprot/processed
    TRAINED="$GLP_RUNS_ROOT/esm8m_1b_stream_d24"
    NAME=hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b_sharedt
    ;;
  650m)
    CONFIG=configs/esm650m_1b_stream_d24_steer.yaml
    CONTRAST=/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json
    EVAL_DIR=/gpfs/scratch/bsc70/bsc070332/glp-prot-data/esm650m_pilot_l18/swissprot/processed
    TRAINED="$GLP_RUNS_ROOT/esm650m_1b_stream_d24"
    NAME=hre_off_manifold_gravy_r10_f2.5_n20_650m1b_sharedt
    ;;
  *) echo "unknown host '$HOST' (expected 8m or 650m)" >&2; exit 2 ;;
esac

# The steer config's output_dir is the STEERING dir, which holds no checkpoints: --ckpt and
# --scaler must name the 1B prior explicitly, together, or the pair can half-resolve to
# another family's checkpoint (§64 -- it already faked an "8M prior 1B" family once).
for f in glp_final.pt rep_statistics.pt; do
  [ -f "$TRAINED/checkpoints/$f" ] || { echo "missing $TRAINED/checkpoints/$f" >&2; exit 2; }
done

ARGS=(--ckpt "$TRAINED/checkpoints/glp_final.pt"
      --scaler "$TRAINED/checkpoints/rep_statistics.pt"
      --property gravy --alphas 0,1,5 --directions up,down --max-heldout 20
      --n-rounds 10 --t-start 0.7 --temperature 1.0 --mask-fraction 0.025
      --mask-selection off_manifold --density-shared-t
      --contrast "$CONTRAST" --eval-dir "$EVAL_DIR" "$@")

# run_steering.py is called directly rather than through submit_steering.sh so the launch
# is recorded once, not twice (that wrapper also relocates slurm's .out/.err on exit).
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"
record_launch "$(basename "$OUT_DIR")" "$CONFIG" "B" "0,1,5" "" "${ARGS[@]}"

echo; echo "################ S3 / $HOST / $NAME"
python scripts/run_steering.py --config "$CONFIG" --experiment B \
  --exp-name "$NAME" "${ARGS[@]}"
