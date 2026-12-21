#!/bin/bash
#SBATCH --job-name=glp-gpso-beam
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# GPS-O (and GPS-M, its control): does the prior's own per-position signal improve the
# BEAM decoder's choice of where to edit? §44 registry, §47.2-3, implemented e1d5503.
#
#   score[k,a] = dPLL[k,a]/T + lambda * z(term_k) + Gumbel
#
# with --beam-density-mode resid (GPS-O, default) using the part of the GLP's loss that
# the decoder's own pppl does not already carry, or raw (GPS-M) using the loss itself.
#
# Why the beam and not Gibbs. §45.1 found the site-selection axis saturated: fifteen rules
# on one Gibbs cell, one interval clear of zero and it points DOWN. The beam does not mask
# a fixed budget -- it picks edits from the whole (L,20) landscape -- so that verdict does
# not transfer, and this is the experiment that says whether it generalizes anyway.
#
# Matched to §17.4's pilot setup so the arms are comparable to what is already on disk:
# the canonical shared contrast, relative alphas, E=10, beam width 5. Do NOT raise E "while
# we are here": §17.4 records that E>=50 blows through the 2h wall at n10.
#
# ARMS. The lambda=0 cell is an IDENTITY CHECK, not a comparison arm: the full lambda=0
# cell at these exact settings already exists as `steering_diffmean_hydro_beam_e10_n10`
# (§17.4), so the real verification is to diff this run's rows against it. lambda=0 skips
# the density forward entirely and leaves the Gumbel stream untouched, so the identity must
# hold byte-for-byte -- if it does not, the term is leaking into the no-op arm and nothing
# downstream is interpretable. That exact smoke caught a real ordering bug when GPS-2 was
# added (§43) and it has already paid for itself once.
#
# EVERY CELL RUNS THE FULL HELD-OUT SET -- 20 starts per direction, 40 inits, 480 rows.
# `--n-sequences` is IGNORED for Exp B (run_steering.py:2694: the paired design uses every
# held-out sequence) and `--max-heldout` is the only way to shrink a run. An earlier
# version of this script passed `--n-sequences 2` / `10` and its header claimed the
# identity cell ran "at 2 starts rather than 10"; both were no-ops and the claim was false.
# The pilot it diffs against is itself named `n10` but holds 40 inits, for the same reason.
# Two consequences, measured rather than assumed:
#   - COST: the §17.4 pilot took ~38 min for one such cell at E=10 (its config.yaml 16:29
#     -> CSV 17:07). Four cells is ~2h32 against the 2h wall, so THE LAST ARM IS EXPECTED
#     TO BE CUT. Nothing is wasted: each cell is its own --exp-name and run_steering skips
#     completed cells, so resubmitting finishes the sweep. Set GLP_MAX_HELDOUT to fit one
#     job instead, at the cost of power.
#   - UPSIDE: the identity cell now overlaps the pilot's 40 inits completely rather than on
#     a 2-init subset, which is a stronger byte-for-byte test than was intended.
#
#   GLP_LAMBDAS   lambdas to sweep at full n (default 0.5,1,2)
#   GLP_MODE      resid (GPS-O, default) | raw (GPS-M, the control that prices the residual)
#   GLP_MAX_HELDOUT  cap starts per direction (default: unset = all 20, matching the pilot)
#   GLP_SKIP_IDENTITY=1   skip the lambda=0 identity cell
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_gpso_beam.sh
#   GLP_MODE=raw GLP_LAMBDAS=1 sbatch scripts/launchers/submit_gpso_beam.sh
#
# TIMING IS UNMEASURED. No beam run at E=10 has ever been timed; §17.4 only records that
# E>=50 exceeds 2h at n10. If this job hits the wall, run_steering resumes from the partial
# CSV (it skips completed cells), so resubmitting is the fix. Record the real elapsed time
# in the notebook -- §43 already has one untimed cost claim that must not go in a paper.
#
# Folding is a separate stage in its own venv afterwards (submit_fold.sh), as always.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

# NOT the _steering_crg config: its `output_dir: runs/steering_crg` is owned by crg562661
# and is not writable by bsc070332, so run_steering dies in out_dir.mkdir before any
# compute (measured: job 48143915, PermissionError after 14s). Use the d24 config, whose
# output_dir (runs/uniref50_500m_4096_d24_steering) we own, and pass --eval-dir explicitly
# the way submit_step3a_where.sh does -- that is the only thing the crg config added.
CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The canonical shared contrast §17.4's beam pilots used. Holding it fixed is what makes
# "only the decoder's scoring changed" true.
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro/gravy_contrast.json}"

# Relative alphas, matching the pilots: raw alpha is in units of 1/||v|| and these cells
# are meant to sit beside the existing beam runs.
ALPHAS="${GLP_ALPHAS:-0,0.257,1}"
# NSEQ is a NAME TAG ONLY, not a count: it is baked into the run-dir leaf and the leaves
# must stay byte-identical across resubmissions or a resumed job writes to a fresh dir and
# re-runs cells it already finished. The real start count is MAX_HELDOUT (unset = all).
NSEQ="${GLP_NSEQ:-10}"
MAX_HELDOUT="${GLP_MAX_HELDOUT:-}"
EDITS="${GLP_EDITS:-10}"
WIDTH="${GLP_BEAM_WIDTH:-5}"
MODE="${GLP_MODE:-resid}"
LAMBDAS="${GLP_LAMBDAS:-0.5,1,2}"

run_arm () {   # $1 = lambda, $2 = exp-name
  echo
  echo "=== GPS-${MODE} beam arm: lambda=$1, heldout=${MAX_HELDOUT:-all}, E=$EDITS, B=$WIDTH  -> steering_$2"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$2" \
    --property gravy \
    --alphas "$ALPHAS" \
    --alpha-mode relative \
    ${MAX_HELDOUT:+--max-heldout "$MAX_HELDOUT"} \
    --decoder beam \
    --n-edits "$EDITS" \
    --beam-width "$WIDTH" \
    --beam-density-lambda "$1" \
    --beam-density-mode "$MODE" \
    --contrast "$CONTRAST" \
    --eval-dir "$EVAL_DIR" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt"
}

if [ "${GLP_SKIP_IDENTITY:-0}" != "1" ]; then
  run_arm 0 "beam_e${EDITS}_gpso_identity"
fi

for LAM in $(echo "$LAMBDAS" | tr ',' ' '); do
  # The lambda goes in the leaf: RunLogger keys its metrics/figures redirect on the leaf
  # alone, so a shared name would make each arm silently clobber the previous one's
  # metrics and figures (CLAUDE.md, the Exp B naming rule).
  TAG="$(echo "$LAM" | tr -d '.' )"
  run_arm "$LAM" "beam_e${EDITS}_gps${MODE}_lam${TAG}_n${NSEQ}"
done

echo
echo "=== done. Next:"
echo "    1. IDENTITY: diff the lambda=0 rows against the existing pilot —"
echo "       steering_diffmean_hydro_beam_e${EDITS}_n10 (§17.4). Must match byte-for-byte."
echo "    2. fold each arm:  sbatch scripts/launchers/submit_fold.sh \$GLP_RUNS_ROOT/<run>/steering_diffmean_hydro_beam_e${EDITS}_gps${MODE}_lam*"
echo "    3. compare at MATCHED EFFICACY, never matched budget (§47.1)."
