#!/bin/bash
#SBATCH --job-name=glp-gpss-beam
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# GPS-S (§53): does a per-SUBSTITUTION property term break the beam's efficacy ceiling?
#
#   score[k,a] = dPLL[k,a]/T + lambda*z(term_k) + mu*z(sign*(w[a]-w[x_k])) + Gumbel
#
# WHY THIS AND NOT A SIXTEENTH SITE RULE. §52 localised the beam's ceiling in the
# ACCEPTANCE, not the push: alpha saturates by alpha=3 (20x buys +0.08), so the steered
# marginals are proposing substitutions and dPLL is vetoing them. Every term tried on this
# branch is per-POSITION -- fifteen Gibbs selectors (§42.1, §45) and both beam density
# modes (§47.2-3) -- and the beam docstring says so of its own: "re-ranks WHERE to edit and
# never WHICH substitution to make." This is the first term on the untouched axis, and it
# costs NO extra forward pass (the weights are exact for a compositional property), against
# the density term's measured +18.3%/cell (§50).
#
# STAGE 1, WHICH IS WHAT THIS SCRIPT RUNS. §53.1's hard bound 9*E/L says E=10 CANNOT reach
# Gibbs's +2.27 whatever mu does (ceiling 0.642; E>=35 required even for a pure property
# optimiser with no likelihood term at all). So this is NOT the matched-efficacy comparison
# against Gibbs -- that is stage 2, at E=50, and it runs only if stage 1 passes.
# Stage 1's preregistered question is the MECHANISM:
#
#   does mu raise the beam's fraction-of-ceiling above 9.4%?
#
# 9.4% is the measured baseline at E=5/10/25 -- three independent cells agreeing to the
# digit -- and it is the quantity that isolates the acceptance from the edit budget, i.e.
# exactly the confound §47.1 named as GPS-D's kill condition.
#
# THE BAR, preregistered in §53.2 before any cell ran: at matched efficacy against the
# PLAIN beam, GPS-S must cost less foldability per unit efficacy than the E axis's
# 37 pLDDT/unit (§52.3, measured E=5->50). At or above 37 it lands on the same curve and
# dies exactly as the composite lambda (§39.1), nu (§40), GPS-2 (§43), GPS-R and GPS-I
# (§45) did -- against the chord between its own parents.
#
# READ THE DEGENERACY GATE AS AN OUTCOME. GPS-S has no prior in it, so poly-Leu is its
# failure mode by construction. Quote gated AND ungated and report the gate's fraction;
# never filter on it (§13 findings 4 and 6).
#
# mu=0 IS NOT RE-RUN AT FULL n. `steering_diffmean_hydro_beam_e10_gpso_identity` is
# byte-identical to §17.4's pilot (§50, 480/480) and was folded 2026-10-28 alongside the
# lambda cells, so a fresh-fold mu=0 arm is already on disk at these exact settings. What
# this script DOES run is a mu=0 identity cell AT FULL n, because §43/§50 are the precedent
# for checking an inertness argument instead of making it: GPS-2's first version passed
# every property-mean sanity check while diverging from round 1, since the candidate set
# was right and its ORDER was not. By construction mu=0 cannot leak (use_prop is False and
# the term is added after the Gumbel draw, touching no RNG) -- precisely the kind of claim
# that gets checked rather than asserted.
#
# IT MUST BE FULL n, AND --max-heldout CANNOT BE USED TO MAKE IT CHEAP. Learned the
# expensive way: the first version of this script ran the smoke with --max-heldout 2 and
# the check failed on 22 of 24 cells, which looked like a leak and was not. `sample_id` is
# a running counter over rows written (`run_steering.py:3126`) and the per-generation seed
# is `seed * 1_000_003 + sample_id`, so the seed depends on a row's POSITION IN THE OUTPUT
# ORDER, not on which protein it is. Shrinking the held-out set renumbers every row and
# the sequences cannot match a full-n parent however inert the new term is. This is also
# why §50's identity cell worked: `--n-sequences` was a no-op, so it ran at full n by
# accident.
#
# COST, from §50's measured 38m31s for one E=10 cell with no density forward (GPS-S adds no
# forward either, so the same number applies): identity smoke ~4 min + 4 cells ~2h34 =
# OVER THE 2h WALL. The last arm or two will be cut. Nothing is wasted: each cell is its
# own --exp-name and run_steering skips completed cells, so resubmitting the identical
# command finishes the sweep. Keep the leaf names stable across resubmissions or a resumed
# job writes to a fresh dir and redoes finished work.
#
#   GLP_MUS          mu values to sweep (default 1,2,4,8)
#   GLP_PROPERTY     steered property; must be COMPOSITIONAL (default gravy).
#                    instability is refused at parse time -- a dipeptide sum has no
#                    per-residue weight. charge IS allowed here even though `gain` refuses
#                    it: the terminal terms cancel in a substitution delta (§53).
#   GLP_SKIP_IDENTITY=1  skip the mu=0 identity cell (full n; it is the blocking check)
#   GLP_MAX_HELDOUT  cap starts per direction (default: unset = all 20, 40 inits, 480 rows)
#   GLP_EDITS        edit budget E (default 10 = stage 1; stage 2 is 50)
#
# Submit from the repo root:
#   sbatch launchers/submit_gpss_beam.sh
#   GLP_MUS=4 GLP_EDITS=50 sbatch launchers/submit_gpss_beam.sh      # stage 2
#
# Folding is a separate stage in its own Python 3.12 venv afterwards (submit_fold.sh).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source launchers/env_mn5.sh

# Not the _steering_crg config: its output_dir is owned by crg562661 and run_steering dies
# in out_dir.mkdir before any compute (§50, job 48143915). The d24 config's output_dir is
# ours; --eval-dir is passed explicitly, which is the only thing the crg config added.
CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The canonical shared contrast every beam cell on disk used. Holding it fixed is what
# makes "only the edit score changed" true.
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro/gravy_contrast.json}"

ALPHAS="${GLP_ALPHAS:-0,0.257,1}"
# NSEQ is a NAME TAG ONLY, not a count (--n-sequences is ignored for Exp B,
# run_steering.py:2694). It is baked into the leaf and must stay stable across
# resubmissions. The real start count is MAX_HELDOUT (unset = all).
NSEQ="${GLP_NSEQ:-10}"
MAX_HELDOUT="${GLP_MAX_HELDOUT:-}"
EDITS="${GLP_EDITS:-10}"
WIDTH="${GLP_BEAM_WIDTH:-5}"
PROPERTY="${GLP_PROPERTY:-gravy}"
MUS="${GLP_MUS:-1,2,4,8}"

run_arm () {   # $1 = mu, $2 = exp-name, $3 = max-heldout override ("" = use MAX_HELDOUT)
  local HELD="${3:-$MAX_HELDOUT}"
  echo
  echo "=== GPS-S arm: mu=$1, property=$PROPERTY, heldout=${HELD:-all}, E=$EDITS, B=$WIDTH  -> steering_$2"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$2" \
    --property "$PROPERTY" \
    --alphas "$ALPHAS" \
    --alpha-mode relative \
    ${HELD:+--max-heldout "$HELD"} \
    --decoder beam \
    --n-edits "$EDITS" \
    --beam-width "$WIDTH" \
    --beam-prop-mu "$1" \
    --contrast "$CONTRAST" \
    --eval-dir "$EVAL_DIR" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt"
}

# The identity cell, at FULL n and with MAX_HELDOUT explicitly overridden to empty: see
# the header. A subset cannot reproduce a full-n parent, because the seed is keyed on row
# order. It costs a full cell (~38 min) and that is not optional.
if [ "${GLP_SKIP_IDENTITY:-0}" != "1" ]; then
  run_arm 0 "beam_e${EDITS}_gpss_identity" ""
fi

for MU in $(echo "$MUS" | tr ',' ' '); do
  # mu goes in the leaf: RunLogger keys its metrics/figures redirect on the leaf alone, so
  # a shared name makes each arm silently clobber the previous one's metrics and figures
  # (CLAUDE.md, the Exp B naming rule).
  TAG="$(echo "$MU" | tr -d '.')"
  run_arm "$MU" "beam_e${EDITS}_gpss_mu${TAG}_n${NSEQ}"
done

LEAF_PROP="$(python -c "
import sys; sys.path.insert(0, 'scripts')
import _bootstrap
from glp_plm.eval.steering_properties import get_property
print(get_property('$PROPERTY').leaf)")"

echo
echo "=== done. Next, in order:"
echo "    1. IDENTITY (§53.2, blocking): the mu=0 smoke's rows must match the pilot"
echo "       byte-for-byte on their 2 shared inits —"
echo "       (scripts/check_beam_identity.py was removed 2026-12-21; recover it from git"
echo "        history, or compare the two CSVs directly)"
echo "       paths:"
echo "         --new  \$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/steering_diffmean_${LEAF_PROP}_beam_e${EDITS}_gpss_identity_h2 \\"
echo "         --parent \$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_beam_e${EDITS}_n10"
echo "       A mismatch means the term leaks into the no-op arm and NOTHING below is"
echo "       interpretable."
echo "    2. fold every mu arm (separate venv):"
echo "       sbatch launchers/submit_fold.sh \$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/steering_diffmean_${LEAF_PROP}_beam_e${EDITS}_gpss_mu*"
echo "    3. analyse against the PREREGISTERED bar, not a fresh one: fraction-of-ceiling"
echo "       vs 9.4%, and 37 pLDDT per unit efficacy (§53.2). Per-alpha, never pooled"
echo "       (§51.1). Gate as an outcome, gated and ungated both."
echo "    4. stage 2 (E=50) ONLY if stage 1 clears the bar."
