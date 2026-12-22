#!/usr/bin/env bash
# Submit a launcher so its Slurm logs land under the project's per-commit convention,
# whichever way the job was started:
#
#   HPAI autolauncher (a commit whose message is `LAUNCH_MN5_ACC <sbatch ...>`):
#       /gpfs/projects/bsc70/pipelines/glp-prot/<hash>/slurm_output/
#     The autolauncher transfers the whole tree to that directory and submits from
#     inside it, so a launcher's own *relative* `#SBATCH --output=slurm_output/out.txt`
#     already resolves there. This wrapper is not in that path and changes nothing.
#
#   By hand, from the working copy (this wrapper):
#       $GLP_RUNS_ROOT/<hash>/slurm_output/
#     Same shape, different root -- logs stay next to the commit that produced them
#     instead of landing in the repo root.
#
# How: sbatch documents that environment variables override a batch script's own
# options (`man sbatch`, ENVIRONMENT VARIABLES: "Environment variables will override
# any options set in a batch script, and command line options will override any
# environment variables"). So exporting SBATCH_OUTPUT/SBATCH_ERROR here redirects
# every launcher without editing any of them.
#
# Usage: launchers/glp_sbatch.sh <launcher> [args...]   -- i.e. replace `sbatch` with this.
#   launchers/glp_sbatch.sh launchers/submit_train_steerflows.sh configs/esm8m_h100_steerfields.yaml

set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# GLP_RUNS_ROOT lives in cluster.env (per-user, gitignored). env_mn5.sh sources it
# inside the job; we need it here, at submit time, before the job exists.
# shellcheck disable=SC1091
[ -f launchers/cluster.env ] && source launchers/cluster.env
: "${GLP_RUNS_ROOT:?GLP_RUNS_ROOT is unset -- set it in launchers/cluster.env (launchers/README.md step 2)}"

HASH="$(git rev-parse --short=8 HEAD)"
# A submission from a modified tree did not come from that commit; say so in the path
# rather than filing the logs under a commit that cannot reproduce them.
git diff --quiet HEAD -- . ':!InterPLM' ':!generative_latent_prior' 2>/dev/null || HASH="${HASH}-dirty"

LOGDIR="$GLP_RUNS_ROOT/$HASH/slurm_output"
mkdir -p "$LOGDIR"

# %x-%j rather than the autolauncher's flat out.txt/err.txt: there, one commit is one
# launch, so a fixed name cannot collide; here the same commit can be submitted many
# times and a fixed name would overwrite the previous run's log.
export SBATCH_OUTPUT="$LOGDIR/%x-%j.out"
export SBATCH_ERROR="$LOGDIR/%x-%j.err"

echo "glp_sbatch: logs -> $LOGDIR/%x-%j.{out,err}" >&2
exec sbatch "$@"
