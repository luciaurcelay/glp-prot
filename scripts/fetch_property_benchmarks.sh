#!/usr/bin/env bash
# Fetch the two measured references the proxy properties are validated against.
#
#   meltome  -- Meltome Atlas melting temperatures, via the FLIP benchmark's
#               pre-clustered splits (sequence, target Tm in C, train/test).
#               Jarzab et al., Nat Methods 17:495-503 (2020).
#   deepsol  -- DeepSol's binary soluble/insoluble benchmark (62478/6942/1999).
#               Khurana et al., Bioinformatics 34(15):2605-2613 (2018).
#
# ~126 MB total. Lands in $GLP_DATA_ROOT/benchmarks/{meltome_raw,deepsol_raw}: scratch,
# because this is bulk data that a re-download restores (cluster.env's criterion for that
# root), unlike the GPU-hours under GLP_RUNS_ROOT.
#
# Each archive is unpacked into its OWN directory and nothing is ever executed from
# inside it -- these are third-party downloads, and the DeepSol zip ships Python. We
# extract only the data files we read, not the whole archive.
#
# Needs network: run on a login node, not in a job (compute nodes are offline).
# Idempotent: skips a download whose file is already present.
#
# Usage: scripts/fetch_property_benchmarks.sh [target-dir]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${GLP_DATA_ROOT:-}" ] && [ -f "$REPO_ROOT/scripts/launchers/cluster.env" ]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/scripts/launchers/cluster.env"
fi

B="${1:-${GLP_DATA_ROOT:?set GLP_DATA_ROOT or pass a target directory}/benchmarks}"
MELT="$B/meltome_raw"
DSOL="$B/deepsol_raw"
mkdir -p "$MELT" "$DSOL"

FLIP_URL="https://raw.githubusercontent.com/J-SNACKKB/FLIP/main/splits/meltome/splits.zip"
DSOL_URL="https://zenodo.org/api/records/1162886/files/sameerkhurana10/DSOL_rv0.2-v0.3.zip/content"

echo "==> Meltome (FLIP splits) -> $MELT"
if [ ! -f "$MELT/splits/mixed_split.csv" ]; then
  [ -f "$MELT/splits.zip" ] || curl -sSL --retry 3 -o "$MELT/splits.zip" "$FLIP_URL"
  unzip -o -q "$MELT/splits.zip" -d "$MELT"
fi
wc -l "$MELT/splits/mixed_split.csv"

echo "==> DeepSol (Zenodo) -> $DSOL"
if [ -z "$(find "$DSOL" -name 'test_tgt' -print -quit 2>/dev/null)" ]; then
  [ -f "$DSOL/dsol.zip" ] || curl -sSL --retry 3 -o "$DSOL/dsol.zip" "$DSOL_URL"
  # Data files, plus the authors' DEPOSITED TRAINED MODELS (results/models/deepsol{1,2,3})
  # and the preprocessing/architecture sources needed to re-execute deepsol1 -- see
  # glp_plm/eval/deepsol_published.py. We do not extract or run their Python; the port
  # reads the HDF5's own stored architecture.
  unzip -o -q "$DSOL/dsol.zip" '*/data/*_src' '*/data/*_tgt' \
      '*/results/models/*' '*/parameters.json' -d "$DSOL"
fi
find "$DSOL" -name '*_tgt' -printf '%p %s bytes\n'

cat <<EOF

Done. Benchmark root: $B
Next:
  python scripts/benchmark_property_proxies.py --out-dir runs/property_benchmarks
  python scripts/run_published_deepsol.py          # verify the deposited DeepSol1 port
  sbatch scripts/launchers/submit_train_property_oracles.sh   # ESM-2 650M oracles
EOF
