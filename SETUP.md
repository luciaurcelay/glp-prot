# Setup

The pipeline is **cluster-only**: training, extraction, probing and steering all run
through the SLURM launchers in `launchers/`. The local Mac PoC configs (`poc_mac.yaml`,
`local_clean.yaml`) that W1/W1.5 ran are retired, and so is the repo-local `.venv`.

Two things to set up, in this order:

1. **Submodules and patches** (step 0 below) — needed anywhere, cluster or laptop.
2. **The environment** — on MN5 that is `$GLP_VENV`, built once on a login node:
   **`launchers/README.md` step 3 is the authoritative recipe** (module load, `venv`,
   `pip install -r requirements.txt`), because it also covers the quota, `PYTHONHOME` and
   `ulimit` traps that have each broken an install here. Don't follow a recipe from this
   file instead; `requirements.txt` is the single dependency list.

## 0. Get the submodules

`InterPLM/` and `generative_latent_prior/` are git submodules, not vendored code — a
plain `git clone` leaves both as empty directories:
```bash
git submodule update --init --recursive
```
(`git submodule status` shows a leading `-` on an uninitialized submodule; no prefix
once it's checked out.)

Then apply our local InterPLM patches:
```bash
scripts/apply_interplm_patches.sh
```
InterPLM is pinned at upstream `ElanaPearl/InterPLM`, so we don't bump the submodule
pointer for our fixes (a SHA not on upstream would break `git submodule update` on a
fresh clone). Instead they live as patch files in `patches/` and this idempotent script
applies them to the submodule working tree — **re-run it after any `git submodule
update`**, which resets the submodule to the pinned commit and drops the patches.
Currently: `interplm-nnsight-compat.patch` adapts `interplm/sae/intervention.py` to the
installed `nnsight` API; without it, steering (`scripts/run_steering.py`) crashes during
generation with an `expand()` shape error.

## Python

InterPLM requires **Python 3.11**. On MN5 that comes from `module load python/3.11.5-gcc`,
which `launchers/env_mn5.sh` does for every job; `$GLP_VENV`'s interpreter is a symlink
into that module, so it fails with `libpython3.11.so.1.0: cannot open shared object file`
if you run it without the module loaded. Dependencies: `requirements.txt` (note the
cu118 pin and the reason for it, in its header comment). `modlamp` is only needed for
continuous-property probing (aliphatic index — `glp_plm/eval/continuous_properties.py`).

## Making `interplm` and `glp_plm` importable

We do **not** `pip install -e InterPLM`: InterPLM's `setup.py` uses `find_packages()`
but `interplm/train/__init__.py` is missing upstream, so a non-editable install drops
the whole `interplm.train` subtree (which `interplm.sae.inference` imports). Editable
installs also proved flaky (Homebrew's Python ships a `sitecustomize.py` that shadows
venv site hooks).

Instead, both packages are put on `sys.path` explicitly:
- **Tests:** `tests/conftest.py` adds the repo root and `InterPLM/`.
- **Scripts:** each imports `scripts/_bootstrap.py` first, which adds the repo root,
  `InterPLM/`, `scripts/` and `scripts/plots/` (the last two so plots and analysis
  scripts can import each other).
- **Ad-hoc:** `PYTHONPATH="$(pwd):$(pwd)/InterPLM" $GLP_VENV/bin/python ...`

## Verify

```bash
# with the module line loaded (see launchers/env_mn5.sh), from the repo root:
$GLP_VENV/bin/python -m pytest tests/ -q
```
`tests/test_hook_parity.py` is the live guard on the one invariant that must never
break: GLP trains on byte-identical activations to what the SAE saw. pytest scans the
repo root, so it aborts with `Stale file handle` if the `runs` symlink's target (scratch)
is unreachable — that is the filesystem, not a test failure.

## Running the pipeline (MN5, BSC)

Never hand-run the pipeline over SSH. Default entrypoint is one job running all seven
stages sequentially:
```bash
sbatch launchers/submit_pipeline.sh configs/esm8m_h100.yaml 5000000 20000
```
See `launchers/README.md` for the per-stage launchers, the storage layout, and the
`acc_debug` QOS caveat (time-capped, one job at a time — override `--qos`/`--time` for a
real run past smoke-test scale). Slurm's `.out`/`.err` go to
`/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/`, never the repo root.

Figures and metrics land under `runs/<name>/` (`figures/*.png`, `metrics/`, plus a
per-run `run_summary.md` write-up). `runs/` is gitignored — results are not committed to
git; each run's own directory is the source of truth.

Probing is **resumable**: every `(concept, method)` is checkpointed to
`metrics/probing_partial[_f1].jsonl`, so an interruption costs one probe. Pass
`--restart` to ignore a saved checkpoint.

## Historical: Mac PoC memory notes (16 GB Mac, retired 2026-07-29)

W1/W1.5 ran locally on Apple Silicon before moving to MN5. RAM, not compute, was the
local ceiling there: 10M activations = 6.4 GB fp16 was comfortable, 25M = 16 GB was
not. The code-level fix (stream to a memmap instead of accumulating in RAM) is a
permanent property of `ActivationStore`, not a Mac-only workaround, so it still holds
on cluster; only the MPS-cache-clearing habit was Mac-specific.
