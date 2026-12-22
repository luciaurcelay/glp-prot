# GLP-Prot

Porting the **Generative Latent Prior (GLP)** — a diffusion "meta-model" of neural
activations (Luo et al., 2026) — from LLM activations to **protein-LM (ESM-2)
activations**, reusing **InterPLM**'s released SAEs + Swiss-Prot pipeline as the
substrate.

The GLP is a *density model of activation space*: it scores how typical an activation is
(its flow-matching loss) and maps an off-distribution activation back toward the data
manifold (SDEdit). We ask what that is good for — reading representations
(interpretability) and changing them (steering).

**Venue.** The workshop paper is accepted (Interpretability for Discovery, NeurIPS 2026);
the work is now being extended to an ICML main-track submission — `docs/main_icml.tex`,
plan in `docs/icml_extension_plan.md`.

## Where to look
- **`CLAUDE.md`** — the working rules: repo layout, guardrails, and what is known about
  steering before you run any of it. Written for an agent, useful to anyone.
- **`launchers/README.md`** — running on MN5: one-time setup, per-stage launchers,
  storage layout, and the cluster gotchas that have each broken something here.
- **`docs/PLAN.md`** — the original spec and the W1–W4 checklist (history from §9 on).
- **`docs/steering_history.md`** — the live lab notebook, 85 numbered sections.
- **`docs/gps.md`** — GPS, the steering method: algorithm, every variant, measurement rules.
- **`docs/INTERPLM_MAP.md`** — what to call in the InterPLM/GLP clones (`file:line`).
- **`runs/<run>/run_summary.md`** — per-run write-up (`runs/` is gitignored).
- **`glp_plm/README.md`** — the package layout.

## Where the two claims stand

**Probing — holds, at both hosts.** A single GLP meta-neuron isolates frozen Swiss-Prot
concepts better than an InterPLM SAE feature, an ESM feedforward neuron or the raw
residual stream. Paper `tab:probing`, mean test AUC over 110 discrete concepts: GLP
**0.903** (8M) / **0.932** (650M) against the SAE's 0.845 / 0.872, significant against
every baseline. On 10 continuous whole-sequence properties GLP leads at 8M (ρ 0.669 vs
0.602) but **not** at 650M, where the SAE is ahead (0.569 vs 0.555).

**Steering — partly.** GPS-0 (pick edit sites by the prior's density, then repair the
steered activation through the prior) moves both the property and foldability against the
Huang-style default at ESM-2-8M, but the site-selection half **does not transfer to
650M**, and no configuration reaches natural foldability: the decoding loop has a
start-independent fixed point that neither arm escapes. `docs/gps.md` states what is and
is not claimed.

Numbers here are the paper's. Do not quote the retired `local_clean` figures (0.945/0.900)
that earlier versions of this file carried — they are from a mid-scale local run that is
no longer the basis of any claim.

---

# Setup

The pipeline is **cluster-only**: training, extraction, probing and steering all run
through the SLURM launchers in `launchers/`. The local Mac PoC configs (`poc_mac.yaml`,
`local_clean.yaml`) that W1/W1.5 ran are retired, and so is the repo-local `.venv`.

## 1. Submodules and patches

`InterPLM/` and `generative_latent_prior/` are **git submodules**, not vendored code — a
plain `git clone` leaves both as empty directories. They are ground truth over the papers:

- `InterPLM/` — ElanaPearl/InterPLM (SAEs, embedder, Swiss-Prot annotation, steering).
- `generative_latent_prior/` — g-luo/generative_latent_prior (the released GLP code).

```bash
git submodule update --init --recursive
```
(`git submodule status` shows a leading `-` on an uninitialized submodule; no prefix once
it's checked out.)

Then apply our local InterPLM patches:
```bash
scripts/apply_interplm_patches.sh
```
InterPLM is pinned at upstream `ElanaPearl/InterPLM`, so we don't bump the submodule
pointer for our fixes (a SHA not on upstream would break `git submodule update` on a fresh
clone). Instead they live as patch files in `patches/` and this idempotent script applies
them to the submodule working tree — **re-run it after any `git submodule update`**, which
resets the submodule to the pinned commit and drops the patches. Currently:
`interplm-nnsight-compat.patch` adapts `interplm/sae/intervention.py` to the installed
`nnsight` API; without it, steering (`scripts/run_steering.py`) crashes during generation
with an `expand()` shape error.

## 2. Environment

InterPLM requires **Python 3.11**. On MN5 that comes from `module load python/3.11.5-gcc`,
which `launchers/env_mn5.sh` does for every job; `$GLP_VENV`'s interpreter is a symlink
into that module, so running it *without* the module loaded fails with
`libpython3.11.so.1.0: cannot open shared object file`.

**To build the venv, follow `launchers/README.md` step 3** — it is the authoritative
recipe (module load, `venv`, `pip install -r requirements.txt`) and it also covers the
quota, `PYTHONHOME` and `ulimit` traps that have each broken an install here. Don't
improvise one from this file. `requirements.txt` is the single dependency list; note the
cu118 pin and the reason for it in its header comment. `modlamp` is only needed for
continuous-property probing (aliphatic index — `glp_plm/eval/continuous_properties.py`).

### Why `interplm` is not pip-installed

We do **not** `pip install -e InterPLM`: InterPLM's `setup.py` uses `find_packages()` but
`interplm/train/__init__.py` is missing upstream, so a non-editable install drops the
whole `interplm.train` subtree (which `interplm.sae.inference` imports). Editable installs
also proved flaky (Homebrew's Python ships a `sitecustomize.py` that shadows venv site
hooks). Instead both packages go on `sys.path` explicitly:

- **Tests:** `tests/conftest.py` adds the repo root and `InterPLM/`.
- **Scripts:** each imports `scripts/_bootstrap.py` first, which adds the repo root,
  `InterPLM/`, `scripts/` and `scripts/plots/` (the last two so plots and analysis scripts
  can import each other).
- **Ad-hoc:** `PYTHONPATH="$(pwd):$(pwd)/InterPLM" $GLP_VENV/bin/python ...`

## 3. Verify

```bash
# with the module line loaded (see launchers/env_mn5.sh), from the repo root:
$GLP_VENV/bin/python -m pytest tests/ -q
```
`tests/test_hook_parity.py` is the live guard on the one invariant that must never break:
GLP trains on byte-identical activations to what the SAE saw. pytest scans the repo root,
so it aborts with `Stale file handle` if the `runs` symlink's target (scratch) is
unreachable — that is the filesystem, not a test failure.

## 4. Running the pipeline (MN5, BSC)

Never hand-run the pipeline over SSH. Default entrypoint is one job running all seven
stages sequentially:
```bash
sbatch launchers/submit_pipeline.sh configs/esm8m_h100.yaml 5000000 20000
```
Steering is `submit_steering.sh`, then `submit_fold.sh` (folding is a separate stage in
its own Python 3.12 venv — the project venv has no `esm`). See `launchers/README.md` for
the per-stage launchers and the `acc_debug` QOS caveat (time-capped, one job at a time —
override `--qos`/`--time` for a real run past smoke-test scale).

Slurm's `.out`/`.err` go to `/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/`, never
the repo root. Figures and metrics land under `runs/<name>/` (`figures/*.png`, `metrics/`,
plus a per-run `run_summary.md`). `runs/` is gitignored — results are not committed; each
run's own directory is the source of truth.

Probing is **resumable**: every `(concept, method)` is checkpointed to
`metrics/probing_partial[_f1].jsonl`, so an interruption costs one probe. Pass `--restart`
to ignore a saved checkpoint.

## Historical: Mac PoC memory notes (16 GB Mac, retired 2026-07-29)

W1/W1.5 ran locally on Apple Silicon before moving to MN5. RAM, not compute, was the local
ceiling there: 10M activations = 6.4 GB fp16 was comfortable, 25M = 16 GB was not. The
code-level fix (stream to a memmap instead of accumulating in RAM) is a permanent property
of `ActivationStore`, not a Mac-only workaround, so it still holds on cluster; only the
MPS-cache-clearing habit was Mac-specific.
