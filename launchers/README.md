# MN5 (BSC) launchers

SLURM job launchers for the `esm8m_h100.yaml` spine (PLAN §8/§9, §11 "W2 cluster"
section) on MareNostrum 5. Verified against this account on 2026-07-27:
account `bsc70`, GPU partition `acc` (H100 nodes, 4 GPU/node, `acc_bsccs`/`acc_debug`/
`acc_interactive` QOS), CPU partition `gpp` (`gp_bsccs`/`gp_debug` QOS). Python
3.11.5-gcc and CUDA 11.8-12.8 modules are available under `/apps/ACC/modulefiles`.

## One-time setup

Five steps, each **run once per account** (not per run/job). When done, skip straight to [Running the pipeline](#running-the-pipeline) —
`env_mn5.sh` (sourced by every `submit_*.sh`) activates the existing venv
automatically.

1. **Submodules.** A plain `git clone` leaves `InterPLM/`/`generative_latent_prior/`
   empty (`ModuleNotFoundError: No module named 'interplm'` otherwise):
   ```bash
   git submodule update --init --recursive
   ```

2. **`launchers/cluster.env`** (gitignored, per-user). Three exports, then
   create the two directories:
   ```bash
   export GLP_DATA_ROOT=/gpfs/scratch/bsc70/$USER/glp-prot-data    # ~28TB, periodically purged
   export GLP_RUNS_ROOT=/gpfs/projects/bsc70/$USER/glp-prot-runs   # ~860GB group-wide, durable
   export GLP_VENV=/home/bsc/bsc070332/envs/glpprot_venv           # YOUR venv; this path is bsc070332's
   mkdir -p "$GLP_DATA_ROOT" "$GLP_RUNS_ROOT"
   ```
   `GLP_VENV=none` is also valid: it means "no venv, the job brings its own Python",
   which is what the container-based conditional-flow launchers set for themselves.
   *Why not `$HOME`:* only ~80 GB quota total — `torch` + pip's cache alone can
   blow through it, and the failure mode is a confusing half-installed `pip` error
   rather than a clear "disk full". (This account's `GLP_VENV` is actually still
   under `$HOME` at `~/envs/glpprot_venv` — pre-dates this guidance; fine to leave,
   just don't copy that path for a new account.)

3. **Venv** (login node, needs internet). If `$GLP_VENV` already exists:

   ```bash
   source launchers/env_mn5.sh
   ```
   Otherwise:
   
   ```bash
   module load intel impi mkl hdf5 python/3.11.5-gcc cuda/12.4
   python -m venv "$GLP_VENV"
   source "$GLP_VENV/bin/activate"
   pip install --upgrade pip
   PIP_CACHE_DIR="$GLP_DATA_ROOT/pip_cache" pip install -r requirements.txt
   ```
4. **Model + SAE weights** (login node, needs internet; small — ESM-2-8M + the
   released InterPLM SAEs, not UniRef50). Lands in `$GLP_RUNS_ROOT/hf_cache`:
   ```bash
   launchers/prefetch_weights.sh
   ```
   Jobs run with `HF_HUB_OFFLINE=1` (set in `env_mn5.sh`), so this is what they
   read from.

5. **Swiss-Prot data** (login node, needs internet). Labeled eval slice + unlabeled
   training slice, shared across every run/config (same REST query → same result,
   so no `--config` needed). Needs the venv active and `GLP_DATA_ROOT` set — already
   true if you're continuing the same shell from step 3, otherwise `source
   launchers/env_mn5.sh` first:
   ```bash
   python scripts/prefetch_data.py --n-seqs 200000 --n-prot 20000
   ```
   `--n-seqs`/`--n-prot` are baked into the output filenames — match whatever
   you'll later pass `submit_extract_activations.sh`/`submit_build_swissprot_eval.sh`,
   or this just warms the cache without being used. Add `--with-uniref50` to also
   pull the full ~12 GB UniRef50 FASTA into `$GLP_DATA_ROOT/uniref50/` — an explicit
   go-ahead per `CLAUDE.md`; nothing consumes it yet (`producer_consumer.py` is
   still a stub), this just pre-lands it.

## Storage layout

By design, `runs/<run>/` is a plain local directory in the repo holding only the
lightweight output artifacts. Everything large or checkpoint-like is
redirected to cluster storage by `glp_plm.utils.resolve_storage_dir` (per-run) or
`resolve_shared_dir` (shared across runs), called from inside each pipeline script
itself (not a separate setup step, so it happens automatically no matter which
script runs first). **Check `runs` isn't itself a symlink on your account first**
(`stat runs`) — on this account it turned out to be `runs -> $GLP_RUNS_ROOT`
wholesale (predates this doc), which collapses the two trees below into one, so
e.g. `checkpoints/` shows up "under `runs/`" too despite the "NOT symlinked" notes
below. Harmless (same data, reachable either path).

```
$GLP_DATA_ROOT/
├── swissprot/                       # SHARED — same REST pull regardless of run
│   ├── swissprot_annotated_eval_<n_prot>.tsv
│   └── train_slice_<n_seqs>.fasta
└── <run>/
    ├── train_store/                 # NOT symlinked under runs/ (see below)
    └── swissprot/processed/         # NOT symlinked under runs/ (see below)
                                        # embedded eval shards — per-run (model+layer
                                        # specific), unlike the raw TSV/FASTA above

$GLP_RUNS_ROOT/
├── hf_cache/                        # SHARED — ESM-2 + SAE weights
└── <run>/
    ├── checkpoints/                 # NOT symlinked under runs/ (see below)
    ├── metrics/                     -> runs/<run>/metrics    (symlink)
    ├── figures/                     -> runs/<run>/figures    (symlink)
    ├── launches.jsonl              # one row per launch attempt (the ledger)
    └── launches/<job_id>/          # per-attempt ephemera, grouped by job id
        ├── launch.txt              #   submit args + `scontrol show job` allocation
        ├── stdout.log  stderr.log  #   copy of Slurm's job output, made on exit
```

A run can be launched more than once — a timeout/crash is resubmitted and
`train_glp.py` auto-resumes from its checkpoint, so those attempts are **one run**,
not several. Their shared state (`checkpoints/`, `metrics/`, `train_store/`) is
per-run and must not be split by job id (resume depends on the next job finding the
previous job's `glp_ckpt.pt`). Only the per-attempt ephemera — the launch manifest
and Slurm's `.out`/`.err` — is grouped under `launches/<job_id>/` (via
`record_launch` in `env_mn5.sh`), with a `launches.jsonl` ledger giving a one-glance
history of every attempt (job id, TimeLimit, QOS, submit args, git commit). For a
genuinely *separate* experiment (different seed, independent training) use a distinct
`output_dir` — that, not a job-id subfolder, is the run-identity boundary.

The raw Swiss-Prot TSV/FASTA are identical for any run pulling the same
`--n-prot`/`--n-seqs`, so they live once under `$GLP_DATA_ROOT/swissprot/` (keyed by
that count in the filename) rather than duplicated per-run — same idea as
`$GLP_DATA_ROOT/uniref50/`. The *embedded* eval store (`processed/`, per-AA labels
aligned to activations at this run's model+layer) is run-specific and stays
redirected under `$GLP_DATA_ROOT/<run>/swissprot/processed/` — it is NOT
preprocessed anywhere under `$GLP_RUNS_ROOT`.

Checkpoints (`glp_final.pt`, `glp_ckpt.pt`, `rep_statistics.pt`), the activation
store, and the embedded Swiss-Prot eval shards are all data-sized and **not**
symlinked under `runs/` at all — they live only at `$GLP_RUNS_ROOT/<run>/checkpoints/`
/ `$GLP_DATA_ROOT/<run>/train_store/` / `$GLP_DATA_ROOT/<run>/swissprot/processed/`,
reached directly (`--ckpt`/`--scaler`/`--store-dir`/`--eval-dir` on the relevant
scripts if you need to point at one explicitly). Only `metrics/`/`figures/` — small
and worth browsing — get the local symlink.

An existing real (non-symlink) directory at any of these paths is left alone with a
warning instead of being clobbered.

**Reusing one activation store across many runs (scaling/architecture grids).** The
store depends only on the *data* (model, layer, sequences, seed, count) — not on the
GLP architecture (`n_blocks`) or `batch_size` — so a depth/batch grid over identical
activations should share one store, never re-extract per cell. Set `data.store_dir` in
each grid config to an existing store (absolute, or relative to `$GLP_DATA_ROOT`, e.g.
`uniref50_500m/train_store`); `train_glp`/`eval_generation` read from there instead of
the per-run default (CLI `--store-dir` overrides). `extract_activations` ignores it and
always writes the per-run store, so a shared store is never overwritten by an accidental
re-extract. This replaces the older hand-made per-run `train_store` symlink.

The **labeled Swiss-Prot eval store** works the same way via `data.eval_dir`. It depends
only on model+layer+n_prot (not the GLP run), so many runs share one prebuilt
`.../swissprot/processed` (shards + labels + `frozen_concepts.json`), e.g.
`data.eval_dir: uniref50_100m/swissprot/processed`. `freeze_concepts`/`run_probing` read
from there (CLI `--eval-dir` overrides); `build_swissprot_eval` always writes the per-run
store. When either field is set, `submit_pipeline.sh` **skips the corresponding stage**:
`store_dir` skips extract (2/7), `eval_dir` skips build (1/7) and freeze (5/7). (Both live
on scratch, which is periodically purged — a purge means one rebuild, not per-run.)

## Conditional-flow training (crossflow / unisteer / steerfields)

`submit_train_crossflow.sh` and `submit_train_steerflows.sh` run **inside a Singularity
image**, not `$GLP_VENV`: they set `GLP_VENV=none`, which tells `env_mn5.sh` to skip venv
activation and use the image's own Python. That image carries dependencies the project
venv does not have (`x-transformers`, needed by `glp_plm/model/mmdit.py`); its full freeze
is `singularity/requirements-freeze.txt` and `singularity/mn5_cu1232_glp.def` rebuilds it.

### The two ways to launch, and where the logs go

Both put the logs under `<commit hash>/slurm_output/`; only the root differs, so a log is
always next to the code that produced it.

**1. HPAI autolauncher** (`.gitlab-ci.yml`, stages build → transfer → launch → monitor).
The launch *is* a commit whose message carries the command, pushed to the GitLab remote:
```bash
git commit --allow-empty -m "LAUNCH_MN5_ACC <sbatch launchers/submit_train_steerflows.sh> <why>"
git push <gitlab-remote> main
```
The CI transfers the whole tree to `/gpfs/projects/bsc70/pipelines/glp-prot/<hash>/` and
submits from inside it, which is why every launcher's `#SBATCH --output` may be a
*relative* `slurm_output/out.txt` and still land in the right place. The target account
and SSH key are CI variables of the **GitLab project**, not of this repo: check
`LAUNCH_TARGET_USERNAME` in `.gitlab-ci.yml` to see whose account a push will submit under.

**2. By hand, from the working copy** — `launchers/glp_sbatch.sh` in place of `sbatch`:
```bash
launchers/glp_sbatch.sh launchers/submit_train_steerflows.sh configs/esm8m_h100_steerfields.yaml
```
It resolves `<hash>` from `HEAD` (suffixed `-dirty` if the tree is modified, so logs are
never filed under a commit that cannot reproduce them), creates
`$GLP_RUNS_ROOT/<hash>/slurm_output/`, and exports `SBATCH_OUTPUT`/`SBATCH_ERROR`, which
`man sbatch` documents as overriding a batch script's own options. One wrapper therefore
redirects all 60 launchers without editing any of them. Plain `sbatch` still works and
falls back to each launcher's own directive.

Configs: `configs/esm8m_h100_{crossfm,unisteer,steerfields}.yaml` and
`configs/esm8m_crossfm_eval.yaml`, the last one inheriting from the first via `_base_:`
(resolved by `glp_plm/config.py`, relative to the config's own directory).

## Running the pipeline

Submit from the repo root. Every launcher takes `configs/esm8m_h100.yaml` — the single
canonical config, see Config unification below — as its default first arg, and sources
`launchers/env_mn5.sh`, which loads the module stack, activates the repo venv, and
points `HF_HOME` at `$GLP_RUNS_ROOT/hf_cache`. The per-run storage split above is
handled separately, inside each pipeline script.

**One job, all seven stages** (`submit_pipeline.sh`) is the default way to run this —
sequential plain `python` calls inside a single `sbatch` job, not seven separate
submissions:
```bash
sbatch launchers/submit_pipeline.sh [config] [n_seqs] [n_prot] \
    [min_required_instances] [n_samples] [metric] [n_shards_per_split]
```
This exists (replacing an earlier version that called `sbatch` seven times with
`--dependency=afterok`, and the one-off `run_mid_replicate.sh`, both retired
2026-07-29) because MN5 is congested enough that `acc_debug` is the QOS that actually
gets a job started, and `acc_debug` rejects a second job from the same user while one
is still queued — a seven-job fan-out doesn't work under it even with dependencies,
since all seven sit in the queue immediately on submission. One job sidesteps that.
`acc_debug` is also time-capped, though (the script defaults to the same 2h that
worked for `run_mid_replicate.sh` at 10M activations) — for a real 100M+ run, override
QOS/time, e.g.:
```bash
sbatch --qos=acc_bsccs --time=1-00:00:00 launchers/submit_pipeline.sh \
    configs/esm8m_h100.yaml 5000000 20000
```
Reserve the `acc_debug` default for smoke tests at small `n_seqs`.

`build_swissprot_eval` must run before `extract_activations` (not just "run
individually in any order") — the latter's `--exclude-from` needs the former's eval
TSV to keep training/eval disjoint (PLAN §9/§10). Running them out of order, or
`extract_activations` alone without having prefetched/built the eval TSV first,
silently trains on the eval set.

**Per-stage launchers** are still there if you want to rerun just one stage (e.g. after
a crash) without repeating the whole chain — each is its own `sbatch` job, `acc_bsccs`
by default:
```bash
sbatch launchers/submit_build_swissprot_eval.sh      # labeled Swiss-Prot eval store
sbatch launchers/submit_extract_activations.sh       # unlabeled GLP training store
sbatch launchers/submit_train_glp.sh                 # flow-matching training
sbatch launchers/submit_eval_generation.sh           # FD / PCA — Gate G2
sbatch launchers/submit_freeze_concepts.sh           # §7 fairness: freeze BEFORE probing
sbatch launchers/submit_run_probing.sh               # Deliverable 2 (add "f1" arg for F1)
sbatch launchers/submit_make_report.sh               # re-render figures
```
These still chain fine with `--dependency=afterok` one at a time if you're not on
`acc_debug` (e.g. `acc_bsccs`, which does allow multiple queued jobs).

**Probing extras** (GLProt probing spec: continuous-property probing, the
nonlinearity falsification test, and Part 7 output assembly — `probe_continuous.py`,
`test_nonlinearity.py`, `make_probing_outputs.py`, on top of `run_probing.py`) follow
the same one-job pattern as the main pipeline, via `submit_probing_pipeline.sh`,
rather than a separate per-stage launcher for each — `acc`/`acc_bsccs` congestion
(2026-08-17) made a 3-job `--dependency=afterok` chain for these impractically slow
to even start, and unlike the main pipeline's per-stage launchers (each independently
useful — rerun training, rerun just the FD gate, etc.), these three have no track
record of standalone use, so bundling them is not a loss of flexibility:
```bash
sbatch launchers/submit_probing_pipeline.sh [config] [eval_dir] [ckpt] [scaler] \
    [n_shards_per_split] [max_proteins]
```
`eval_dir`/`ckpt`/`scaler` override the config's own defaults — needed when reusing a
checkpoint whose output_dir was renamed after training, or a shared eval store built
under a different run (see the script's header). `run_probing.py` itself keeps its
own `submit_run_probing.sh` launcher above (proven standalone use: AUC vs F1 reruns).

Leakage verification (`verify_no_leakage.py` — exact-sequence check between a
training manifest and every eval protein, PLAN §7 `⚠ FAIRNESS`) is its own launcher,
`submit_verify_no_leakage.sh`, since its natural point in the workflow is right after
`extract_activations.py`, independent of any particular probing run; `run_probing.py`
and `probe_continuous.py` also run this gate automatically by default.

### Config unification (2026-07-29)

There used to be three near-identical configs (`mid_mn5.yaml`, `uniref50_100m.yaml`,
and this one) differing only in data source/scale/output_dir. `mid_mn5.yaml` (and its
`run_mid_replicate.sh` launcher) proved the cluster launchers reproduce the local
`local_clean` result at 10M Swiss-Prot activations — done, job 43929721, 2026-07-28 —
so both are retired. `configs/esm8m_h100.yaml` is now the single canonical config and
carries the next step forward: real UniRef50 at 100M activations. See its header
comment for what changed and why (still fp32/precache — bf16/streaming aren't
implemented yet).

That run completed 2026-07-29 (job 43965559, `runs/uniref50_100m/`): loss and probing
AUC both improved over `local_clean`, but the FD generation-quality ratio (3.79x vs
1.55x) needs verification before trusting it as a regression — the real-vs-real FD
lower bound shrank 5.6x on UniRef50, so the absolute FD gap actually got smaller even
though the ratio got worse. See `runs/uniref50_100m/run_summary.md` for the numbers.

To train on **100M activations pooled from a 5M-sequence UniRef50 reservoir sample**
(matching InterPLM's own SAE training distribution, PLAN line 95):
```bash
# one-time, needs internet (login node) — ~12 GB compressed, per CLAUDE.md's
# "ask before large downloads" rule; only needed once, shared across runs
source launchers/env_mn5.sh
python scripts/prefetch_data.py --n-seqs 200000 --n-prot 20000 --with-uniref50

# then queue the pipeline as one job — 5,000,000 = the sequence pool size (--n-seqs,
# reservoir-sampled by read_fasta_slice down to whatever n_train_activations needs),
# 20000 = --n-prot for the eval set; override qos/time since 2h/acc_debug won't cover
# a 100M-activation run end-to-end (see above)
sbatch --qos=acc_bsccs --time=1-00:00:00 launchers/submit_pipeline.sh \
    configs/esm8m_h100.yaml 5000000 20000
```

Override QOS/time/account per submission with normal `sbatch` flags, e.g.:
```bash
sbatch --qos=acc_debug --time=00:30:00 launchers/submit_train_glp.sh configs/esm8m_h100.yaml
```

## Smoke-testing without waiting on a big pull

The canonical config's `data.train_fasta: uniref50` reads from the local UniRef50 pull
via reservoir sampling (`read_fasta_slice`), which needs `uniref50.fasta.gz` prefetched
first (`prefetch_data.py --with-uniref50`, one-time, ~12 GB — see one-time setup step
5). A small `--n-seqs` still does a full pass over that file (reservoir sampling is
one-pass but not proportional-cost), so it saves you the download/rate-limit risk and
lets you exercise the full pipeline end-to-end on a tiny store — not a fast scan:

```bash
source launchers/env_mn5.sh   # activates the venv
python scripts/prefetch_data.py --n-seqs 500 --n-prot 2000 --with-uniref50
sbatch --qos=acc_debug --time=00:30:00 launchers/submit_extract_activations.sh configs/esm8m_h100.yaml 500 2000
```

To smoke-test the *original* Swiss-Prot-REST training path instead (fast — a live
UniProt REST call, paginated, skipped if the destination FASTA already exists), point
at a config with `data.train_fasta: null` — there is no such config checked in right
now (the canonical one uses real UniRef50); copy `configs/esm8m_h100.yaml` and flip
that one field if you need this path exercised.

## Known gaps (don't be surprised)

- **Every job's Slurm `.out`/`.err` goes to `/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/`**,
  never the repo root (changed 2026-12-21; the 1000 logs that had piled up in the root
  were moved there). The path is hard-coded in all launchers' `#SBATCH --output/--error`
  (they cannot expand variables) and mirrored as `GLP_SLURM_LOG_DIR` in `env_mn5.sh`;
  change both together. For launchers that call `record_launch`, its EXIT trap also
  **copies** the two files into `runs/<run>/launches/<job_id>/{stdout.log,stderr.log}`.
  It used to `mv` them out of the submit dir, so a job without `record_launch` (or a
  failed trap) left its logs in the repo root; now the canonical copy stays in
  `slurm_logs/`, epilog lines included. The two `cp`s are independently guarded
  (`{ …; } 2>/dev/null || true`), the fix for job 43929721's stranded `.err` under
  `set -e` (2026-07-28).
- **The group's commit-launch pipeline lives in the same tree.** Each
  `/gpfs/projects/bsc70/pipelines/glp-prot/<commit>/` is a snapshot of the repo at one
  commit, made by a commit whose message is `LAUNCH_MN5_ACC <sbatch …> <description>`
  (see its `job_info.yaml`: job id, commit, launch command). The trigger is not in this
  repo's git history or remote, so ask whoever runs it (the existing snapshots are
  `bsc070459`'s) before relying on it. A snapshot job also writes its `.out`/`.err` to
  `slurm_logs/` (same `#SBATCH` lines); its own `slurm_output/` is the pipeline
  runner's output, not the job's.
- **`extract_activations.py` doesn't truly *stream* UniRef50 (as in, unbounded, off a
  live source) yet.** `data.train_fasta: uniref50` (the canonical config's setting)
  does work today — it reservoir-samples `--n-seqs` sequences out of a **local**
  prefetched `uniref50.fasta.gz` (`read_fasta_slice`), one pass, capped at
  `n_train_activations` activations. What's still a stub is
  `glp_plm/data/producer_consumer.py` — true producer-consumer streaming that would
  let a run exceed what fits precached on scratch (PLAN §6.1/§9 W2). 100M activations
  (64 GB fp16) fits fine precached; going past a few hundred M will need that
  implemented — check with whoever's driving the paper before assuming otherwise.
- **UniRef50 is not downloaded by anything here.** Per `CLAUDE.md`, that's an
  "ask first" large download (~12 GB compressed) — `prefetch_weights.sh`
  deliberately does not fetch it.
- **Steering runs through `submit_steering.sh`** (`run_steering.py`, Exp B), folding
  through `submit_fold.sh` / `submit_fold_many.sh`. Meta-neuron autointerp is the
  `submit_autointerp_*.sh` family; the old `auto_interp_metaneurons.py` stub is gone.
- **`train_glp.py` checkpoints and auto-resumes.** It writes a periodic
  `checkpoints/glp_ckpt.pt` ({model, optimizer, step, total_steps, history}) every
  2000 steps, atomically (temp + rename, so a SIGKILL at the QOS wall-clock cap can't
  corrupt it). Resubmitting the *same* `submit_train_glp.sh <config>` after a timeout
  auto-continues from the last checkpoint — no flag needed (pass `--restart` to force
  a fresh run; a resume whose `total_steps` disagrees with the checkpoint, i.e. a
  changed `n_train_activations`/`num_epochs`, is refused rather than run on a desynced
  LR schedule). `acc_bsccs` still caps a single job at 2 days, but the run no longer
  has to fit in one — e.g. `runs/uniref50_500m` stopped at step 174000/≈976000 and is
  resumable today. `run_probing.py` is separately resumable via
  `metrics/probing_partial*.jsonl`, independent of this.
- **The `python/3.11.5-gcc` module exports `PYTHONHOME`/`PYTHONPATH`** pointing at
  its own shared site-packages (legacy `.egg` installs of torch's deps). Left in
  place this breaks venv isolation — `pip` reports packages "already satisfied"
  there, but `.egg` dirs aren't actually importable, so `import X` still
  `ModuleNotFoundError`s. `env_mn5.sh` `unset`s both after the module load; do the
  same if you ever load modules by hand.
- **Login-node shells may have a low `ulimit -t` (CPU time) cap** (300s as of
  2026-07-28) that can kill a `pip install` mid-`torch`-build. Check `ulimit -St`;
  if hit, use `--only-binary=:all:` or install packages one at a time.
- **The login nodes HAVE GPUs, and the 300s cap is what makes them nearly useless.**
  `alogin4` carries 4x H100 64 GB, usually with one or two idle, so a 52 GB model does
  load and run there — tempting when `acc_debug` is leaked and `acc_bsccs` is an hour
  deep. It does not finish. Measured 2026-11-17: `autointerp_explain.py` with
  gemma-3-27b-it got through **11 of 20** units, then `SIGKILL` (exit 137) with no
  traceback and no kernel OOM record — ~75 s of model load plus ~20 s/unit is the 300 s
  cap almost exactly. The cap is CPU time, not wall time, and **`ulimit -Ht` is also 300**,
  so it cannot be raised from the shell (only a soft limit below the hard one can).
  Budget ~2-3 min of real work per login-node invocation, or use a compute node.
  Corollary: anything run there must checkpoint incrementally if it is to be resumable —
  `autointerp_explain.py` appends to `explanations.jsonl` and resumes from it by default
  (`--restart` to ignore), which is the only reason those 11 units were not lost.
