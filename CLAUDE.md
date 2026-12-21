# CLAUDE.md — agent onboarding for `glp-prot`

Read this first. It tells a new agent what this repo is, how it's laid out, how to run
things, and the non-negotiable rules. For the full spec read `docs/PLAN.md`; for what to
reuse from the InterPLM/GLP clones (with `file:line` pointers) read `docs/INTERPLM_MAP.md`;
for environment setup read `SETUP.md`.

## What this project is
Porting the **Generative Latent Prior (GLP)** — a diffusion "meta-model" of neural
activations — from LLM activations to **protein-LM (ESM-2) activations**, reusing
**InterPLM**'s released SAEs + Swiss-Prot pipeline as the substrate. The workshop paper
is **accepted** (Interpretability for Discovery, NeurIPS 2026); the work is now an ICML
main-track extension. Two claims: (1) GLP "meta-neurons" isolate biological concepts at
least as cleanly as InterPLM's SAE features (1-D probing on Swiss-Prot); (2) GLP as an
on-manifold prior makes SAE concept-steering produce more natural proteins.

## Ground truth (trust these over priors)
- `docs/PLAN.md` — authoritative spec (single working version, no changelog). §9 is a
  **progress checklist** — read it to see what's done.
- `docs/INTERPLM_MAP.md` — the reuse map: where to find / what to call in the InterPLM and
  GLP clones (with `file:line`), plus the live gotchas. Consult before reimplementing anything.
- The two clones are **git submodules** and are ground truth over the papers:
  - `InterPLM/` (ElanaPearl/InterPLM) — SAEs, embedder, Swiss-Prot annotation, steering.
  - `generative_latent_prior/` (g-luo/generative_latent_prior) — the released GLP code.
- Reference PDFs are in `docs/papers/` (gitignored, local only).
- **The current paper is `docs/main_icml.tex`.** Its GPS material (Algorithm `alg:gps`, the
  empty GPS subsection, the appendix GPS settings) is a placeholder — GPS means GPS-0, and
  the single GPS reference is `docs/gps.md`.

## Repo layout
```
glp_plm/            our package
  config.py         single dataclass config schema (YAML-loaded)
  data/             activation_extractor (wraps InterPLM), activation_store (memmap+scaler),
                    swissprot_labels (annotation orchestration + REST fetch), producer_consumer (W2 stub)
  model/            swiglu_block (LayerNorm + t-modulated gate; exposes meta-neuron),
                    glp (GLPDenoiser + meta_neurons()), timestep_embed
  diffusion/        flow_matching, sampler (Euler; sample / sample_on_manifold), scaler
  train/            trainer (flow-matching loop, cosine+warmup)
  eval/             frechet, pca_overlap, meta_neurons, baselines, probing_1d,
                    probing_f1, concept_selection, steering_properties (the three
                    steerable whole-sequence properties + run-CSV readers)
  experiments/      RunLogger (metrics) + figure registry + make_report (auto-renders figures)
configs/            esm8m_h100.yaml — the single canonical config (6-blk/d=320, MN5/H100,
                    fp32/precache, real UniRef50 @ 100M acts). Historical Mac PoC configs
                    (poc_mac.yaml, local_clean.yaml, mid_mn5.yaml) are retired — see its
                    header comment and launchers/README.md "Config unification".
scripts/            _bootstrap.py + one CLI per phase (§11)
  plots/            every plot_*.py (figures land in docs/figures/)
launchers/          MN5 (BSC) SLURM launchers + env_mn5.sh/cluster.env — see launchers/README.md
tests/              24 test files; test_hook_parity.py is the live parity guard
runs/               outputs (gitignored) — runs/<run>/{metrics,figures,run_summary.md}
```

## Environment (see SETUP.md)
- InterPLM needs **Python 3.11**. The repo `.venv` no longer exists: the environment is
  `$GLP_VENV` = `/home/bsc/bsc070332/envs/glpprot_venv` (set in `launchers/cluster.env`),
  and its `python` only runs after `env_mn5.sh`'s module line (`module load intel impi mkl
  hdf5 python/3.11.5-gcc`, then `unset PYTHONHOME PYTHONPATH`) — without it, it fails on
  `libpython3.11.so.1.0`.
- **Do NOT `pip install -e InterPLM`** — its `setup.py` misses `interplm/train/__init__.py`
  so a non-editable install drops `interplm.train`, and editable `.pth` handling is flaky
  here (Homebrew Python ships a shadowing `sitecustomize`). Instead: scripts import
  `scripts/_bootstrap.py` first, tests use `tests/conftest.py`; both put the repo root and
  `InterPLM/` on `sys.path` (`_bootstrap` also adds `scripts/` and `scripts/plots/`, so plots
  and analysis scripts can import each other). Ad-hoc:
  `PYTHONPATH="$(pwd):$(pwd)/InterPLM" $GLP_VENV/bin/python …`.

## Running things
```bash
$GLP_VENV/bin/python -m pytest tests/ -q        # after the module line above; 24 files
```
pytest scans the repo root, so it dies on `Stale file handle` if the `runs` symlink's target
(scratch) is unreachable — that is the filesystem, not the tests.

**Slurm logs go to `/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/`**, never the repo
root: every launcher's `#SBATCH --output/--error` points there (mirrored as
`GLP_SLURM_LOG_DIR` in `env_mn5.sh`), and `record_launch` also copies them into
`runs/<run>/launches/<job_id>/`.

The project moved to **cluster-only** (2026-07-29 — the local Mac PoC configs are
retired, see repo layout above); the venv above is for tests/local dev, not for running
the pipeline. On MN5 (BSC, account `bsc70`, `acc` partition = H100), use the SLURM
launchers in `launchers/` — default to `sbatch launchers/submit_pipeline.sh`
(one job, all seven stages, `python` calls sequentially — designed to work under the
`acc_debug` QOS's one-job-at-a-time limit; override `--qos`/`--time` for a real run past
smoke-test scale) rather than invoking `$GLP_VENV/bin/python` directly. See
`launchers/README.md` for one-time setup (submodules first!), the storage layout, and the
known gaps (UniRef50 true streaming stub; login-node PYTHONHOME/quota/ulimit gotchas — all
written up there, don't re-derive). Steering has its own launcher, `submit_steering.sh`,
then `submit_fold.sh`.

## Non-negotiable guardrails (expensive to get wrong)
1. **Hook parity is sacred.** GLP trains on byte-identical activations to what the SAE saw:
   residual stream after ESM-2-8M block 4 (`hidden_states[4]`), cls+eos dropped. Always go
   through `interplm.embedders.esm.ESM` (the extractor wraps it) — never reimplement extraction.
   `tests/test_hook_parity.py` guards this.
2. **Do not retrain SAEs.** Download `Elana/InterPLM-esm2-8m` via `load_sae_from_hf`.
3. **Canonical `facebook/esm2_t6_8M_UR50D`** (EsmModel/EsmForMaskedLM). Never the NVIDIA
   `nv_esm` repackaging (breaks hook parity).
4. **Meta-neuron** = input to `down_proj` = `SiLU(gate_proj(x)·time_proj(t_emb))·up_proj(x)`
   (post-gating, includes the time factor). Block uses **LayerNorm**, and time
   conditioning is **plain multiplicative** on the gate (no (1+γ)/β).

## Working agreement (how to operate here)
- **Verify before you build.** Check claims against the actual clone files and cite
  `file:line`; prefer reusing InterPLM code over reimplementing.
- **Ask before:** any large download (UniRef50 ~12 GB), any large/long training run, or any
  irreversible/destructive op. Small downloads (weights, small REST slices) are fine.
- **Git:** committing directly to `main` is fine for ordinary work; branch only for a large/
  significant new feature. Commit independently when it makes sense (a coherent unit of work
  is done) — you don't need to ask each time. Push only when asked. End commit messages with
  `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.
- **Cluster-only now:** W1/W1.5 developed/ran the PoC locally on Apple Silicon (MPS/CPU,
  fp32); that path is retired (2026-07-29) now that RAM/disk headroom is no longer the
  binding constraint — everything from W2 on runs on MN5 via `configs/esm8m_h100.yaml`
  and `launchers/`.

## Current status
The workshop paper is accepted and the work is an ICML extension (`docs/main_icml.tex`,
`docs/icml_extension_plan.md`). Probing is done at both hosts; steering is the live front,
at the **1B priors** (`esm8m_1b_stream_d24`, `esm650m_1b_stream_d24` + their `_steer`
clones) — every number below W1 comes from those, never the retired 500M grids. PLAN §9 is
the W1–W4 checklist and stops before the 1B era; `docs/steering_history.md` (latest: §85)
is the live record, and `docs/gps.md` is the GPS reference.

**Quote probing numbers from `main_icml.tex`'s `tab:probing`, not from this file.** It is
the current paper and reports both hosts on the frozen set of 110 discrete concepts + 10
continuous properties: mean test AUC GLP **0.903** (8M) / **0.932** (650M) against the
SAE's 0.845 / 0.872, ESM-FFN 0.877 / 0.850, raw residual stream 0.833 / 0.872, significant
against every baseline. On the continuous properties GLP leads at 8M (ρ 0.669 vs 0.602)
but **loses at 650M** (0.555 vs the SAE's 0.569) — say so; it is the one cell where the
probing claim does not hold. The 650M reproduction is written up in
`docs/plan_650m_scaling.md`.

Do **not** quote: the `local_clean` numbers (0.945/0.900 — a retired mid-scale local run),
the local F1 side-analysis (n=14), or the workshop paper's 500M/104-concept figures as if
they were current. The paper reports AUC + Spearman.

**Never train on eval proteins.** `extract_activations.py --exclude-from <eval tsv>` is
mandatory: the default REST queries overlap ~98%, which silently hands GLP activations
it will be probed on (measured effect was small, -0.002 AUC, but the SAE gets no such
advantage so the comparison is asymmetric).

**Still open (probing):** Gate G2 (SAE-reconstruction FD + %Loss-Recovered — both
local-feasible, not run), F1 on all 104 concepts.

### W4 steering — the rules; `docs/gps.md` is the method and the evidence

The steering work is large enough that it has its own documents. **Read `docs/gps.md`
before touching steering** — it states the algorithm, every variant and its verdict, the
scope, what is explicitly not claimed, and the measurement rules, each tied to a numbered
section of `docs/steering_history.md` (the live notebook, latest §85). The pipeline how-to
is `docs/steering_methodology.md`. What follows is only what an agent must know *before*
it runs anything; none of it is the result.

**Where it stands.** GPS-0 — select sites by the prior's density (`--mask-selection
off_manifold`), push by `α·v`, repair through the prior, decode — is the baseline, and the
only configuration that moves **both** axes against the Huang-style `naive + random`
default. It is measured on **gravy only**, at 8M, one layer, masked positions. The
site-selection half **does not transfer to 650M**. Three properties (`gravy`, `charge`,
`instability`) are measured for the correction. "GPS" means GPS-0; the paper's GPS section
is a placeholder (`docs/gps.md` section 15).

**The prior ranks, it does not act.** The most robust generalisation on this branch: the
density is a good *ranking* statistic (over residues, over finished sequences) and every
attempt to put it inside an *action* — choose the substitution, choose when to stop,
choose where to repair — comes back null. Design accordingly.

**The naturalness claim fails for a reason unrelated to the prior.** The decoding loop has
a start-independent fixed point, reached by round 10; both arms land there. Do not read a
foldability number as a verdict on the prior without the α=0 control.

Rules that have each produced a wrong conclusion here at least once:

1. **Always difference against the arm's own α=0 run** (`steering_attributable`). The
   correction moves the property at α=0, so a raw corrected-vs-naive gap is not a steering
   effect. It is a fixed compositional bias, not mean-reversion — see `gps.md` section 4.
2. **Never pool over α.** The correction's foldability effect changes sign with α, so a
   pooled estimate is cancellation. Every foldability claim carries its α.
3. **Never filter on pLDDT**, and check metrics on the **rejected** rows, not only the kept
   ones — the rows the gate rejects score *better* on pLDDT and pseudo-perplexity than
   clean output. "Fraction passing" is an outcome, never a selection step.
4. **No naturalness metric is safe, and which one fails depends on the property.** Read the
   per-metric verdict every run; never assume.
5. **Do not tighten the degeneracy gate on complexity.** It is calibrated against real
   proteins. Complexity is affected by the treatment, so gating on it removes the
   successfully-steered sequences. Quote effects gated **and** ungated.
6. **Absolute diffusion loss is banned as a quality metric**, within trajectories too.
   Only paired within-α comparisons, as an operator diagnostic.
7. **`--alpha-mode relative` for any cross-property comparison** — raw α is in units of
   1/‖v‖ and the three vectors have different norms. Raw stays the default because the
   existing runs used it.
8. **Baseline discipline:** compare foldability against the held-out set the run actually
   generates from, never a pooled average.
9. **Single-seed pLDDT margins under ~3 are a direction, not a finding** (2.31 pLDDT
   between-run SD, on pLDDT only).

Operational traps, all of which have cost a run:

- **Steering runs need a unique `--exp-name`.** `RunLogger` keys on the leaf directory
  alone, so a shared leaf silently clobbers the previous run's metrics and figures.
- **`GLP_STEER_CONFIG` without `GLP_TRAINED_RUN` silently keeps the 500M prior.** It has
  already faked an "8M prior 1B" family. Every reportable number comes from the **1B**
  priors.
- **Check the contrast build's length-gap warning** (in pool-SD units); rebuild with
  `--match-length --restart` if it fires, or the vector encodes length.
- **`t_start` is 0.7 for Exp B** (0.5 for A). 0.5–0.6 is a pathological band whose tell is
  the *best* pseudo-perplexity.
- **Our masking schedule deviates from the paper Exp B cites**: Huang et al. mask without
  replacement, `masked_gibbs_generate` draws from all L every round.
  `--mask-without-replacement` implements theirs, off by default, and **every Exp B number
  reported so far used the deviating schedule.**
- **InterPLM needs the local patch to run steering at all** — `scripts/apply_interplm_patches.sh`,
  re-run after any `git submodule update` (SETUP.md step 0).
- **One definition per thing.** The degeneracy gate and contrast resolution live in
  `glp_plm/eval/steering_properties.py` and nowhere else; the gate once had seven copies
  and one had drifted.
- **Figures state what is plotted, not what it means** — interpretation goes in the paper
  caption. A claim baked into a PNG went stale against its own panel once already.
- **ESMFold2 folding is a separate stage in its own Python 3.12 venv** (`submit_fold.sh`);
  the project venv has no `esm`.

**Still open (steering):** Step 4, in-sampler guidance, is the next experiment and nothing
in it has run — `docs/PLAN_steps_3_4.md` is its task list, and its η=0 control must be
redefined before launching (SDEdit still runs, so η=0 is not the identity). GPS-0's
coverage on charge and instability, the all-layers/all-tokens deviation, and GPS-D (the
beam decoder, the attack on the fixed point) are the rest; `docs/gps.md` section 12 is the
ordered list.

## Local-scale gotchas (learned the hard way — don't regress these)
From the retired Mac PoC phase (dev Mac had **16 GB RAM**, RAM/disk — not compute — was
the ceiling); kept because the underlying code-level invariants (streaming, per-batch
standardization, checkpointing) are still load-bearing on cluster too, not Mac-only
workarounds — only the MPS-specific cache-clearing line below doesn't apply there.
- Never materialize a whole activation store: stores stream into memmaps and are read
  lazily; standardize **per batch**, not per split.
- Free feature banks between methods and call `torch.mps.empty_cache()` per concept;
  the MPS allocator cache otherwise grows until the OS kills the process.
- Long sweeps must checkpoint — `run_probing.py` resumes from
  `metrics/probing_partial[_f1].jsonl`.
- Quote FD **with its sampler step count** (`fd_num_steps=1000`); 20-step FD reports
  sampler error, not model quality.
