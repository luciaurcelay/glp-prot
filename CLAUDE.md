# CLAUDE.md — agent onboarding for `glp-prot`

Read this first. It tells a new agent what this repo is, how it's laid out, how to run
things, and the non-negotiable rules. For the full spec read `docs/PLAN.md`; for what to
reuse from the InterPLM/GLP clones (with `file:line` pointers) read `docs/INTERPLM_MAP.md`;
for environment setup read `SETUP.md`.

## What this project is
Porting the **Generative Latent Prior (GLP)** — a diffusion "meta-model" of neural
activations — from LLM activations to **protein-LM (ESM-2) activations**, reusing
**InterPLM**'s released SAEs + Swiss-Prot pipeline as the substrate. Target: a NeurIPS
2026 workshop paper. Two claims: (1) GLP "meta-neurons" isolate biological concepts at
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
`launchers/README.md` for one-time setup (submodules first!) and known gaps
(UniRef50 true streaming stub; no steering launcher yet; login-node PYTHONHOME/quota/ulimit
gotchas — all written up there, don't re-derive).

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

Headline (probing — paper-authoritative is the **24-block/500M** model, the workshop paper's
Tab. 2 — `docs/paper_draft.tex`, no longer in the repo; `main_icml.tex`'s `tab:probing`
reports its own numbers, so quote from it for the current paper): on 104 pre-registered Swiss-Prot concepts a single GLP meta-neuron leads 1-D probing
test AUC — **0.897** vs ESM-FFN 0.876, SAE 0.842, raw-layer 0.827 (every margin
paired-significant) — and on 10 continuous properties GLP leads Spearman ρ (0.663 vs SAE
0.605). **This reproduces at ESM-2-650M** (24-block/100M, layer 18): GLP **0.938** vs SAE
0.890 over 166 concepts, GLP winning 152/166 (Wilcoxon p=4e-26; margin +0.048 ≈ the 8M
+0.055) — see `docs/plan_650m_scaling.md`. Do **not** quote the older `local_clean` numbers
(0.945/0.900, a retired mid-scale local run) or the local F1 side-analysis (n=14); the paper
reports AUC + Spearman.

**Never train on eval proteins.** `extract_activations.py --exclude-from <eval tsv>` is
mandatory: the default REST queries overlap ~98%, which silently hands GLP activations
it will be probed on (measured effect was small, -0.002 AUC, but the SAE gets no such
advantage so the comparison is asymmetric).

**Still open (probing):** Gate G2 (SAE-reconstruction FD + %Loss-Recovered — both
local-feasible, not run), F1 on all 104 concepts.

### W4 steering — all three properties measured, efficacy and naturalness
Exp B steers whichever of Banerjee et al.'s three properties `--property` names:
`gravy` (hydrophobicity), `charge` (net charge at pH 7 **per residue** — net charge is a
sum, so quartiles of it are partly quartiles of length) or `instability` (Guruprasad
index). `glp_plm/eval/steering_properties.py` is the registry; contrasts come from
`scripts/build_property_contrast.py` (was `build_gravy_contrast.py`).

**All three ran and folded on 2026-08-18** (`steering_diffmean_{hydro,charge,instability}_rel_*_n40`,
`--alpha-mode relative`). Headline: the efficacy claim generalizes — corrected divergence
at the matched perturbation is 3.46 / 3.61 / 1.59 pool SD for hydrophobicity / charge /
instability, with the naive arm flat in all three. The hydrophobicity run replicates the
canonical one exactly. Naturalness fails for all three, for the decoding-loop reason
(finding 5 below), not because of GLP.

The `--alpha=0` drift settled the mechanism question: the SDEdit correction carries ONE
fixed compositional bias (Leu +5.9pp, Val +5.4pp), and its per-property signature is what
that predicts — +1.77 SD on GRAVY, −0.70 SD on instability, and **none on charge**, which
is the null control (the correction sheds K+R and E+D in near-equal measure). Full numbers:
`docs/steering_history.md` §14.5.

Four things to know before running the new ones (full rationale: `docs/steering_history.md`
§14):
- **Every generation is scored on all three properties**, whichever was steered, so
  `scripts/analyze_property_specificity.py` can build the steered × measured matrix. Read
  its off-diagonal against the *natural* correlation panel — the three properties are
  coupled in real proteins, and reproducing that coupling is correct behaviour, not leakage.
- **`--alpha-mode relative` for any cross-property comparison.** Raw alpha is in units of
  1/‖v‖ and the three vectors have different norms, so a shared grid is three different
  perturbation sizes. Raw stays the default because every existing run used it.
- **Check the contrast build's length-gap warning** (in pool-SD units); rebuild with
  `--match-length --restart` if it fires, or the vector encodes length.
- **Steering acts on composition — all three properties, measured.** Instability is a sum
  over *dipeptides*, so it can carry an order-level effect that GRAVY and charge cannot.
  `analyze_instability_mechanism.py` splits its effect exactly (closed-form expected index
  over permutations) and finds the order-specific share is **6%, 95% CI [−2%, 13%]** — a
  bounded null. Steering up simply enriches R/S/P and depletes V/L/I/F, which also explains
  the instability→GRAVY off-diagonal. Don't describe the steering as reaching sequence
  order; it doesn't, at one layer on masked positions.

### Exp B on hydrophobicity (diff-of-means × GRAVY) is measured
Canonical run: `runs/steering_crg/steering_diffmean_hydro_bidir_n40` (bidirectional, 40
held-out starts per direction, t_start 0.7, 1120 generations, all folded). Launch with
`launchers/submit_steering.sh B <UNIQUE-NAME> …` — the name is **required** (see
below), then `submit_fold.sh`, then `plot_steering_report.py` +
`analyze_steering_naturalness.py`.

Four findings that change how results must be reported:

1. **The correction moves the concept on its own.** At alpha=0 — no steering, the arms
   differ only by whether `glp_correct` ran — GLP-corrected gains **+1.15 ΔGRAVY** vs
   naive's +0.35, via Leu/Val enrichment to ~2× natural abundance. Never quote the raw
   corrected-vs-naive gap; quote `steering_attributable` (differenced per init against
   that arm's own alpha=0 run).
2. **That drift is a fixed hydrophobic bias, not mean-reversion.** Steering down from
   HIGH-GRAVY starts, naive flips sign (−0.28) while corrected stays positive (+0.54).
   The up-only design could not distinguish these.
3. **No naturalness metric is safe, and WHICH one fails depends on the property.**
   pLDDT and pseudo-perplexity are gamed on all three. pTM is indistinguishable on
   hydrophobicity, *discriminates* on charge (junk is poly-acidic, hence disordered), and is
   *gamed* on instability (junk is 43% Val, which reads as a confident β-sheet). Whether a
   metric catches the junk depends on whether that junk happens to be foldable — a property
   of the treatment, not the metric. Read the per-metric verdict every run; never assume.
   Superseded detail (hydrophobicity only): The sequences
   `is_degenerate_sequence` rejects (64% Leu+Val) score pLDDT 67 vs clean 54
   (p=3e-06) and pseudo-perplexity 7.3 vs 14.8 (p=7e-18) — i.e. *better* than our own
   output. pTM is merely indistinguishable (p=0.86). **The hand-tuned degenerate filter,
   not any metric, is what keeps junk out of the results** — its thresholds are the
   biggest unjustified assumption in the experiment. Check metrics on the REJECTED rows,
   never only the kept ones (a pppl-vs-pLDDT correlation computed on kept rows alone
   looks like mutual validation and is shared bias).
4. **Do not filter on pLDDT.** A pLDDT≥70 cut keeps 87% of the degenerate sequences and
   12% of the clean ones, taking a set from 8% to 38% junk. Use "fraction passing" as an
   *outcome* (`pass_rate_*` in summary.json), never as a selection step — the arms also
   survive at different rates, so filtering then comparing is survivor-biased.

Caveat for both arms: every clean generation is structurally mediocre (pTM ~0.28 vs 0.74
for a natural protein), and at alpha=0 the correction cuts confidently-folded yield ~3×.

**Steering runs need a unique `--exp-name`.** `RunLogger` redirects metrics/figures to
`$GLP_RUNS_ROOT/<basename(out_dir)>/`, keyed on the leaf alone, so the old fixed leaf made
every Exp B run silently clobber the previous one's metrics and figures.

**One definition per thing.** The degeneracy gate and contrast resolution live in
`glp_plm/eval/steering_properties.py` and nowhere else — the gate had seven copies and one
had drifted, so a script silently analysed a different row set from the numbers beside it.
Cross-property numbers, LaTeX tables and the decoding/drift figures come from
`scripts/analyze_cross_property.py`; paper copies are in `docs/figures/steer3_*.png` and
`docs/tables/`.

**Figures state what is plotted, not what it means** — interpretation goes in the paper
caption. A claim baked into a PNG went stale against its own panel once already.

**`t_start` is 0.7 for Exp B** (0.5 for A, which is unmeasured here). 0.5-0.6 is a
pathological band: most drift, +11pp composition damage, and — the tell — the *best*
pseudo-perplexity. Switching to 0.7 cut degenerate output 26% → 7.7% and removed the
apparent "breakdown at alpha=5", which was a t_start artefact, not a property of steering.

**InterPLM needs a local patch to run steering at all** — `patches/`, applied by
`scripts/apply_interplm_patches.sh`; re-run it after any `git submodule update` (SETUP.md
step 0). Without it generation dies in `nnsight` with an `expand()` shape error.

5. **The generation loop, not GLP, costs foldability — and it is a FIXED POINT, not a
   penalty.** Measured across six natural start sets (three properties x two directions)
   spanning pTM 0.369–0.650: after the alpha=0 **naive** pass — no steering, no GLP — all six
   land at 0.227–0.315. `post = 0.171 + 0.200 x start` (r=+0.80), so only ~20% of a start
   set's foldability advantage survives, fixed point 0.214; the correlation between how well
   a set folds and how much it loses is **r=−0.98**. "Roughly halves" was an artifact of the
   two hydrophobicity sets happening to sit near 0.4–0.6 — quote the fixed point instead.
   Both arms land in the same place, so the naturalness claim fails for a reason unrelated
   to GLP. Two defensible operating points: 30 rounds/T=1.0
   (divergence +3.38 at alpha=5, pTM 0.275/0.319) and 5 rounds/T=0.5 (+1.56, pTM
   0.332/0.435, 6x cheaper). **Do not raise rounds at T=0.5** — it mode-collapses, and the
   collapsed sequences score HIGH pTM, so it looks like an improvement to any analysis that
   drops degenerate rows instead of counting them.
6. **The degeneracy gate is calibrated, and must not be tightened on complexity.** It
   rejects 3/80 (3.8%) of real proteins vs 2.9% of our output — not tuned against us.
   Complexity is affected by the treatment, so gating on it removes the successfully-steered
   sequences; SEG's standard 2.2-bit trigger would reject 75% of the natural starts. Quote
   effects **gated and ungated** — they agree to ~1%.

**Baseline discipline:** compare foldability against the held-out set the run actually
generates from (0.373 or 0.629), never the pooled 0.501 average.

**The correction's own foldability cost depends on the operating point — it is NOT closed**
(reopened 2026-10-14, `docs/steering_history.md` §19.2). At **30 rounds** it is −0.012 pTM
[95% CI −0.029, +0.005], p=0.43 over 235 paired comparisons on three properties — which is
why it was marked closed, and that number is still right *there*. At **5 rounds/T=0.5** the
same paired test gives **−8.4 pLDDT [−9.5, −7.2], p=1.8e-35** and **−0.045 pTM [−0.057,
−0.034], p=1.2e-14**, already present at alpha=0 (−8.3 pLDDT, p=4.8e-06) and so attributable
to the operator, not the steering. Both are correct: at 30 rounds **both arms sit on the
floor**, so there is nothing left for the correction to cost. Quote it as a **trade-off at
matched decoding budget** — the correction buys separation from alpha=0.25 (p=4e-04) where
naive is null until alpha=5, and pays ~8 pLDDT — never as a free lunch and never as a
decoder-only cost.

**Our masking schedule contradicts the paper Exp B cites** (§19.1). Huang et al. §4.1.1 says
to mask "10% of the tokens **without replacement**"; `masked_gibbs_generate` drew from all L
every round, so each position was rewritten ~3x over 30 rounds. Drawing from all L makes the
loop a Gibbs chain that mixes away from the starting protein — which is what finding 5's
start-independent fixed point IS, rather than a cost of the prior. `--mask-without-replacement`
implements the paper's schedule (off by default; existing runs reproduce byte-for-byte).
**Every Exp B number reported so far used the deviating schedule.**

**On-manifoldness survives re-embedding, attenuated** (§19.3) — do not claim the correction
fails to reach the output. Final re-embedded sequences, paired: −0.042 diffusion loss,
p=6.0e-35, significant at all seven alphas, though only ~5% of the activation-space gap
survives. The alpha=0 drift (+1.15 ΔGRAVY, Leu +5.9pp) is the simpler refutation. Absolute
diffusion loss remains banned as a quality metric (both arms score below the real-activation
baseline); only paired within-alpha comparisons, as an operator diagnostic.

**The prior ranks, it does not act** (steps 3A/3B, 2026-10-17, §28–§31). Two attempts to
give the GLP a job a covariance cannot do, both discarded under their preregistered rule:
- **3A, where to edit** — masking the k most off-manifold positions beats uniform random by
  +0.046 pTM / +8.5 pLDDT at 30 rounds, at matched budget and efficacy. But on the rounds
  grid the margin shrinks monotonically and *reverses* at 1 round (−0.009/+0.018/+0.046),
  and the mirror arm's symmetry does not replicate at r10. Quote §28 as **30-round-specific**
  only. The efficacy asymmetry (`typical` steers worse, `off_manifold` never differs from
  random) does hold at every round count.
- **3B, when to stop** — no win: +0.008 pTM (p=0.14) against a stop-round permutation
  control that came out exactly matched. Do **not** write the plan's prescribed null
  ("merely spare rounds") — the gain over fixed-30 is itself +0.029 pTM at p=0.18. What
  survives is a dissociation: within the adaptive arm stop_round predicts pTM (ρ=−0.246)
  and pLDDT (ρ=−0.316) while the control is null, length ruled out (ρ=−0.009, partials
  unchanged). Sign is **negative** → passive readout, not a brake.
- Incidental and more useful than either verdict: **the decoding loop's fixed point is
  reached by round 10**, not gradually over 30 (random control: pTM 0.444 → 0.265 → 0.267
  at r1/r10/r30). Rounds 10→30 cost no further foldability while efficacy keeps growing.
- §30: the GLP loss is **flat within a trajectory** (higher at last round than first in
  11/24) while pTM collapses — the §19.3 ban on absolute diffusion loss extends to
  within-trajectory monitoring.

**GPS-0 is the baseline, and it is what the name GPS means from now on** (§46, named
2026-10-27). GPS-0 = steer by `α·v` → GLP correction → pick the T sites by density
(`--mask-selection off_manifold`) → decode: the **conjunction**, not a blended score. It is
the only configuration on this branch where both axes improve against the Huang-style
default `naive + random` — **53.4 → 62.9 pLDDT and +1.308 → +3.113 efficacy** (§38.4, r30).
Three things never to drop when quoting it:
- **Conjunction, not synergy.** Selection buys foldability at identical efficacy, the
  correction buys efficacy at no foldability, and they do **not** stack (selection alone
  63.9 pLDDT, both together 62.9). Never "additive", never "synergistic".
- **The selection half is round-count-specific**, and reverses at r1 (§29: −0.18 / +6.01 /
  +8.47 pLDDT at r1/r10/r30). The r10 operating point §41 calls defensible was
  **discarded under §29's own preregistered p<0.01 rule** — pLDDT passes at 4.9e-09, pTM
  fails at 0.02. Quote both halves of that sentence or neither.
- **Its headline fold number sits in an unresolved cell**: at r30 the correction *improves*
  random's foldability (+3.1 pLDDT) where §19.2's pooling over 235 comparisons gives −0.012
  pTM. Resolve before quoting (§46.1 item 2).
GPS-0 is measured on **gravy only**; charge and instability were never run for the
conjunction.
- **It does not transfer to ESM-2-650M, and not by going null** (§56, 2026-11-02). Same
  cell, same flags, same starting proteins: the efficacy half reproduces (correction
  +0.095/+0.163, GPS-0 over the Huang-style default +0.117, all significant) but adding the
  density selection to the corrected arm **costs 3.69 pLDDT and 0.037 pTM**, both intervals
  excluding zero — the only contrast significant on both metrics at that host. The
  best-folding 650M cell is `corrected + random`, the correction *without* the selection.
  Under §41's criterion GPS-0 fails at 650M. One cell at matched alpha, so it refutes the
  transfer, not §38.4's matched-efficacy reading.

**GPS-1/-2/-R/-I are extensions on GPS-0's selection axis, and all four are discarded** —
none of those verdicts touches GPS-0.

**Seven more versions are DESIGNED and registered in §44/§47, none measured** (2026-10-27).
They all change something other than where to mask, because that axis is saturated. Three
things not to get wrong about them:
- **GPS-D (beam decoder) is the one to run first** and is mostly built: `--decoder beam`
  (§17.4) already applies steering *and* the correction inside the marginal matrix, and
  its n10 pilots give pTM 0.41–0.49 / 2.5–4.6% degenerate against Gibbs's 0.29 / 8.5%. It
  attacks §13 finding 5, the start-independent fixed point that is the actual reason the
  naturalness claim fails. **Compare at matched efficacy, not matched budget** — E edits
  is a smaller perturbation, so folding better is the trade-off line unless efficacy is
  held fixed.
- **GPS-B's failure does not touch GPS-D.** §45 killed the `λ·Δrepair` scoring *term*; the
  plain beam was never conditioned on anything.
- **GPS-O before GPS-M, and §21.5 before either.** A raw density term on a PLL-scored beam
  is near-redundant (§21.5: Spearman(loss, pppl) = −0.589). The non-redundant version is
  the *residual* of loss on pppl, which is the only measurement on this branch where both
  axes move together (0% degenerate AND 59.3 pLDDT). But §21.5 is **exploratory** — a ~6×2
  search on the same three runs — so it must be confirmed on held-out runs (the 650M ones,
  thermo/solub, all on disk) **before** it is built into a method. The older definition below is kept because the
two-axis criterion is still the bar:

**GPS (Generative Prior Steering) as originally defined** — defined in
`docs/steering_history.md` §41, after the name lived only in conversation for a session.
Four steps: score residues by `gain`, blend `ν·z(density)` (`--mask-selection gain
--selection-nu`, ν ∈ [0, 0.25] per §40), mask the top T, apply the correction. **The
criterion is that a method must move BOTH axes of `docs/figures/ablation_2x3.png`** —
property (the correction's axis) and foldability (the selection rule's axis). GPS as
prototyped moves one. What meets the criterion today is the per-component conjunction
`corrected + off_manifold` at r10 (§38.4): +6.7 pLDDT at matched efficacy. Do not describe
the two as additive.

**Every version of GPS is catalogued in §44** — GPS-1 (the ν sum), GPS-2 (the density
prescreen/filter), GPS-R and GPS-I (the `repair` and `interaction` contrasts of the push ×
repair square), GPS-B (the beam variant, never built — its precondition failed in §45).
It lists each one's flags and whether it is measured. The list is **append-only**: each verdict is tied to a specific
cell, so renaming an entry moves the evidence out from under it.

**Nothing on the selection axis beats the trade-off line.** All fifteen rules sit on one
cell in `docs/figures/selector_landscape.png` (§42.1, §45) and none moves both axes; the only
clearly-resolved cell is `relatedness`, resolved the wrong way (−6.33 pLDDT). Three blends
are now discarded against the chord between their own parents — composite λ (§39.1), ν
(§40), and **GPS-2** (§43), the density prescreen that made the blend a filter instead of
a sum (`--mask-prescreen m`; m=1.0 reproduces pure gain byte-for-byte, and the identity
smoke that proves it caught a real bug — see the commit). **GPS-R and GPS-I** (§45) are
discarded the same way, against the line fitted on the other thirteen rules: −1.17 and
+1.61 pLDDT above it, both intervals covering zero, and neither separates from a uniform
draw on either axis. That kills GPS-B by its own preregistered condition — `Δrepair`
carries no site-selection signal — so the beam variant stays unbuilt. Both rules
**degenerate to a uniform draw in the naive arm by construction** (8/8 rounds, recorded in
`sel_degenerate_rounds`), so a corrected-vs-naive gap in those two cells is not a
selection effect.

**GPS-2's one positive result is a cost result, and it refutes the prediction written
before it ran.** §42.3 argued from the measured `gain`⊥density orthogonality that a
prescreen must lose gain's best sites at the same rate it saves compute, so "same ranking
but cheaper" was dead in advance. Measured (§43): at m=0.25 — 75% of candidates discarded
before the expensive forward — efficacy is +0.305 against the parent's +0.323, inside the
noise, at ~4× less compute on that step. **gain's efficacy is robust to discarding most of
its candidates**, which is a fact about `gain` (many near-equivalent sites, T=4 per round),
not about the prescreen. Never requote §42.3's m/L argument without §43 attached. The ~4×
is inferred from where the compute goes and has **not been timed** — time it before it goes
in a paper.

**Next up is GPS-0's own coverage, not a sixteenth selector** (§46.1, in order): replicate
the r10 conjunction on **charge and instability** (the baseline is gravy-only); resolve the
r30 correction-helps-random cell against §19.2's pooling — **done (§51)**: the correction's
foldability effect **changes sign with alpha** (α=0 negative, top α positive, all three
properties, **pLDDT only — pTM does not replicate it**), so §19.2's pooled null is
cancellation across its alpha grid and §38.4's +3.1 pLDDT is the same average weighted to
the high-alpha end. Neither was wrong; pooling over alpha was. §38.4's cell is quotable
with its alpha attached, never as "the correction helps at r30". The third item — `gain` on
the rounds grid — **is done (§49)**: `gain` is null against random at r1/r10/r30
(p=0.81/0.046/0.32, and that middle cell fails §29's own preregistered p<0.01 rule), while
`off_manifold` out-margins it four to one at r30 (+0.046 vs +0.012 pTM). GPS-0 keeps its
selector, and "the selection axis is saturated" is no longer a one-cell claim.

**Still open (steering):** Step 4 (in-sampler guidance) is the next experiment and nothing
in it has run — `docs/PLAN_steps_3_4.md` is its authoritative task list, and its η=0 control
must be redefined before launching (SDEdit still runs, so η=0 is not the identity);
3A's charge and instability cells were never run; Exp A has never been re-run with any of the above; we steer one
layer / masked positions only where Huang et al. §3.2 steer all layers and all tokens (the
untested deviation); "not fixable by a better decoder" is unestablished — both points of the
"two levers, one curve" result used the deviating schedule; Tables 7–9's fixed point is a
**pTM** number and should be re-expressed in pLDDT too (clean rows are 66.6 naive / 58.5
corrected, against Zhang et al.'s 0.578 unguided-decoded at 650M); neither operating point
reaches natural foldability. ESMFold2 folding is a separate stage in its own Python 3.12 venv
(`submit_fold.sh`) because the project venv has no `esm`.

Full record: `docs/steering_history.md` §13 (and §19 for the 2026-10-14 reopenings); current pipeline:
`docs/steering_methodology.md`.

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
