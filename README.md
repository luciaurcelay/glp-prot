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
- **`CLAUDE.md`** — start here: what this is, repo layout, how to run, the guardrails.
- **`SETUP.md`** — environment (Python 3.11, submodules, patches).
- **`launchers/README.md`** — running on MN5: one-time setup, per-stage launchers, gotchas.
- **`docs/PLAN.md`** — the original spec and the W1–W4 checklist (history from §9 on).
- **`docs/steering_history.md`** — the live lab notebook, 85 numbered sections.
- **`docs/gps.md`** — GPS, the steering method: algorithm, every variant, measurement rules.
- **`docs/INTERPLM_MAP.md`** — what to call in the InterPLM/GLP clones (`file:line`).
- **`runs/<run>/run_summary.md`** — per-run write-up (`runs/` is gitignored).
- **`glp_plm/README.md`** — the package layout.

## Submodules (ground truth over the papers)
- `InterPLM/` — ElanaPearl/InterPLM (SAEs, embedder, Swiss-Prot annotation, steering).
- `generative_latent_prior/` — g-luo/generative_latent_prior (the released GLP code).

Both are git submodules: a plain `git clone` leaves them empty. See `SETUP.md` step 0,
which also applies the InterPLM patch that steering needs.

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

## Quick start
```bash
# environment: SETUP.md. On MN5, after env_mn5.sh's module line:
$GLP_VENV/bin/python -m pytest tests/ -q
# the pipeline runs through SLURM, never by hand:
sbatch launchers/submit_pipeline.sh configs/esm8m_h100.yaml 5000000 20000
```
