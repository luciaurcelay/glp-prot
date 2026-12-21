# GPS — Generative Prior Steering

**The single GPS reference.** It merges what were two files — `gps_method.md` (the method,
written once, 2026-10-28) and `gps_versions_brief.md` (every version tried, assembled
2026-12-14) — and records where GPS stands in the paper (section 15). Every number
is traceable to a numbered section of `docs/steering_history.md`, the lab notebook, which
stays the authority if this file and it ever disagree.

Notation: **`§N` always means a section of `steering_history.md`**; sections of this file are
written "section N" or "Appendix A". This file introduces no new numbers, and it is **not**
the variant registry of record — that stays at `steering_history.md` §44, append-only;
section 7 below is a copy of it.

---

## 1. What the project is, in one page


We train a **Generative Latent Prior (GLP)** — a flow-matching diffusion model — over the
**residual-stream activations of a protein language model** (ESM-2). The prior is trained on
activations from a single layer of a single host: layer 4 of ESM-2-8M (6 blocks), or layer 18
of ESM-2-650M (33 blocks). The prior is a *density model of activation space*: it can score
how typical an activation is (its flow-matching loss) and it can map an off-distribution
activation back toward the data manifold (SDEdit: noise to `t_start`, denoise back).

The paper has three parts. **Part 2 — the one GPS belongs to — asks whether that prior makes
activation steering better.** The setup, inherited from Huang et al. (activation steering on
PLMs) and InterPLM (the SAE substrate):

- Pick a whole-sequence property with a steering vector `v`: `gravy` (hydrophobicity),
  `charge` (net charge at pH 7, per residue), `instability` (Guruprasad index). `v` is a
  diff-of-means between high- and low-property proteins, computed in activation space.
- Take a real held-out protein, run a **masked-Gibbs rewrite loop**: for R rounds, pick T
  positions, mask them, run ESM, **push their layer-`l` activations by `α·v`**, optionally
  **apply the GLP correction** (SDEdit through the prior) to the pushed activations, and let
  the decoder rewrite those residues from the resulting marginals.
- Fold the output with ESMFold2 and measure two axes:
  - **efficacy / property** — `steering_attributable` Δproperty: per-init, direction-signed,
    differenced against *that arm's own α=0 run* (this differencing is mandatory, §13.1);
  - **foldability** — pLDDT and pTM on degeneracy-gated rows.

The whole method space is "what does the prior contribute to that loop". Two places it can
act: **where to mask** (a site-selection rule scored by the prior) and **what to write there**
(the correction). GPS is the family of answers.

### 1.1 The criterion every version is judged against (§41)

> **A method must move BOTH axes of `docs/figures/ablation_2x3.png`** — property *and*
> foldability — against the relevant baseline, at **matched efficacy, not matched budget**.

The reason the "matched efficacy" clause is load-bearing: a method that perturbs the protein
less will fold better *for free*. All fifteen site-selection rules measured on this branch
sit on a single **trade-off line** in (efficacy, pLDDT); being high on that line is not a
result, being *above* it is. Matched-budget comparisons (same R×T, same α) are therefore
informative only where efficacy comes out null, in which case the pLDDT gap *is* the shift.

### 1.2 Vocabulary used throughout

| term | meaning |
|---|---|
| **arm** | `naive` (push only) vs `corrected` (push, then SDEdit through the GLP) |
| **rule** | the site-selection rule: `random`, `off_manifold`, `relatedness`, `gain`, … |
| **the Huang-style default** | `naive + random` — no prior anywhere in the loop |
| **efficacy** | `steering_attributable` Δproperty, per-init, differenced against α=0 |
| **gated** | degenerate rows (low-complexity junk) removed by the calibrated gate (§13 finding 6) |
| **R×T** | rounds × sites-per-round; `R·T` is the edit budget |
| **host** | which ESM-2 is being steered (8M or 650M) |
| **prior** | which GLP checkpoint (trained on 100M / 500M / 1B activations) |
| **`off_manifold`** | mask the T residues whose activations the prior scores as *least* typical |
| **`relatedness`** | our port of Huang et al.'s own site rule — mask the T residues whose activations have the **lowest signed cosine** to `v`, i.e. most opposed to the target. Verified against their released code, Appendix A below |
| **`gain`** | mask the T residues where an edit buys the most property (needs an ESM forward over L masked variants) |

---

## 2. The name, resolved


"GPS" has meant three different things on this branch, and conflating them makes discarded
verdicts read as if they were about the method:

| used for | where | status |
|---|---|---|
| the **selection-rule family** (`gain + ν·z(density)`) | §41 | the ν axis is **discarded** (§40) |
| the **baseline conjunction**, named GPS-0 | §46 | **this is the method** |
| the whole research programme, in conversation | — | ambiguous; avoid |

**From here on, GPS means GPS-0.** The lettered variants (GPS-1, -2, -R, -I, -L, -B, -D, -S, -O, -M, -G, -W, -P, -A) are attempts to change one
component of it; section 7 lists their status, and *none of those verdicts is about GPS-0
itself*. The paper's GPS section is still a placeholder — see section 15.


## 3. The algorithm (GPS-0)


GPS edits a real protein's activations at one layer of a protein language model, so that a
chosen whole-sequence property moves while the sequence stays protein-like. It is a
**conjunction of four steps**, not a blended objective — a point §46 makes at length,
because two of the discarded variants are exactly the attempt to blend two of these steps
into one score.

Given a start protein `x` of length `L`, a target property with a contrast direction `v`, a
strength `α`, a site budget `T`, and `R` rounds:

```
repeat R times:
    h        <- ESM-2 layer-4 activations of the current sequence     # clean, unmasked
    S        <- top-T positions by  density(h_i)                      # 1. SELECT
    h~_i     <- renorm( h_i + α·v )              for i in S           # 2. PUSH
    ĥ_i      <- SDEdit( h~_i ; t_start )         for i in S           # 3. CORRECT
    x_S      <- sample from ESM's marginals with ĥ substituted at S    # 4. DECODE
```

Each step, precisely:

**1. Select — where to edit.** Rank all `L` positions by the GLP's per-position
flow-matching loss on the *clean* activations, descending, and take the top `T`. High loss
means "this residue's activation is atypical for real proteins", so the budget is spent
rewriting the sequence's own least protein-like positions. This is `--mask-selection
off_manifold`; `run_steering.py:767-786`. The budget `T` is identical to the `random`
control's, so this changes **which** positions move, never how many.

**2. Push — move the property.** `h̃ = (h + α·v)` rescaled to `‖h‖`, i.e. the edit is
renormalised to preserve the activation's norm. This is Huang et al. (arXiv:2509.07983)
Eq. 1 unchanged; `diffmean_clamp`, `run_steering.py:166`. `v` is a difference-of-means
contrast between the property's top and bottom UniRef50 quartiles
(`scripts/build_property_contrast.py`). `α=0` is exactly the identity.

**3. Correct — put it back on the manifold.** SDEdit through the GLP: standardize, noise to
`t_start`, reverse-integrate the flow-matching velocity field to 0, destandardize.

```
z      = standardize(h̃)
z_t    = (1 − t_start)·z + t_start·ε,     ε ~ N(0, I)
ĥ      = destandardize( ODE_solve(z_t → 0) )
```

`glp_correct` → `sample_on_manifold`, `run_steering.py:308`,
`glp_plm/diffusion/sampler.py:52`. **`t_start = 0.7` for the steering experiments**, 20
Euler steps. (0.5–0.6 is a pathological band — most drift, +11pp composition damage, and
the *best* pseudo-perplexity, which is the tell; §13.)

**4. Decode — write the residues.** The `T` positions are masked and resampled from ESM's
marginals computed with `ĥ` substituted at layer 4, then the loop repeats.
`masked_gibbs_generate`.

**The prior appears twice, doing two different jobs** — once as a *density* that ranks
positions (step 1) and once as a *generator* that repairs activations (step 3). That is the
whole content of the method, and section 5 below is the evidence that they are in fact two jobs.

### 3.1 Reference configuration

The cells behind section 5 are `steering_diffmean_hydro_3a_{random,off_manifold}_gravy_n20`
(and their `_r1_`/`_r10_` siblings), read from their own `summary.json`:

| | value | note |
|---|---|---|
| model | `facebook/esm2_t6_8M_UR50D`, layer 4 residual stream | hook parity with InterPLM's SAE |
| property | `gravy` (Kyte-Doolittle mean hydropathy) | **the only property GPS-0 is measured on** |
| rounds `R` | **30** (also measured at 1 and 10) | see section 5.3 — the choice is not innocent |
| sites per round | **`mask_fraction` = 0.1**, i.e. ~10% of `L` (~14 at L=140) | *with* replacement |
| `t_start` | 0.7 | 20 Euler steps |
| α grid | raw 0 / 1 / 5 | relative mode is required for cross-property comparison |
| n | 20 held-out starts per direction, 240 rows/cell | both directions, both arms |

> **Two different quantities are called `T` in this project.** In §13 and the operating-point
> discussion `T` is the **decoding temperature** (as in "30 rounds / T=1.0"); in the §38 HRE
> grid (`r8_t4_n20`) `T` is **Huang et al.'s site count per round**. The reference
> configuration above uses neither spelling — it masks a *fraction*, not a fixed count — and
> the `r4/r8/r16 × t2/t4/t8` grid is a **different family of cells**, Huang's own regime,
> not the cells §38.4's 2×2 is computed on. Do not merge the two when quoting.

Baseline it is compared against: **`naive + random`** — no correction, uniform site choice
— which is the Huang-style default, i.e. the method with the prior removed from both of its
jobs.

### 3.2 The two experiments the loop serves

**Experiment A** — SAE-feature-clamp steering (`--experiment A`). InterPLM's
released SAE on ESM-2-8M layer 4; one or several features are pushed up by
`clamp` (hard-set) or `scale_shift` (`z* = a·z + b`), decoded through the same
masked-Gibbs loop as Exp B but with its own defaults (`mask_fraction=1.0` —
full resample every round — 100 rounds, z_k-argmax selection). Tested on four
structural concepts (Helix, Beta strand, Coiled coil, Zinc finger). Concept
hits are read off the finished sequence or its ESMFold2 fold, never the
clamped activation: `--concept-detector motif` (default) checks the PROSITE
PS00028 regex, the best-validated of four candidates against real Swiss-Prot
ground truth but zinc-finger-specific only; `--concept-detector
feature_activation` (required for every other concept) re-embeds the finished
sequence and thresholds the target feature's own F1-calibrated activation.
Helix/Coiled coil ground truth is DSSP `helix_frac`/EMBOSS `pepcoil`; Beta
strand needed its own calibration (no motif exists, see
`steering_history.md` §15.2). Zinc finger has been the most heavily
re-run/rescored concept — see below.

*Zinc finger is a persistent null, checked several ways, none of which fixes
it* (`steering_history.md` §15-§18 has the full history; do not re-derive
this here). Across every feature/pair/joint-clamp/decode-hyperparameter/
concept-scope variant tried (19 runs, 14k+ sequences as of 2026-08-22), the
dual-method check (a real Pfam zf-C2H2 HMMER scan, PF00096.33, cross-validated
against the regex per Sathyaseelan et al. 2023's own protocol) finds **zero**
corroborated hits. A continuous (non-binary) re-score of the same HMM profile
does show GLP correction pulling the score distribution toward zf-C2H2
character in about a third of runs tried, strongest on the flagship UNION(1-5)
target (feature 1435) — real but weak evidence, not a positive result. Neither
relaxing the decoder (`--mask-fraction 0.10`, uniform-random) nor picking a
different/broader-F1 feature (`Zinc finger_any`, feature 5696, the real
Swiss-Prot "any type" label) rescues it — both leave the binary null unchanged
and the continuous signal flat or weaker. `--mask-selection confidence`
(freeze the model's most-confident positions each round, à la MaskGIT) is
**not** an alternative worth trying here: it mode-collapses to homopolymers in
the closely-related Exp B decode-loop investigation (§17.2) for a
model-property reason (ESM-2 is most confident about repetition) that has
nothing to do with which experiment or concept is being steered.

**Experiment B** — diff-of-means steering on a whole-sequence property
(`--experiment B --property {gravy,charge,instability}`). A direction `v` is
built from the difference between top- and bottom-quartile real sequences'
activations; steering is `h' = renorm(h + alpha·v)`.

The three properties are Banerjee et al.'s set, and only `gravy` has been run:

| `--property` | scored as | high / low quartile |
|---|---|---|
| `gravy` | Kyte-Doolittle mean hydropathy | hydrophobic / hydrophilic |
| `charge` | net charge at pH 7 **per residue** | cationic / anionic |
| `instability` | Guruprasad instability index | unstable / stable |

Charge is per residue on purpose: net charge is a sum, so quartiles of it are
partly quartiles of length, and the vector would encode length. The other two
scores are already length-normalized.

Every generation is scored on **all three** regardless of which was steered
(`delta_gravy`, `delta_charge`, `delta_instability` are always present), which is
what `scripts/analyze_property_specificity.py` reads. Off-target effects cannot
be recovered later without regenerating, so they are always written.

Read an off-target number against the properties' *natural* coupling, measured on
the shared UniRef50 pool at build time: GRAVY x instability −0.348, charge x
instability +0.160, GRAVY x charge −0.030. Only the last pair needs no correction —
net charge per residue is near-orthogonal to hydrophobicity, since a protein rich
in both Lys and Glu is hydrophilic with near-zero net charge.

Exp B is **bidirectional** by default (`--directions auto` → both when the
contrast file supports it). "up" starts from the held-out *low*-quartile
proteins and applies `+alpha·v`; "down" starts from the held-out *high*-quartile
proteins and applies `−alpha·v`. Both held-out sets are carved out of their quartile before
the vector is computed, so neither direction's starting points contaminate it.

Bidirectional matters because it is the only design that separates real
steering from a direction-independent artifact: a real vector pushes the two
trajectories *apart*, an artifact pushes both the same way and cancels in the
difference.

### 3.3 The shared pipeline, part by part

**Part 0 — off-manifold diagnostic (no generation).** Clamp real held-out
activations at increasing `alpha` and measure GLP's diffusion loss; it should
rise. It additionally applies **one** SDEdit pass to those clamped activations
and re-measures, which isolates the correction operator from the generation
loop.

**Part 1 — generation loop** (`masked_gibbs_generate`). From an initial
sequence, repeat for `n_rounds`: pick positions to mutate → forward → apply the
steering intervention to those positions' activations → **optionally**
`glp_correct` → forward again with that override → resample those positions.
Every alpha runs twice, with and without the correction; that pairing is the
comparison.

*Site selection* (`--mask-selection`): `random` (default) masks a uniform
`mask_fraction`; `relatedness` implements Huang et al.'s Algorithm 1 — score
each token by cosine similarity to `v` and mutate the `--n-mutations` most
opposed. Relatedness was tested and **not adopted**: it preserves twice as much
of the protein but costs ~6× of the steering effect here (history §13.7).

**The cleanup step (`glp_correct`) — SDEdit.** Mix the steered activation with
noise up to `t_start`, then run GLP's reverse process back to 0. `t_start`
controls how much of the edit survives. **Default is now experiment-dependent:
0.5 for A (its own validated value), 0.7 for B.** For Exp B, 0.5–0.6 is a
pathological band — most drift, worst composition, and misleadingly good
pseudo-perplexity.

**Part 2 — per-sequence scoring.** Concept score, pseudo-perplexity, GLP
diffusion loss on the finished sequence, degeneracy checks, and
`composition_distance` (L1 to UniProtKB background composition). pLDDT/pTM come
from a **separate stage** (below), not from this loop.

**Part 3 — analysis.** Every per-alpha statistic is computed **within a
direction** — pooling would average a rising trajectory against a falling one
and cancel the effect.


## 4. The three facts that shape every design


These are not GPS results; they are the terrain GPS is built on, and every formulation idea
has to engage with them.

**(a) The correction moves the property on its own, and that is most of the efficacy result.**
At α=0 — no steering at all, the arms differ only by whether the correction ran — the
corrected arm gains **+1.15 ΔGRAVY** against naive's +0.35, via Leu/Val enrichment to ~2×
natural abundance (§13.2, 8M, r30). The correction carries ONE fixed compositional bias
(Leu +5.9pp, Val +5.4pp) and its per-property signature is exactly what that predicts:
+1.77 SD on GRAVY, −0.70 SD on instability, **none on charge** — the null control, since the
correction sheds K+R and E+D in near-equal measure (§14.5). This is why every number must be
differenced against the arm's own α=0 run.

It is a **fixed bias, not mean-reversion**, and only a bidirectional design can tell those
apart: steering *down* from HIGH-GRAVY starts, the naive arm flips sign (−0.28) while the
corrected arm stays **positive** (+0.54) — it pushes hydrophobic whichever way it is asked
to go (§13.2). The original up-only design could not have distinguished the two.

**(b) The decoding loop has a start-independent fixed point, and that is why the naturalness
claim fails.** Across six natural start sets spanning pTM 0.369–0.650, after an α=0 **naive**
pass — no steering, no GLP — all six land at 0.227–0.315: `post = 0.171 + 0.200·start`
(r=+0.80), fixed point 0.214, and the correlation between how well a set folds and how much
it loses is r=−0.98 (§13 finding 5). **Both arms land in the same place**, so foldability is
lost for a reason unrelated to the prior. Incidentally, the fixed point is reached by
**round 10**, not gradually over 30 (random control: pTM 0.444 / 0.265 / 0.267 at r1/r10/r30)
— rounds 10→30 cost no further foldability while efficacy keeps growing (§31).

**(c) The prior ranks, it does not act.** Measured four separate times, in four different
places (§28–§31, §54.1, §63.2): the prior's density is a good *ranking* statistic over
finished sequences and over residues, and every attempt to put it inside an *action* — choose
which substitution to make, choose when to stop, choose where to repair — comes back null.
The sharpest instance: the same residual statistic removes junk reliably as a **post-hoc
selector** over finished generations (0.5–0.8% degenerate, p→1.7e-05, §48) and removes
**no junk at all** as a **beam edit-score term** (2.50% vs 2.50%, §54).

Two more constraints worth knowing before proposing anything:

- **The correction's efficacy half is joint, not dose-linear.** Correcting 3 of ≈13 masked
  positions buys **0%** of the correction's property effect: m=3 − m=T is −0.363
  [−0.465, −0.270], p=1.6e-08, while m=3 − m=0 is −0.048, p=0.77 (§59.4). You cannot buy a
  fraction of the correction. Any "apply the prior more cheaply" design dies here.
- **Restricting the correction's scope destroys efficacy rather than preserving it.** Push
  all L, repair only 4 → +0.008 ΔGRAVY against repair-all's +0.228, i.e. *below its own naive
  arm's* +0.067 (§63.2). A large part of the property gain **is** the compositional bias of
  (a), applied everywhere.


## 5. GPS-0 — the result, and what qualifies it


> **GPS-0** = steer the masked positions by `α·v` → apply the GLP correction → choose the T
> sites by density (`--mask-selection off_manifold`) → decode. **The conjunction, not a
> blended score.**

### 5.1 Why it earns baseline status (§38.4, §46)

Against `naive + random` (the Huang-style default, no prior anywhere), at r30, clean rows,
paired, 8M:

| cell | pLDDT | pTM | composition | efficacy |
|---|---|---|---|---|
| naive + random (default) | 53.4 | 0.251 | 42.1pp | +1.308 |
| naive + off_manifold | **63.9** | 0.305 | 48.9pp | +1.328 |
| corrected + random | 56.5 | 0.284 | 51.2pp | +2.818 |
| **corrected + off_manifold (GPS-0)** | 62.9 | **0.323** | **56.6pp** | **+3.113** |

**53.4 → 62.9 pLDDT (+9.5) and +1.308 → +3.113 efficacy (+1.8).** It is the only
configuration on this branch where both coordinates improve against the default.

### 5.2 It is a **conjunction, not a synergy** — this is load-bearing

The 2×2 splits the two gains cleanly: **selection buys foldability** (+10.5 pLDDT,
p=1.2e-08) at *identical* efficacy (+1.328 vs +1.308); **correction buys efficacy** (+1.5) at
no foldability. They do **not stack** — selection alone reaches 63.9 pLDDT, both together
62.9. Composition is the one place the two costs *do* add: 42.1 → 48.9 → 51.2 → 56.6pp.

The project forbids the words "additive" and "synergistic" for this reason. "Both axes move"
means each component keeps its own effect under the other.

The best operating point is not r30 but **r10**: corrected+off_manifold gives **59.3 pLDDT at
+1.743 efficacy** against corrected+random's **52.6 / +1.703** → **+6.7 pLDDT at matched
efficacy** for 3.8pp of composition.

### 5.3 Five things that qualify it

1. **The selection half is round-count-specific and reverses at r1** (§29, vs random):

   | rounds | Δ pLDDT | p | Δ pTM | p |
   |---|---|---|---|---|
   | r1 | −0.18 | 0.14 | **−0.0093** | 4.2e-03 |
   | r10 | **+6.01** | 4.9e-09 | +0.0182 | 2.0e-02 |
   | r30 | **+8.47** | 8.3e-12 | **+0.0463** | 6.2e-08 |

   The r10 cell — the "defensible operating point" — was **discarded under §29's own
   preregistered p<0.01 rule**: pLDDT passes overwhelmingly, pTM comes in at 0.02 and fails.
   Both halves of that sentence travel together or neither does.

2. **Its r30 headline fold number sat in an unresolved cell, now resolved against pooling
   over α.** At r30 the correction *improves* random's foldability (+3.1 pLDDT) where §19.2's
   pooling over 235 comparisons gives −0.012 pTM, p=0.43. §51 resolved it: **the correction's
   foldability effect changes sign with α** (α=0 negative, top α positive, all three
   properties, **pLDDT only — pTM does not replicate**). The r30 grid is raw 0/1/5 and the
   effect runs −2.22 → +0.79 → +11.11 pLDDT across it. Neither number was wrong; **pooling
   over alpha was.** Quote §38.4's cell with its alpha attached, never as "the correction
   helps at r30".

3. **Coverage.** The conjunction is **gravy only**. The density *rule* has the full 9-cell
   (R,T) grid on all three properties; the 2×2 and the r10 point do not.

4. **A seed-variance term the CIs do not contain** (§61, §62): two runs of the *same* cell
   disagree by **5.4 pLDDT**; the measured between-run SD is **2.31 pLDDT** and one
   configuration swings **2.9 pLDDT** across three seeds, on pLDDT only. Any pLDDT margin
   under ~3 at a single seed is a direction, not a finding.

5. **The correction's foldability cost depends on the decoding budget** (§19.2). At 30
   rounds both arms sit on the foldability floor, so there is nothing left for the
   correction to cost. At 5 rounds / T=0.5 the same paired test gives **−8.4 pLDDT**
   (p=1.8e-35), present already at α=0. State it as a **trade-off at matched decoding
   budget**, never as a free lunch.

### 5.4 Host transfer — the central unresolved question

**At 650M it fails, and not by going null** (§56, one cell at matched **α**, r8×T4, gravy,
same starting proteins, 100M prior):

| cell | 8M efficacy | 8M pLDDT | 650M efficacy | 650M pLDDT |
|---|---|---|---|---|
| random + naive (default) | +0.068 | 68.27 | +0.016 | 67.91 |
| random + corrected | +0.200 | 67.41 | +0.111 | **69.98** |
| off_manifold + naive | +0.073 | 68.29 | −0.033 | 68.98 |
| **off_manifold + corrected (GPS-0)** | **+0.225** | 68.05 | **+0.133** | 66.24 |

The **efficacy half transfers** (correction +0.095 [+0.022,+0.172] on random, +0.163
[+0.072,+0.265] on off_manifold; GPS-0 over the default +0.117 [+0.045,+0.188]). The
**selection half inverts**: adding the density rule to the corrected arm costs **−3.69 pLDDT
[−6.67,−0.80]** and **−0.037 pTM [−0.075,−0.002]** — the only contrast significant on both
metrics at that host. The best-folding 650M cell is `corrected + random`, the correction
*without* the selection.

Confirmed at **matched efficacy** too (§57.1a), which is the comparison §56 said it could not
settle:

| `off_manifold` − `random`, corrected arm | raw | +comp (preregistered) |
|---|---|---|
| 8M | +1.78 [−0.37, +4.39] | **+2.49 [+0.23, +4.90]\*** |
| 650M | **−2.49 [−4.45, −0.75]\*** | **−2.47 [−4.38, −0.70]\*** |

and it replicates in the **naive** arm (8M +1.84\*, 650M −1.93\*), so it is the rule, not an
interaction with the correction.

**But four later measurements complicate the non-transfer, all pointing the same way:**

- **It is budget-dependent.** 650M/1B, `off_manifold − random` in the corrected arm:
  **−3.1 at 2.5% of positions, −2.7 at 5%, +1.9 at 10%** (property roughly matched at 10%:
  +0.560 vs +0.524). §56's cell is 32 edits, which at 8M is the budget where the effect is
  *weakest*. 8M's own shift **grows** with budget: +0.13…+2.21 at 32 edits, +6.28/+2.65 at
  64, +4.13 at 128 (§60.3). So the cross-host contrast as it stands compares 650M's only
  cells against 8M's weakest cells.
- **It is prior-dependent.** The same contrast in the same cell is −3.69 [−6.67,−0.80]\* with
  the **100M** prior and −2.51 [−5.46,+0.21] (n.s.) with the **1B** prior, and +1.88 (p=0.54)
  at the 1B prior's other cell (§60.2, §60.3 amendment). Every 650M number in the 9-cell grid
  carries the 100M prior. The user has since ruled: **1B prior always** — the 500M/100M grids
  are off-limits as reportable numbers.
- **The whole site-rule ordering inverts between hosts** (§63.2 / relatedness-a7, α=5,
  corrected, property / pLDDT):

  | rule | 8M/500M | 8M/1B | 650M/100M | 650M/1B |
  |---|---|---|---|---|
  | `relatedness` | +0.282 / 62.0 | +0.289 / 61.4 | +0.127 / 66.3 | +0.141 / 67.9 |
  | `random` | +0.207 / 64.3 | +0.201 / 64.5 | +0.158 / **68.3** | +0.161 / **68.7** |
  | `off_manifold` | +0.227 / **67.5** | +0.203 / **69.9** | +0.077 / 64.9 | +0.114 / 64.2 |

  At 8M the three rules lie on a trade-off line. **At 650M there is no line — `random`
  dominates both other rules on both axes.**
- **At the 1% significance rule, the selection axis gives nothing at either host.** Ten cells
  × two metrics, Wilcoxon, 99% CIs, Holm: **not one cell passes.** The only cell clearing even
  raw p<0.01 is 650M/1B pLDDT (p=2.1e-03) — and it is where GPS-0 is **worse** (−4.48). What
  survives on that figure is the **correction's** matched-property win (8M/1B +11.25
  [+0.06,+18.19], 650M/1B +7.99 [+1.89,+13.64] at 99%), not the selection's.
  *Open flag:* CLAUDE.md records §38.4's r10 selection contrast as p=4.9e-09; no per-cell test
  is within six orders of that, so §38.4 pooled something — α most likely, the one axis §51
  showed changes the answer.

**The one positive on the selection axis that is robust: matched efficacy on all three
properties** (§69, 8M, 9-cell grid × 4 rules, α ∈ {0,1,5}, 500M prior):

| property | arm | `off_manifold` − random, pLDDT | `+comp` |
|---|---|---|---|
| gravy | naive | +1.84 [+0.00, +4.04]\* | +1.78 [+0.04, +4.03]\* |
| gravy | corrected | +2.36 [+0.72, +4.33]\* | +1.78 [+0.18, +3.89]\* |
| charge | naive | **+2.90** [+1.14, +4.58]\* | +2.74 [+1.16, +4.38]\* |
| charge | corrected | **+3.02** [+1.69, +4.25]\* | +2.84 [+1.61, +4.01]\* |
| instability | naive | +2.18 [+0.41, +4.59]\* | +2.31 [+0.55, +4.69]\* |
| instability | corrected | **+3.67** [+1.82, +5.59]\* | +3.72 [+1.97, +5.55]\* |

Six of six, gated and ungated, and the two new properties give *larger* margins than gravy.
`relatedness` in the same frame is −1.28/−0.18 (gravy), −0.65/+1.32\* (charge),
+2.12/+2.30\* (instability) — so off-manifold beats **our port of** the published rule on two
of three and ties on the third (the "our port of" is not pedantry — see Appendix A). **Caveat: 8M and the 500M prior**, and it is the 9-cell budget grid, *not*
the r10 conjunction, so it does not close GPS-0's property coverage.


## 6. Scope, and what is NOT claimed

Everything in section 5.1–5.3 is measured at: **hydrophobicity only**, ESM-2-8M, **one
layer**, **masked positions only**, one GLP scale, n=40 held-out starts per cell. The 650M
evidence is section 5.4; the scope deviation (all layers / all tokens) is section 10.

- **Not that GPS produces natural proteins.** Every clean generation is structurally
  mediocre (pTM ~0.28 against ~0.74 for a natural protein), and the decoding loop lands at
  a **start-independent fixed point** reached by round 10 — `post = 0.171 + 0.200·start`,
  fixed point 0.214 (§13 finding 5, §30). Both arms land there, so **the naturalness claim
  fails for a reason unrelated to the prior.** Known cause; not fixed by GPS.
- **Not that the two ingredients are additive** (section 5.2).
- **Not that steering reaches sequence order.** It acts on composition. The order-specific
  share of the instability effect is 6%, 95% CI [−2%, 13%] — a bounded null.
- **Not that any naturalness metric is safe.** pLDDT and pseudo-perplexity are gamed on all
  three properties; pTM's behaviour depends on whether the junk happens to be foldable.
  Read the per-metric verdict every run. **Never filter on pLDDT** — a ≥70 cut takes a set
  from 8% to 38% junk.
- **Not that absolute diffusion loss measures quality.** Banned as a quality metric, within
  trajectories too (§19.3, §30); only paired within-α comparisons, as an operator
  diagnostic.
- **Not that the prior *acts*.** Across §28–§31, §54 and §63.2, the prior ranks well and intervenes
  poorly: the same density statistic that selects sites usefully does nothing as a term
  inside a decoder's edit score. **"The prior ranks, it does not act"** is the most robust
  generalisation this branch has produced, and GPS is built to use it that way.

---

## 7. The version registry


Append-only (§44). Each verdict is tied to a specific cell; renaming an entry moves the
evidence out from under it.

| version | what it changes | flags | status |
|---|---|---|---|
| **GPS-0** | **the baseline conjunction**: density site rule + the correction, no blend | `--mask-selection off_manifold`, corrected arm | **measured, the baseline** (§38.4, §46) |
| **GPS-1** | `z(gain) + ν·z(density)` — a weighted **sum** over all L | `--mask-selection gain --selection-nu ν` | measured — **discarded** (§40, §42.1) |
| **GPS-2** | density **prescreen** to top-m, then rank those by gain | `--mask-selection gain --mask-prescreen m` | measured — **discarded as quality, kept as cost** (§43) |
| **GPS-R** | rank by `repair` = what the correction buys per position | `--mask-selection repair` | measured — **discarded**, on the line (§45) |
| **GPS-I** | rank by `interaction` = how much *more* the correction buys because the push happened | `--mask-selection interaction` | measured — **discarded**, on the line (§45) |
| **GPS-L** | rank by the **edit's price** under the prior, `dL = L(steer(h))−L(h)`, cheapest first | `--mask-selection edit_price` | measured — **discarded, significantly worse** (§55.4) |
| **GPS-B** | beam decoder, edit score `ΔPLL + λ·Δrepair` | not implemented | **condition failed** (§45) — stays unbuilt |
| **GPS-D** | beam decoder at λ=0: steered-PLL edits, correction inside the marginal | `--decoder beam --n-edits E` | measured — **BLOCKED on its own precondition** (§52) |
| **GPS-S** | per-**substitution** property gain on the beam's edit score | `--decoder beam --beam-prop-mu μ` | built + preregistered (§53); μ cells ran but their **baseline is invalid** (§53.3) — **uninterpretable** |
| **GPS-O** | beam + `λ·resid(density \| pppl)`, the orthogonal part of the density | `--decoder beam --beam-density-lambda λ --beam-density-mode resid` | measured — **discarded**, null on both axes (§54) |
| **GPS-M** | beam + `λ·z(density)`, raw | not implemented | designed (§47.2), argued near-redundant with `ΔPLL` |
| **GPS-G** | steering fused **into the sampler** (guidance, not push-then-correct) | `docs/PLAN_steps_3_4.md` | designed, never run; η=0 control still undefined |
| **GPS-W** | steer **all layers, all tokens** (Huang §3.2) instead of one layer / masked positions | partly superseded by §63.2's scope axis | **scope half now measured** (§63.2) |
| **GPS-P** | correction strength as a continuous knob (naive↔corrected) | not implemented | designed (§47.6); possibly step 4's η under another name |
| **GPS-A** | anneal α over rounds | not implemented | **discarded by argument** (§47.7) — α saturates (§17.5) |

Not in the registry but on the same axis: **GPS-X**, the exchange-rate rule
`z(gain) − κ·z(dL)`, which lost its premise when GPS-L showed the price term costs
foldability on its own (§55.4).

---

## 8. The selection-axis extensions — GPS-1, -2, -R, -I, -L


All four replace GPS-0's density rule with something else. **All four are discarded, and
none of those verdicts touches GPS-0.**

### 8.1 The landscape they all live on (§42.1, §45.1, §55.4)

Fifteen rules on ONE cell — gravy, R8×T4, 20 starts/direction, α ∈ {0,1,5}, corrected arm,
n=39 paired inits, coherent bootstrap. `docs/figures/selector_landscape.png`.

| rule | efficacy | pLDDT | Δeff vs random | ΔpLDDT vs random |
|---|---|---|---|---|
| gain (ν=0) | **+0.323** | 65.7 | **+0.122 [+0.002, +0.244]** | −1.75 [−5.11, +1.58] |
| gain ν=0.25 | +0.319 | 66.7 | **+0.118 [+0.005, +0.230]** | −0.73 [−4.64, +2.94] |
| gain ν=0.5 | +0.268 | 65.8 | +0.068 [−0.029, +0.170] | −1.61 [−5.29, +1.92] |
| gain ν=1 | +0.227 | **68.8** | +0.027 [−0.067, +0.124] | +1.46 [−2.44, +5.60] |
| gain ν=2 | +0.209 | 66.8 | +0.008 [−0.077, +0.090] | −0.58 [−4.02, +2.96] |
| composite λ=1 | +0.282 | 64.1 | +0.081 [−0.015, +0.178] | −3.21 [−7.50, +1.01] |
| composite λ=3 | +0.222 | 65.4 | +0.021 [−0.070, +0.114] | −2.02 [−5.81, +1.68] |
| composite λ=10 | +0.252 | 64.8 | +0.051 [−0.047, +0.148] | −2.56 [−7.41, +2.24] |
| **random** | +0.200 | 67.4 | — | — |
| relatedness (our port of Huang's — Appendix A) | +0.250 | 61.1 | +0.048 [−0.037, +0.134] | **−6.33 [−9.81, −2.92]** |
| off_manifold (GPS-0) | +0.225 | 68.1 | +0.025 [−0.052, +0.107] | +0.67 [−3.37, +5.05] |
| GPS-L `edit_price` | +0.232 | 64.2 | +0.033 [−0.024, +0.090] | **−3.19 [−6.57, −0.14]** |

**No rule moves both axes.** Only two have a positive point estimate on each (gain ν=1,
off_manifold) and all four of those intervals cover zero. The only efficacy gains whose
interval excludes zero (gain ν=0, ν=0.25) sit **below** random on pLDDT. **The only two
well-resolved foldability cells are `relatedness` and `edit_price`, and both are resolved on
the wrong side.** Height in that figure is partly a trade, so the verdict is always the
matched-efficacy regression, never a y-coordinate.

### 8.2 GPS-1 — the sum (§40, §42.1)

`z(gain) + ν·z(density)`; ν walks from pure `gain` (ν=0) to `off_manifold` (ν→∞).
**Verdict: the ν axis buys no foldability at all** — non-monotone, every interval covering
zero — so raising ν only spends property. Setting ν ∈ [0, 0.25]; the knob very nearly
collapses to pure gain. It moves **efficacy only**.

### 8.3 GPS-2 — the filter (§42.2, §42.3, §43)

The diagnosis of why the sum failed: a weighted sum lets a high property score override a
terrible density; it cannot express "never edit a site the prior hates". An **intersection**
can. So: score all L by the cheap density, keep a pool of m≪L, run the expensive `gain`
forward only on those m, mask the top T by gain within the pool. m=1.0 reproduces pure gain
**byte-for-byte** (the identity smoke caught a real ordering bug); m=k collapses to
`off_manifold`.

| arm | efficacy | pLDDT | pTM | pLDDT above the gain→off_manifold chord |
|---|---|---|---|---|
| gain (m=1, the parent) | +0.323 | 65.66 | 0.397 | — |
| GPS-2 m=0.5 | +0.279 | 66.61 | 0.381 | −0.095 [−3.785, +3.491] |
| GPS-2 m=0.25 | +0.305 | 66.55 | 0.389 | +0.478 [−2.341, +3.111] |
| off_manifold (m=k) | +0.225 | 68.05 | 0.404 | — |

**Discarded on quality: it lands on the chord between its parents** — "the ν result in a
different coordinate". Changing the *shape* from a sum to a filter did not change the
outcome.

**Its one positive result is a cost result, and it refutes the prediction written before it
ran.** §42.3 had argued from the measured orthogonality of `gain` and density
(Spearman −0.057, top-4 overlap at the 4/L chance rate) that a density-chosen pool contains
a gain-top site with probability m/L, so **"the fraction of compute saved and the fraction of
gain's best sites discarded are the same number"** — concluding "same ranking but cheaper"
was dead in advance. Measured, at m=0.25 (75% of candidates discarded before the expensive
forward) efficacy is **+0.305 against the parent's +0.323**, inside the noise, at ~4× less
compute on that step. The premise was wrong in a specific way: orthogonality says the pool
does not *preferentially* contain gain's best sites, which is true; it does not follow that
losing them costs efficacy — that step assumed gain's advantage lives in a few special
positions. It does not. **`gain`'s efficacy is robust to discarding most of its candidates**
(many near-equivalent sites, T=4 per round). The ~4× is an inference from where the compute
goes and has **never been timed**.

### 8.4 GPS-R / GPS-I — the push × repair square (§45)

Writing `s_<push><repair>` for the expected property at a position: `gain` = `s_ps − s_0s`,
`gain_norepair` = `s_p0 − s_00`, **GPS-R `repair`** = what the correction buys per position,
**GPS-I `interaction`** = how much *more* the correction buys because the push happened.
GPS-I is the one contrast that **cannot exist without a generative model** — a covariance
scores typicality but cannot map an off-manifold activation back, which is what produces the
distributions being differenced.

**Verdict: both land on the trade-off line** fitted on the other thirteen rules (−1.17 and
+1.61 pLDDT above it, both intervals covering zero), and **neither separates from a uniform
draw on either axis**. Both **degenerate to a uniform draw in the naive arm by construction**
(no correction to difference; recorded in `sel_degenerate_rounds`), so a corrected-vs-naive
gap in those cells is not a selection effect.

**This killed GPS-B by its own preregistered condition**: `Δrepair` carries no site-selection
signal, so the beam variant that would have scored edits by it stays unbuilt.

### 8.5 GPS-L — the edit's price (§55.3, §55.4)

Rank by `dL = L(steer(h)) − L(h)`, cheapest first: "make the edit the prior objects to least".
**Discarded: efficacy null vs random (+0.033 [−0.024,+0.090]) and foldability significantly
WORSE (−3.19 pLDDT [−6.57,−0.14]).**

Its preregistered prediction is also **refuted**, which is the useful part: §55.3 predicted
the cheap end would approximate `off_manifold` (from Pearson(dL, L) = −0.740) and the cell
would be a noisy re-run of the baseline. It is not — the two sit **3.85 pLDDT apart** with
equal efficacy. So the **price axis is a genuinely different ordering from the state axis**,
and worse than it on both. Mechanism: the energy flattens away from the mode (dL
+0.323/+0.244/+0.157 by typicality quartile), so "cheapest edit" reaches largely the same
population as "worst residue" through a noisier statistic, and the noise costs 3.85 pLDDT.
**"Repair the worst residue" and "make the cheapest edit" are not the same instruction, and
only the first one works.**

The mirror arm `edit_price_hi` (the expensive end — what the hydrophobic-core intuition
actually points at) was never run.

### 8.6 `gain` itself is null on the rounds grid (§49)

Worth separating from the blends: `gain` is null against random at r1/r10/r30
(p=0.81/0.046/0.32 — the middle cell failing §29's own p<0.01 rule), while `off_manifold`
out-margins it four to one at r30 (+0.046 vs +0.012 pTM). GPS-0 keeps its selector, and "the
selection axis is saturated" stopped being a one-cell claim.

Coverage limit worth knowing: `gain` **cannot currently run on charge** —
`run_steering.py` refuses the rule for any property that does not decompose over residues,
and charge's fixed N-/C-terminal pKa terms break the per-residue decomposition. §41 argues
the refusal is **stricter than the mathematics requires**: the side-chain part decomposes
exactly and the terminal terms are constant in which residue is written at an interior
position, so they **cancel in a gain difference** everywhere but the two termini. GPS-S's
`substitution_weights` already exploits exactly this (charge exact to 7e-17 in the interior,
4.4e-3 at the termini only), so charge *is* available there. Unfixed.

---

## 9. The decoder axis — GPS-D, -S, -M, -O


The motivation is fact (b) of section 4: masked Gibbs rewrites ~390 residues over 30 rounds and reaches a
**start-independent fixed point**, so where the protein started buys almost nothing. A beam
decoder makes E single-residue edits from the real seed and has no such fixed point by
construction. Pilots: **pTM 0.41–0.49 and 2.5–4.6% degenerate at E=5–50**, against Gibbs's
0.29 and 8.5%. `--decoder beam` already applies steering *and* the correction inside the
per-position marginal matrix, so the property enters exactly as in Gibbs.

### 9.1 GPS-D — the plain beam (§52)

§47.1 preregistered the kill condition: **that the foldability advantage is just "it edits
less"**, so the comparison had to be at matched efficacy. Measured: **no matched point
exists.**

| knob | range swept | efficacy reached |
|---|---|---|
| α (E=10, naive) | 0 → **20** | +0.00 → +0.147 |
| α (E=10, corrected) | 0 → **20** | +0.00 → +0.082 |
| E (α=1 relative, corrected) | 5 → **50** | +0.03 → +0.26 |
| **Gibbs r30, α=1, corrected** | | **+2.27** |

**Gibbs sits ~9× above the beam's entire measured envelope**; a 20× increase in α buys +0.08
and is flat from α=3. The saturation is in the **acceptance**: edits are accepted by `ΔPLL`,
which vetoes the extreme substitutions the pushed marginals propose — the same objective
credited for the beam's low junk rate.

What *is* in range, from the local slope rather than a fit through it (α=1, corrected, gated,
beam-minus-Gibbs paired):

| E | efficacy vs Gibbs | pLDDT vs Gibbs | pTM vs Gibbs |
|---|---|---|---|
| 5 | −2.202 | **+9.31** (p=4.6e-05) | +0.224 |
| 10 | −2.196 | **+7.64** (p=6.9e-04) | +0.204 |
| 25 | −2.110 | +4.53 (p=0.044) | +0.158 |
| 50 | −1.967 | **+0.80 (p=0.59)** | +0.100 (p=0.0032) |

Over E=5→50 the beam closes **0.235** of the efficacy gap and spends **8.51 pLDDT** doing it
— about **37 pLDDT per unit of efficacy**. Closing the remaining 1.967 at that rate costs
~73 pLDDT, and the beam only has 75. **The beam exhausts its entire foldability advantage
before reaching Gibbs's efficacy** — it is already null at E=50. That recovers "one shared
curve" from an in-range slope. (pTM does *not* replicate the exhaustion: +0.100, p=0.0032 at
E=50. pLDDT is the conservative read.)

**Verdict: blocked on its own precondition, not discarded on the merits.** The kill condition
is met: it edits less, *and* it also steers ~9× less. Two things would unblock it, neither
cheap: (a) E on the order of Gibbs's ~390 resample events — a multi-job resume, and §52.3
predicts it arrives with no foldability left; or (b) **a beam whose acceptance is not `ΔPLL`
alone**, which is a different method.

A separate warning §52 produced: the "does Gibbs lie on or below the beam frontier" test
returned **all 24 cells `EXTRAPOLATED`** by 2.3–19.0 beam spans, with physically impossible
predictions (pLDDT 88.2 and 113.0, pTM −0.6). **Do not quote a single residual from that
JSON.**

### 9.2 GPS-S — the per-substitution term (§53, built, uninterpretable)

§52 *localised* the failure in the acceptance, and every term tried anywhere on this branch —
all fifteen Gibbs site rules and both beam density modes — is **per-position**. GPS-S is the
first **per-substitution** term:

```
score[k,a] = ΔPLL[k,a]/T + λ·z(term_k) + μ·z(σ·(w[a] − w[x_k])) + Gumbel
```

with `w = substitution_weights(property)`, σ = ±1 for up/down. It costs **zero extra forward
passes** — for a compositional property the per-residue weight is exact, so the (L,20) matrix
is a table lookup (against the density term's measured +18.3% per cell). Weights are derived
from the property registry's own `score` by probing, not tabulated, and verified against a
recomputed delta — a check that immediately earned its place: probing at index 0 contaminated
every weight with the N-terminal pKa and `charge` came back with weights for two uncharged
residues. `instability` is refused at parse time (a dipeptide sum has no per-residue weight).

A hard bound computed before the GPU: E single-residue edits can move GRAVY by at most
`9.0·E/L` (the Kyte–Doolittle span) with perfect substitutions and no regard for likelihood.

**Status: μ=1,2,4 ran at 480 rows each, but the μ=0 baseline is invalid and nothing is
readable yet** (§53.3). The baseline cell was generated before `--beam-prop-mu` existed, and
the identity check meant to validate it **failed for a reason that is a general trap in this
repo**: `sample_id` is a running counter over rows written and the per-generation seed is
`seed·1_000_003 + sample_id`, so **the seed is keyed on a row's position in the output order,
not on which protein it is**. `--max-heldout 2` renumbers every row, so a subset cell can
never reproduce a full-n parent however inert the new term is. One full-n μ=0 cell unblocks it.

### 9.3 GPS-M and GPS-O — density on the edit score (§47.2, §47.3, §48, §54)

**GPS-M** (raw `λ·z(density)`) was registered as a predicted near-redundancy: Spearman(GLP
loss, pseudo-perplexity) = **−0.589** on clean rows, so raw density largely *is* pppl with
the sign flipped — and the beam's first term already is pppl. Never implemented; registered
as the control for GPS-O rather than a method.

**GPS-O** uses the part of the density that `ΔPLL` does *not* contain: regress GLP loss on
pppl and score with the **residual**. It was the version "worth building", because the
residual is the one measurement on this branch where both axes moved together: as a
**post-hoc selector**, `resid_high` gives **0% degenerate AND 59.3 clean pLDDT**, where
`pppl_high` is junk-free but unfoldable (46.4) and `glp_high` folds (61.1) but doubles the
junk. Neither raw signal gets both.

That finding was **exploratory** (~6 selectors × 2 k values on the same three runs), so §47.3
made GPS-O conditional on confirming it out of sample. Done (§48), on 650M + thermo runs that
contributed nothing to the search, n=3660 rows, stratified within each α × arm × direction
cell: **the junk-removal half replicates and is GLP-specific** (`resid_high` at k=0.20: 0.8%
degenerate, p=1.7e-05, clean pLDDT +2.8, p=2.5e-04); the foldability half does not replicate
at the tight operating point.

**Then GPS-O itself: null on both axes** (§54). Efficacy inert — all 18 contrasts (3λ × 3α ×
2 arms) p≥0.095, |effect|≤0.019, against steering effects of +0.3 to +1.8 in the same units.
Foldability inert — all 36 contrasts' intervals cover zero; the largest (+2.08 pLDDT) does not
survive ungating. Degenerate fraction **flat: 2.50% at λ=0 against 2.92/2.50/2.50%**.

**This is the sharpest statement of fact (c) (section 4) in the whole record.** The same statistic, on the
same runs, removes junk reliably as a *post-hoc ranker* of finished sequences and removes
**none at all** as a *term that chooses edits*. Two things not to misread: 17 of 18 pLDDT
cells are positive (mean +0.80) but the cells **share inits and share the reference arm**, so
a sign test over them is invalid and no valid pooled test exists (pooling over α is what §51
banned); and even a real +0.8 pLDDT moves one axis, which is the bar every selector already
failed.

---

## 10. The scope axis — GPS-W, partly measured (§63.2)


We steer **one layer** on **masked positions only**; Huang et al. §3.2 steer **all layers and
all tokens**. That deviation sat on the open list for months and is the only entry that can
invalidate *existing* numbers rather than add new ones. The push × repair square finally
tested the token half (650M + 1B prior, R8×T4, gravy, α=5, n=39, both arms, gated):

| push | repair | naive eff / pLDDT | corrected eff / pLDDT |
|---|---|---|---|
| masked | the masked T (GPS-base) | +0.016 / 67.8 | **+0.126 / 70.6** |
| all L | all L (Huang-faithful) | +0.067 / 66.7 | **+0.228 / 67.5** |
| all L | 4 highest-loss | +0.067 / 66.7 | +0.008 / 69.6 |
| all L | 4 at random | +0.011 / 68.2 | −0.000 / 68.1 |
| probe | 4 highest-loss | +0.017 / 67.6 | −0.020 / 71.6 |
| probe | 4 at random | −0.041 / 71.1 | −0.024 / 70.5 |

1. **The scope is a real effect.** All-L push + all-L repair beats the masked default by
   **+0.102 ± 0.030 ΔGRAVY** at a cost of **−3.12 ± 0.99 pLDDT** and −0.038 ± 0.017 pTM. The
   naive arms alone carry +0.050 ± 0.016 of it. Huang et al. were right that scope matters.
2. **The repair *aim* is null**, in the design built to give it its best chance (picking 4 of
   L≈134, the targeted and random sets essentially never coincide): off_manifold − random is
   +0.008 ± 0.046 ΔGRAVY / +1.46 ± 1.39 pLDDT under `all`. **§28's site-selection result does
   not extend to repair selection.**
3. **Restricting the repair destroys efficacy** (section 4 above).
4. **An unplanned internal noise floor:** `all/off4` and `all/rnd4` must have identical naive
   arms, and they differ by 0.056 ΔGRAVY, because the repair draw consumes the RNG stream.
   **The aim contrast (+0.008) is six times smaller than the gap between two cells that must
   agree.** Quote the null with that number attached.

Still open on this axis: one host, one cell, one property, α=5 only — and the **layer** half
of GPS-W (all layers) has never been touched.

An earlier, related null: **targeted correction** (§59) — repair the m most off-manifold of
the T masked positions — is null at p=0.81 on its primary contrast, and by §28's stronger
rule the two ends do not differ from each other either, so the axis **orders nothing**.

---

## 11. Designed and never run


- **GPS-G — guidance inside the sampler** (step 4). Authoritative task list:
  `docs/PLAN_steps_3_4.md`. Instead of push-then-correct, fuse the steering into the sampler.
  **Known blocker: the η=0 control must be redefined before launching** — SDEdit still runs
  at η=0, so η=0 is not the identity and cannot serve as the no-op arm.
- **GPS-P — correction strength as a continuous knob.** Today the correction is binary. A
  knob turns §46's "conjunction, not synergy" from two points into a dose–response curve.
  **Likely redundant with step 4's η — resolve that before building.** Also now constrained
  by §59.4: the correction's efficacy half is **joint, not dose-linear**, so a partial dose
  may simply be no dose.
- **GPS-M** (section 9.3), **GPS-B** (killed by §45), **GPS-A** (discarded by argument: α saturates).

---

## 12. What is open, in the shape a formulation discussion should care about


1. **GPS-0's property coverage.** The conjunction is **gravy only**. §69 gives the *site rule*
   on all three properties at matched efficacy (6/6 positive) but that is the 9-cell budget
   grid, not the r10 conjunction, and it is at the retired 500M prior.
2. **The host transfer is the paper-deciding question and is currently a tangle of
   confounds**: §56's failure is at matched α, one cell, 100M prior, 32 edits — and all four
   of those turn out to matter (budget-dependent, prior-dependent, and the 1% rule finds
   nothing at either host). The missing decisive cells are `off_manifold` at **r16×T4 and
   r16×T8 on 650M with the 1B prior** — the high-budget end at the standard prior.
   A cheap non-size hypothesis for the non-transfer: the two hosts are hooked at different
   **relative** depths (layer 4/6 = 0.67 vs layer 18/33 = 0.55), because layers were chosen
   for having a released InterPLM SAE. If the density rule depends on relative depth rather
   than parameter count, the failure is a result instead of an excuse.
3. **The naturalness claim is still unwon, and the reason is the decoder, not the prior**
   (fact b). Neither defensible operating point reaches natural foldability (pTM ~0.28–0.33
   against 0.74 for a natural protein). GPS-D was the attack on this and it is blocked on its
   acceptance rule.
4. **Matched efficacy as an estimand is itself breaking down.** On the r10×fraction dose grid
   all six panels have data and the statistic **still does not resolve**: every matched-property
   delta spans zero, and on instability no baseline pair *brackets* the corrected arm at either
   host. The reason is structural — the estimator needs the naive arm's gain to bracket the
   corrected arm's, and past ~34 edits the correction gains so much more that no naive cell
   reaches it. **The correction working is what breaks the estimand.** More cells will not fix
   it; the open route is the **alpha axis** (the naive arm is not flat on this grid, contrary
   to CLAUDE.md's blanket statement, which describes the r30 relative-alpha family).
5. **The selection axis is saturated.** Fifteen rules, one cell each, one clearly-resolved
   foldability interval and it points down. Nothing on it beats the trade-off line. A
   sixteenth selector is explicitly not on the list.
6. **A seed-variance term the CIs do not contain**: 2.31 pLDDT between-run SD, a measured
   5.4 pLDDT disagreement between two runs of the same cell, a 2.9 pLDDT three-seed range on
   the correction contrast — **on pLDDT only**. Single-seed pLDDT margins under ~3 are
   directions.
7. **Writing the paper's GPS section.** It is a placeholder today (section 15); whatever
   replaces it must state which version and which cell its numbers come from.

---

## 13. Measurement rules that constrain how any new version can be reported


Hard-won; violating them has produced wrong conclusions in this project at least once each.

1. **Always difference against the arm's own α=0 run** (`steering_attributable`). The
   correction moves the property at α=0; a raw corrected-vs-naive gap is not a steering effect.
2. **Never pool over α.** §51: the correction's foldability effect **changes sign** with α, so
   a pooled estimate is cancellation. Every foldability claim carries its α.
3. **Never filter on pLDDT.** A pLDDT≥70 cut keeps 87% of degenerate sequences and 12% of
   clean ones, taking a set from 8% to 38% junk. "Fraction passing" is an *outcome*, never a
   selection step — the arms also survive at different rates, so filtering then comparing is
   survivor-biased.
4. **Check metrics on the REJECTED rows, not only the kept ones.** The sequences the gate
   rejects score *better* than clean output on pLDDT (67 vs 54, p=3e-06) and pseudo-perplexity
   (7.3 vs 14.8, p=7e-18). A pppl-vs-pLDDT correlation on kept rows alone looks like mutual
   validation and is shared bias.
5. **No naturalness metric is safe, and which one fails depends on the property.** pLDDT and
   pppl are gamed on all three; pTM is indistinguishable on hydrophobicity, *discriminates* on
   charge (junk is poly-acidic, hence disordered), and is *gamed* on instability (junk is 43%
   Val, which reads as a confident β-sheet). Read the per-metric verdict every run.
6. **Do not tighten the degeneracy gate on complexity.** It is calibrated: it rejects 3/80
   (3.8%) of real proteins against 2.9% of our output. Complexity is affected by the
   treatment, so gating on it removes the successfully-steered sequences (SEG's standard
   2.2-bit trigger would reject 75% of the natural starts). Quote effects **gated and
   ungated** — they agree to ~1%.
7. **Absolute diffusion loss is banned as a quality metric**, including within-trajectory
   monitoring: both arms score below the real-activation baseline, and the loss is *flat*
   within a trajectory (higher at the last round than the first in 11/24) while pTM collapses.
   Only paired within-α comparisons, as an operator diagnostic.
8. **`--alpha-mode relative` for any cross-property comparison.** Raw α is in units of 1/‖v‖
   and the three vectors have different norms, so a shared raw grid is three different
   perturbation sizes. Raw stays the default because the existing runs used it.
9. **Baseline discipline:** compare foldability against the held-out set the run actually
   generates from, never a pooled average.
10. **The run log's divergence number is not the statistic.** `stdout.log` reports it pooled
    over directions, ungated, unpaired: on one cell it read +0.468 where the landscape
    statistic on the same rows is +0.232.
11. **Byte-identity checks must match the parent's row count and row ORDER exactly** (section 9.2) —
    the seed is keyed on a row's position in the output file.
12. **One definition per thing.** The degeneracy gate and contrast resolution live in
    `glp_plm/eval/steering_properties.py` and nowhere else; the gate once had seven copies and
    one had drifted, so a script silently analysed a different row set from the numbers printed
    beside it.

---

## 14. Running it, and what it writes

### 14.1 Key knobs

| flag | what it controls |
|---|---|
| `--exp-name` | **required**, unique — metrics/figures redirect is keyed on it |
| `--property` | `gravy` (default), `charge` or `instability` |
| `--alpha-mode` | `raw` (default) or `relative`. **`relative` for any cross-property comparison** — see below |
| `--match-length` | force the contrast sets onto a shared length distribution (build-time only) |
| `--alphas` | steering strengths to sweep |
| `--directions` | `auto` (default), `up`, `down`, or `up,down` |
| `--t-start` | SDEdit noise level. Default 0.5 for A, **0.7 for B** |
| `--mask-fraction` / `--n-rounds` | edit budget. Default 1.0/100 for A, 0.10/30 for B |
| `--temperature` / `--sample-mode` | resampling sharpness (default 1.0 / `sample`) |
| `--mask-selection` / `--n-mutations` | `random` (default) or `relatedness` |
| `--fold` | ESMFold pLDDT in-loop. **Exp A only** — for Exp B use the separate fold stage |
| `--t-start-pilot` / `--generation-pilot` | sweeps that exit before the main run |

`--alpha-mode relative` **requires an explicit `--alphas`**: the raw default grid means a
different perturbation in those units, and the point of relative mode is one grid shared
across properties, which cannot be derived from a single property's scale. Run the
contrast builds first and pick the grid from the `alpha_scale` each one reports. The
contrast build also reports the **length gap** between its two sets in pool-SD units and
warns above 0.25 — if it warns, rebuild with `--match-length --restart`, or the vector
partly encodes length rather than the property.

### 14.2 End to end

```bash
sbatch --account=ehpc394 launchers/submit_steering.sh B <UNIQUE-NAME> <config> "<alphas>" "" \
  --property charge --alpha-mode relative \
  --ckpt <...>/glp_final.pt --scaler <...>/rep_statistics.pt
sbatch --account=ehpc394 launchers/submit_fold.sh <run-dir>      # ESMFold2 pLDDT/pTM
$GLP_VENV/bin/python scripts/plots/plot_steering_report.py       --run-dir <run-dir>
$GLP_VENV/bin/python scripts/analyze_steering_naturalness.py --run-dir <run-dir>

# once two or more properties have been run:
$GLP_VENV/bin/python scripts/analyze_property_specificity.py \
  --run-dirs <gravy-run>,<charge-run>,<instability-run> --out-run-dir <run-dir>
```

The specificity matrix defaults to `--match-on effect`: each property is read at its own
alpha, chosen so the on-target divergence is closest to `--target-effect` (1 SD). Reading
all three at one alpha instead (`--match-on alpha`) makes whichever property was pushed
hardest look least specific, which is a fact about the grid, not the direction. A property
whose grid does not bracket the target is flagged as unmatched rather than silently used.

The fold stage runs in a **separate Python 3.12 venv** (ESMFold2 needs `esm`,
which the project venv does not have and cannot get — MN5 is offline), so its
launcher deliberately does not source `env_mn5.sh`. ~2.6 s/sequence, resumable.

### 14.3 Outputs

`runs/<run>/steering_diffmean_{hydro,charge,instability}_<name>/` —
per-sequence CSV (`expB_diffmean_<property>.csv`),
`fold_confidence.csv` sidecar (keyed on `sample_id`, with `seq_sha1` so it
cannot be merged against regenerated sequences), `metrics/summary.json`,
`run_summary.md`, and `figures/`.

Figures describe **what is plotted, not what it means** — interpretation
belongs in the paper caption, and a claim baked into a PNG went stale against
its own panel once already.

| figure | shows |
|---|---|
| `fig_divergence` | the two trajectories separating; the headline |
| `fig_dose_response` | effect and structural confidence vs alpha, shared axis |
| `fig_baseline_drift` | what the correction does with no steering |
| `naturalness_axis_gate_check` | which metrics the rejected sequences fool |
| `pass_rate_*` | confidently-folded yield as an outcome |
| `off_manifold_diagnostic` | GLP loss vs alpha, with one correction pass |
| `generation_tradeoff` | operating points (from `plot_generation_tradeoff.py`) |
| `property_specificity` | steered × measured matrix, and its residual after the natural coupling |
| `decoding_fixed_point` | natural vs post-decoding pTM for every start set; the loop's fixed point |
| `alpha0_drift` | what the correction does at zero steering, per property, in natural SD |
| `instability_mechanism` | composition vs order split of the instability effect |

Cross-property artefacts come from `scripts/analyze_cross_property.py`, which also
writes `tables/*.tex` (booktabs, ready to `\input`). The copies used by the paper
live in `docs/figures/steer3_*.png` and `docs/tables/`.

### 14.4 Code pointers

| what | where |
|---|---|
| the loop, all flags | `scripts/run_steering.py` (Exp B) |
| property registry, degeneracy gate, contrast resolution | `glp_plm/eval/steering_properties.py` |
| contrast building | `scripts/build_property_contrast.py` (`--match-length`; check the length-gap warning) |
| cluster launchers | `launchers/submit_steering.sh B <UNIQUE-NAME>`, `submit_huang_regime.sh`, `submit_fold.sh` |
| folding | separate stage, own Python 3.12 venv (project venv has no `esm`) |
| the selector landscape | `scripts/plots/plot_selector_landscape.py` → `docs/figures/selector_landscape.png` |
| the 2×3 ablation (the criterion's figure) | `docs/figures/ablation_2x3.png` |
| beam score plane | `scripts/plots/plot_beam_score_landscape.py` → `docs/figures/beam_score_landscape.png` |
| matched efficacy | `scripts/plots/plot_hre_matched_efficacy.py` (has `--property`, has **no schedule axis**) |
| cross-host curve shift | `scripts/plots/plot_curve_shift_hosts.py` |
| the full notebook | `docs/steering_history.md` — §13 (the Exp B rebuild), §19 (the reopenings), §38–§57 (the GPS arc), §59–§69 (the 1B-prior era) |

Two naming traps that have each caused an inverted reading: **`GPS_BASE` in
`plot_matched_property.py` is `random|corrected`, NOT GPS-0**; and steering runs need a
**unique `--exp-name`**, because `RunLogger` keys on the leaf directory alone and a shared
leaf silently clobbers the previous run's metrics and figures.

---

## 15. Where GPS lives in the paper

`docs/main_icml.tex` (the current paper) mentions GPS in four places, **all of them
placeholders** (confirmed by the author, 2026-12-21):

| where | what is there now |
|---|---|
| introduction, contribution (iv) | "a selection rule that uses the same prior to choose *which* positions to rewrite", followed by `\todo{TBR}` |
| Algorithm `alg:gps`, in `\subsection{How far can a property be moved?}` | a placeholder procedure (below) |
| `\subsection{Generative Prior Steering (GPS)}` (`sec:steering-gps`) | **empty** — the heading and label only |
| appendix Algorithm `alg:steer` (`app:steer-algo`) | GPS "additionally sets \textsc{select}"; GPS settings k=3, R=9 at B=15%, no replacement across rounds |

**The placeholder is not a definition, and must not be read as one.** `alg:gps` sketches a
blended score — Huang et al.'s *relatedness* `s_p` and a GLP *pull-back* score `d_p`
combined with a mixing weight λ into `τ_p` — and cites `eq:relatedness`, `eq:pullback` and
`eq:tau`, none of which is defined in the `.tex`. None of it is measured, it has no
registry entry, and nothing in sections 5–11 is about it. **GPS means GPS-0 (section 2)**
until the paper's section is written.

Two things to check when the placeholder is replaced:

- **If the paper keeps a blended score,** it is a new version, not GPS-0: it needs its own
  registry letter (append-only, §44) and its own cells, and it has to clear the bar every
  blend so far has failed — GPS-1, GPS-2 and composite λ all land on the chord between
  their parents (section 8).
- **Quote GPS-0's numbers only with GPS-0's cell.** Section 5's results are the density
  rule at r30/r10 with replacement; the appendix's GPS settings (k=3, R=9, B=15%, no
  replacement) are a different cell family.

### 15.1 Framing: the paper sells the prior, not the method

Kept from the 2026-10-28 consolidation because it still applies, whichever GPS the paper
ends up reporting. The paper's thesis is **the GLP as a tool for interpretability and
steering**; GPS is **evidence for that thesis, not the product**:

- **The prior is the subject of the sentence, GPS is the demonstration.** Say what is held
  fixed (vector, layer, budget, decoder) so that the uses of the density account for the
  whole difference.
- **GPS inherits the paper's asymmetry and should say so.** Its larger, more robust
  component is the one where the density is *read* (ranking positions); the component where
  it *acts* is the one whose sign depends on steering strength. That is the asymmetry the
  conclusions close on — "the prior ranks, it does not act" — which is why GPS strengthens
  the thesis instead of competing with it.
- **Report the selection effect's round-count range, not its best cell** (−0.2 / +6.0 / +8.5
  pLDDT at r1/r10/r30, pTM negative at r1), and state which properties the selection was
  measured on.

---

## 16. The one-paragraph summary, if only one thing is carried forward


The prior has **two possible jobs** in a steering loop, and they have come out
asymmetrically. **Deciding what to write** — the SDEdit correction — works, robustly: it
produces the property effect, it transfers to 650M, it survives re-embedding (attenuated to
~5%), and it is the only half that passes a 1% significance rule on the matched-property
figure at both hosts. But it is not free, it is not dose-divisible, and a large part of what
it buys is a **fixed compositional bias** applied everywhere rather than a targeted edit.
**Deciding where to act** — any rule scored by the prior's density — is saturated: fifteen
rules sit on one trade-off line, the best of them (`off_manifold`) wins at matched efficacy
on all three properties at 8M and **inverts at 650M**, and every attempt to combine it with
a property-gain term (sum, filter, residual) lands on the chord between its parents. And
every attempt to make the prior **act** rather than **rank** — choose a substitution, choose
a stopping round, choose where to repair — comes back null, including the one statistic that
demonstrably works as a post-hoc ranker of the same runs. The open frontiers are therefore
**not another selector**: they are the decoder's acceptance rule (where GPS-D's efficacy
ceiling lives), in-sampler guidance (never run), the scope deviation (half-measured, and the
measured half is a real effect), and resolving the host transfer at the high-budget end with
the 1B prior.

---

## Appendix A. The `relatedness` baseline, checked against the released code


Added 2026-12-14 after the question was raised in session; full record in
`docs/steering_history.md` §70.

### A.1 It is not inverted, and four ways our port still differs

**The worry.** `relatedness` is the worst foldability cell of the fifteen (−6.33 pLDDT, the
only interval besides `edit_price` to exclude zero). If our implementation masked the
residues most *strongly* associated with the property, we would be comparing against the
**inverse** of Huang et al.'s rule and the −6.33 would be an artefact of that.

**It is not.** Checked against `github.com/Long-Kai/Steering-PLMs`
(`steering_esm3_optimization.py`, `utils/opt_utils.py`), not against the paper alone. Their
`topk_intersection_indices` sorts **ascending** (`order = 1`; called without `reverse`), so
they mask the **T lowest signed cosine** — most opposed to the target. Ours is
`torch.argsort(sims[cand])[:kk]` (`run_steering.py:748`), also ascending, also lowest signed
cosine. Same rule.

Worth noting that the real ambiguity is not the one the worry named: "most weakly
associated" has two readings — smallest **signed** cosine (anti-correlated) and smallest
**absolute** cosine (orthogonal/unrelated) — and they select different residues. Both the
repo and we take the signed reading.

**But the code shows four deviations the paper-only reading (§65) did not record.** None
inverts the rule; the first three make our arm Huang-*derived* rather than Huang-*faithful*:

1. **They intersect the top-k of TWO adjacent layers; we score one.** `related_score[:,2]`
   and `[:,3]` (thermostability), `[:,28]` and `[:,29]` (solubility), combined by taking the
   **intersection** of two ascending orders. A site must be low in both. Ours has no
   agreement requirement, so ours is the looser selector — and since the intersection is a
   more conservative set, this is plausibly relevant to a foldability gap.
2. **Their scoring vector is property-dependent, and for one property is not a difference.**
   `therm` uses `pos − neg` (our diff-of-means); `sol` uses `pos` **alone** and first
   mean-centres features over positions. We always use the difference, on raw activations.
3. **Their loop never revisits a mutated site** (`[m for m in mut_sites if m not in
   prev_mut_sites][:args.T]`, drawing `T + len(prev_mut_sites)` candidates to compensate) —
   site-level **without replacement**, which our `--mask-without-replacement` reproduces but
   which was **off by default for every run on this branch**. This confirms §19.1's deviation
   holds for ASPO's own code, not just for the generation method's prose.
4. **They resample greedily** (`temperature=0.0`); our operating points are T=1.0 and T=0.5.
   Not a free knob to match — lowering T mode-collapses in our loop, and the collapsed
   sequences score **high** pTM.

**And one scope fact that qualifies the comparison more than any of the four.** The site rule
exists in their repo **only for ESM3**; `steering_esm2_generation.py` has no selection step.
So ASPO as released is an ESM3 method, and every `relatedness` cell here is a port of Eq. 4
to a host and a decoding loop they never ran it in.

**No code change follows.** The rule is correct as implemented; deviation 3 is already known,
4 is already measured as harmful to match, and 1 and 2 are unmeasured axes needing their own
cells. Item 1 is cheap and the only one that looks worth running — but a two-layer agreement
requirement changes what `relatedness` *is*, so it would be a **new registry entry**, not a
fix to the existing rule.

**Unverified:** `utils/esm3_utils.py` was not read, so the layer indices in item 1 are
inferred from their position in the score array rather than confirmed.
