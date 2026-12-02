# GLP-PLM — what we learned, 2 Nov – 2 Dec 2026

A month of work on three fronts: **scaling the prior** (streaming pipeline, 1B-activation
models at both hosts), **autointerpretability** (a new axis — can meta-neurons be
described?), and **steering** (GPS-0 at 650M, the dose/budget grid, and a seed-variance
audit that recalibrated the whole foldability axis).

Every number below is from a run on disk. Section references (§) point to
`docs/steering_history.md`; the autointerp log is `docs/autointerp_plan.md` §9.

---

## TL;DR — the five things that matter

1. **A clean dissociation between what the GLP is good at and what the SAE is good at.**
   The GLP wins probing (AUC +0.058 at 8M, +0.060 at 650M) *and* reconstruction fidelity
   (Luo et al.'s ΔLM-loss, 3 of 4 cells). The SAE wins **every describability check** we
   ran — Luo's Table 5 (0.448 vs 0.303), and simulator-predictability on the winners
   (0.490 vs 0.232). The mechanism is identified: our probing negatives come from the
   *same proteins* as the positives, so Table 1's AUC measures **where inside the right
   protein** a unit fires, never **which proteins** it fires on. Both results are true and
   they are about different questions.
2. **The steering method splits in two, and only one half transfers — so the method is
   the correction alone.** The GLP **correction** moves the property at both hosts (650M:
   +0.095/+0.163; GPS-0 over the Huang-style default +0.117), and at **matched efficacy**
   on the full 650M grid it also buys structure: **+4.07 pLDDT [+2.69, +5.51]** on the
   preregistered estimator, +0.04 pTM. The **density site selection** — GPS-0's other
   half — helps at 8M (+2.49) and **costs** at 650M (−2.47 at matched efficacy, −3.69 at
   matched α); its ordering against Huang's own rule *inverts* between hosts, and at 650M
   `random` dominates both other site rules on both axes.
3. **The foldability axis has a seed-noise floor we had been reading through.** Three
   seeds of one configuration put the correction's ΔpLDDT at **−0.07 / +0.43 / +2.79**.
   No single-cell foldability conclusion on this branch — ours included — is safe at the
   ±3 pLDDT scale we had been quoting. The property axis (SD 0.032–0.047) is unaffected.
4. **More activations help at 650M and do not help at 8M** (FD −16.4% vs +4.2%); depth
   helps more than data (24→42 blocks = −13.1% FD, the largest step in the scan). A
   previously-reported "−41% FD at 8M" was a normalisation artifact and is retracted.
   **Probing is nearly blind to all of it**: 10× the activations moves concept AUC by
   −0.001 (p=0.35) at 8M and +0.004 (p=0.06) at 650M.
5. **One silent data-integrity failure, caught and fixed.** A family of runs labelled
   "8M · prior 1B" had loaded the **500M** checkpoint — config and checkpoint defaulted
   independently, and the directory name came from the config. Byte-identical output to
   the 500M family is what made the diagnosis certain. Launchers now refuse a half-stated
   pair and chains hash-gate against the wrong family.

---

## 1. Infrastructure and scaling the prior

### 1.1 Streaming activation pipeline (`store_mode: stream`)

Precaching 1B activations at 650M needs 2.56 TB. The new producer–consumer pipeline needs
a **bounded buffer** — 41 GB at 8M, 164 GB at 650M — by having a producer embed proteins
on one GPU into fixed-size shards and a trainer consume and delete each shard once.

Adapted from the GLP release for MN5's wall-clock caps (the release assumes one
uninterrupted run): sequential shard ids, persisted producer/trainer cursors, per-shard
permutations that are a pure function of `(seed, shard_id)`, and shard deletion by the
trainer *after* a checkpoint. Verified at 8M: loss 2.3181 → 1.0626 over 4,882 steps, with
a deadline-killed job resuming at the exact batch (step 2946, shard/offset (11, 1007616)),
nothing re-embedded or skipped. Hook parity is untouched — the producer goes through the
same `ActivationExtractor`.

Then **data-parallel training** (1 producer + N DDP trainers; every rank walks the same
global batch sequence and takes its contiguous slice, so the checkpoint is identical to
single-process and the trainer count can change at any resume), and **multi-producer**
after the bench showed the 650M run was producer-bound (one producer ~6.6k acts/s against
a 2-GPU trainer's 8.2k; one-node optimum is 2+2).

> **A bug worth recording:** the multi-producer path would have **corrupted the training
> set rather than failing** — a rank with no state of its own inherited the global cursor
> instead of its own range, so rank 1 re-embedded rank 0's entire range. Nothing
> downstream treats a duplicate row as an error, so a "1B activations, one epoch" run
> would have trained on far fewer unique rows than it reported. `tests/test_multi_producer.py`
> asserts disjointness **by content**; with the bug reintroduced, 5 of its 11 tests fail.

### 1.2 What the 1B models bought

| axis | result |
|---|---|
| 650M, 100M → 1B activations | loss 0.8713 → **0.7491**, FD **−16.4%** (shared pool) |
| 8M, 100M → 1B activations | FD **+4.2%** (100M store), **+8.6%** (500M store) — *worse* |
| 8M depth, 24 → 42 blocks | FD **−13.1%**, the largest step in the scan |
| 8M depth, 42 → 48 blocks | best loss (0.8864) but FD@1000 **3.733 vs b42's 3.371** |

Two readings. **More data helps the big host and not the small one** — at 8M the model is
not data-limited at 100M activations. **Depth has not saturated at 24 blocks**, and at
b48 **loss and FD disagree for the first time** on this axis: the lowest-loss model is not
the best sampler. That holds at all five sampler step counts (20/50/100/300/1000), so it
is not sampler error; n=1 seed per cell, so it does not establish b42 as the optimum
either.

**Retraction:** an earlier "−41% FD at 8M from 1B activations" was an artifact of grading
each model against its own pool's floor. Measured: the two 8M pools have the same variance
(trace(cov) 223.64 vs 223.08) while the 1B pool's floor is 29% higher. On a shared pool
the 8M 1B model is **worse**. Every FD figure now grades against one reference pool per
panel and draws the floor as a line instead of dividing by it.

---

## 2. Probing and the paper's own numbers

Consolidation rather than new experiments, but it changed what is quotable.

- Everything — body text, both figures, every appendix table — now comes from the **same
  matched 110-concept split**. Several paragraphs had been carrying numbers from a
  1-of-4-shard run (104 concepts / 94 wins).
- **650M is now reported on the frozen-110 pool** (the 8M concept pool reused without
  reselection), so the two hosts are directly comparable and the "different pools" caveat
  disappears. Margins: **+0.058 at 8M, +0.060 at 650M**.
- Win counts: **104/110 vs the SAE**, 92/110 vs ESM-FFN, 106/110 vs the raw residual.
- Falsification: median R² 0.76; a joint SAE probe closes **94 of 104** concepts, leaving
  `Active site_Proton acceptor` as the only one it never reaches.
- **A claim was weakened because it was not checkable:** "the meta-neuron beats every
  single SAE feature" became *selected-vs-selected*. Both arms report their
  validation-selected unit and no per-feature test AUCs are stored.

### 2.1 Probing on the 1B priors — the 2×2 closed

The 8M/1B checkpoint had **no probing at all** (its `metrics/` held only FD, PCA and
training), so the two 1B models were not comparable on the paper's first claim. That was
run on 24 Nov, reusing the existing frozen concept set (no re-freezing, or the legacy 8M
numbers would be scored on a different pool). All four cells are now on the **same 110
concepts**, mean test AUC:

| host / prior | GLP | SAE | GLP − SAE (paired) | GLP wins |
|---|---|---|---|---|
| 8M / 500M *(paper)* | 0.9031 | 0.8453 | **+0.058** | 104/110 |
| **8M / 1B** | **0.9019** | 0.8453 | **+0.057** | 105/110 |
| 650M / 100M *(paper)* | 0.9320 | 0.8721 | **+0.060** | 105/110 |
| **650M / 1B** | **0.9362** | 0.8721 | **+0.064** | 108/110 |

All Wilcoxon p ≤ 5e-19. Against the other baselines the 8M/1B cell gives +0.025 vs
ESM-FFN (89/110) and +0.069 vs the raw residual (106/110).

**The prior's training budget barely moves probing, and the two hosts differ in the same
direction as FD.** Paired per concept, GLP arm only:

- **8M, 500M → 1B: −0.0011 [−0.0048, +0.0028], p=0.35**, better on 52/110 — a coin flip.
  10× the activations buys **nothing** on this task, which is the same verdict FD gives at
  that host (+4.2%, i.e. slightly worse).
- **650M, 100M → 1B: +0.0041 [+0.0003, +0.0080], p=0.063**, better on 59/110 — positive,
  tiny, and marginal. FD at that host moves −16.4% over the same change, so the
  reconstruction metric is far more sensitive to data than probing is.

**Continuous properties (Spearman ρ over 10 whole-sequence properties) tell a different
story at the two hosts**, and this one matters for the paper:

| host / prior | GLP | SAE | GLP − SAE | GLP wins |
|---|---|---|---|---|
| 8M / 500M | 0.669 | 0.602 | **+0.067** | — |
| 8M / 1B | 0.673 | 0.602 | **+0.072** | 8/10 |
| 650M / 100M | 0.555 | 0.569 | −0.014 | — |
| 650M / 1B | 0.570 | 0.569 | **+0.000** | 5/10 |

**At 650M the GLP's continuous-property lead disappears** — it is a dead tie with the SAE
(5/10 properties each, mean difference 0.000), where at 8M it leads by +0.07 on 8 of 10.
The paper's continuous claim (ρ 0.663 vs 0.605) is an **8M result and should be labelled
as one**; the discrete-concept lead is the one that reproduces at both hosts. Note also
that both representations score *lower* at 650M than at 8M on these properties, so this is
not the SAE improving.

---

## 3. Autointerpretability — the new axis, and it does not go our way

Opened 16 Nov (`docs/autointerp_plan.md`) to answer the question the workshop paper
concedes: probing says the meta-neurons are cleaner, but **can they be described?** Four
stages — localize, explain, simulate, compare — with an SAE arm through the identical
pipeline.

### 3.1 Stage C (simulate): real signal, weak

1,098 units scored, mean Pearson **0.233** (winners 0.267). Against a **permuted-description
null** (unit A's held-out proteins scored with unit B's description, seeded derangement):
null mean **0.021**, paired true−null **+0.205** for random units (p=1e-44) and **+0.290**
for winners (p=4e-9). So the descriptions carry unit-specific signal and are not tracking
a shared protein-level factor — the signal is **real and weak**.

InterPLM's median is 0.72; the gap is explained (not measured apart) by their sparse,
≥20-protein-filtered features, a Claude-3.5 judge against our gemma-3-27b, and our random
sampling. Our own hinted positive controls score 0.875, so the pipeline can produce high
numbers.

### 3.2 Stage D (the comparison): the SAE is **more** describable

Identical prompts and flags, neither arm hinted:

| set | reading | GLP | SAE | p |
|---|---|---|---|---|
| random (100 v 100) | all 20 proteins | 0.243 | **0.369** | 0.008 |
| random | graded bands only | 0.239 | 0.272 | 0.46 |
| winners (101 v 87) | all 20 proteins | 0.267 | **0.589** | 5.1e-10 |
| winners | graded bands only | 0.232 | **0.490** | 2.5e-05 |

The random-unit gap is mostly the zero-inflation the preregistration predicted (it goes
null under the conservative reading). **The winners' gap survives both readings and is
large.** This is the opposite of the hoped-for direction, and it is reported as such.

### 3.3 Luo et al.'s Table 5, ported — and the SAE wins their own check

The GLP winner per concept, top-3 test proteins by max activation, over all 110 frozen
concepts:

| ranking | GLP | SAE | p |
|---|---|---|---|
| raw (Luo-faithful) | 0.158 | **0.467** | 3.4e-08 |
| oriented | 0.303 | **0.448** | 0.0032 |

- **58% of GLP units have 0/3 top proteins carrying their concept**, and this does not
  improve with probe AUC — of the top 12 units by AUC (all ≥0.995), **10 have 0/3**.
- **Why:** the 1-D probe draws its negatives from the *same proteins* that carry the
  concept, so its AUC is a **within-protein localization score**. Max-activation over the
  corpus asks a different question. This explains the dissociation in one line: *the GLP
  localizes better inside the right protein; the SAE picks the right proteins.*
- **Sign matters:** 55% of GLP winners sit higher OFF their concept, against 4% of SAE
  features — a ReLU SAE feature is "fires on X" by construction; a meta-neuron takes both
  signs. Luo et al. have no analogue and rank raw, which costs the GLP arm 0.158 → 0.303.
- Misses are often *neighbouring families* (Effector region → septins; NMP → G proteins;
  MADS-box → HLH). Read by eye, as Luo et al. do, several would pass as "consistent".
  That is the weakness of an eyeball Table 5.

### 3.4 Luo et al.'s Table 2 (ΔLM loss) — here the GLP wins

| host | convention | GLP | SAE | GLP better on | p |
|---|---|---|---|---|---|
| 8M (L4) | unmasked | **+0.0075** | +0.0356 | 93% | 1e-76 |
| 8M (L4) | 15% masked | +0.2625 | **+0.0575** | 6% | 5e-77 |
| 650M (L18) | unmasked | **+0.1705** | +0.1935 | 59% | 1e-08 |
| 650M (L18) | 15% masked | **+0.5294** | +0.6458 | 60% | 1e-12 |

Reproduces in 3 of 4 cells, and the 8M unmasked cell reproduces their **magnitude**
(SAE/GLP = 4.77× here against their 3.85× on Llama8B). Not a fidelity-for-plausibility
trade: the GLP's relative L2 error is also lower. The one loss (8M + masked) has *lower*
L2 error with 4.6× worse CE — the denoiser discards exactly the high-uncertainty
information that identifies a masked residue. It does not appear at 650M/L18.

### 3.5 A methodological finding worth more than the gates

**Stage A's null was broken and would have passed anything.** Random meta-neurons scored
z ≈ 1.2 on their best "biological" concept — but the best concept rests on a median of
**5 proteins**, 148/1000 random units pick the *same* rare PTM, and the null shuffles the
ranking over all ~630k residues, destroying the within-protein clustering the real labels
have. On a synthetic corpus with no concept signal the residue null is **~9× narrower**
than the real AUC spread. A **circular null** (roll the ranking, keep protein blocks) is
built and is what Gate 3 is now decided on.

---

## 4. Steering — GPS-0 under stress

### 4.1 The transfer question (§56, §60)

GPS-0 = steer by α·v → GLP correction → pick sites by density → decode. At ESM-2-650M,
same cell and same starting proteins as the 8M parent:

- **Efficacy transfers.** Correction +0.095 (random sites) / +0.163 (off-manifold);
  GPS-0 over the Huang-style default **+0.117 [+0.045, +0.188]**.
- **Foldability does not, and not by going null.** Adding the density selection to the
  corrected arm costs **−3.69 pLDDT / −0.037 pTM**, the only contrast significant on both
  metrics at that host. The best-folding 650M cell is the **correction without the
  selection**.
- Grid-wide at 650M/100M (−2.97 / −3.74 / −4.52, all significant) while **all three 8M
  cells are null** — so §38.4's large 8M win is **r30-specific**, not a property of the
  grid.
- At matched **efficacy** the sign inversion is near-symmetric: **8M +2.49 [+0.23, +4.90]**
  vs **650M −2.47 [−4.38, −0.70]**, replicating in the naive arm (so it is the selection
  rule, not an interaction with the correction).
- **But the 650M penalty is prior-dependent and budget-dependent.** With the 1B prior the
  same cell gives −2.51 (n.s.), and across the dose grid the selection contrast runs
  **−3.1 / −2.7 / +1.9 pLDDT** at 2.5 / 5 / 10%. *Do not quote §56's non-transfer as
  budget-independent.*

### 4.2 Matched efficacy at 650M — both halves measured (§57.1)

The comparison §56 said it could not settle (it was at matched *α*) was run at matched
**efficacy** on the 650M budget grid. The two halves of GPS-0 answer in opposite
directions, which is the cleanest statement of the month's steering result.

**The site selection fails** — gravy constant-budget diagonal, `off_manifold` − `random`,
corrected arm, preregistered `+comp` estimator:

| | raw | +comp |
|---|---|---|
| 8M | +1.78 [−0.37, +4.39] | **+2.49 [+0.23, +4.90]** |
| 650M | **−2.49 [−4.45, −0.75]** | **−2.47 [−4.38, −0.70]** |

Near-symmetric inversion, pTM agreeing at 650M (−0.04), and it replicates in the naive arm
(+1.84 / −1.93), so it is the rule and not an interaction with the correction.

**The correction alone succeeds** — and this is the one place on the branch where its
foldability half transfers. The three-cell diagonal could not detect this contrast even at
8M, so the six missing `random` cells were generated at 650M (23 Nov, all nine 240/240):

| grid | pLDDT raw | pLDDT +comp | pTM +comp |
|---|---|---|---|
| 8M, full 9 cells | +1.59 [+0.13, +3.29] | — | +0.02 [+0.01, +0.04] |
| 650M, 3-cell diagonal | +1.08 [−0.28, +2.59] | — | +0.00 [−0.01, +0.01] |
| **650M, full 9 cells** | **+1.46 [+0.14, +2.93]** | **+4.07 [+2.69, +5.51]** | **+0.04 [+0.02, +0.06]** |

So **"the foldability half never transfers to 650M" is true of the selection and false of
the correction** — the two must be quoted separately. Caveats: 100M prior (the grid exists
only there, and §60.2 shows the prior can flip significance); `+comp` is the preregistered
estimator and is 2.8× the raw one; the frontier estimator is silent rather than supporting
(only the 0.25 target is reachable); single seed per cell.

### 4.3 Huang's own site rule, finally on the same grid (§63.2)

`relatedness` (Huang et al. Algorithm 1) had only ever existed for one of four families
and on a different alpha grid from everything it was compared against. Now run at seven
alphas on all four families (560 rows each). At α=5, corrected arm (property / pLDDT):

| rule | 8M/500M | 8M/1B | 650M/100M | 650M/1B |
|---|---|---|---|---|
| `relatedness` | +0.282 / 62.0 | +0.289 / 61.4 | +0.127 / 66.3 | +0.141 / 67.9 |
| `random` | +0.207 / 64.3 | +0.201 / 64.5 | +0.158 / 68.3 | +0.161 / 68.7 |
| `off_manifold` | +0.227 / 67.5 | +0.203 / 69.9 | +0.077 / 64.9 | +0.114 / 64.2 |

**At 8M the three rules lie on a trade-off line; at 650M there is no line — `random`
dominates both other rules on both axes.** Huang's rule is resolved the wrong way at both
hosts, but for different reasons: it pays pLDDT at 8M and simply steers less at 650M.

### 4.4 Where to repair, not where to edit (§59) — discarded, with a keeper

A new axis: apply the correction to only m of the T masked positions, chosen by the
prior. **Verdict: DISCARD** under its own preregistered rule — targeted vs random at
matched m is −0.77 pLDDT (p=0.81), and the two ends of the axis (`off_manifold` vs
`on_manifold`) do not separate from each other either, so the axis **orders nothing**.

The keeper is the dose curve: **23% of the dose buys 0% of the correction's property
effect** (m=3 − m=T = −0.363, p=1.6e-08; m=3 − m=0 = −0.048, p=0.77). **The correction's
efficacy half is joint over the masked positions, not dose-linear.** That is a hard
constraint on every "apply the prior more cheaply" design — you cannot buy a fraction of
it. And m<T is not even cheaper: the loop computes the correction over all T and the
ranking calls the prior a second time.

### 4.5 The budget is the only knob (§60.1)

The nine (R, T) cells collapse onto **one curve per host, ordered by the product R×T**;
every (R, T) split at matched budget is null on both axes at both hosts. There is no
cleverer parametrisation to find.

### 4.6 The dose grid, and today's 1% result

Four edit budgets (1 / 2.5 / 5 / 10% of L per round × 10 rounds) at three host×prior
families. Read at **matched property** (the correction reaches a given property with fewer
edits — does the saving come back as structure?), all intervals 99%, judged by the
preregistered 1% rule:

- The **correction's** matched-property win is the robust one: +9.4 / +13.9 / +8.0 pLDDT
  across the three panels.
- The **selection** axis gives nothing at 1%: across 10 cells × 2 metrics, **not one
  passes**, raw or Holm-adjusted.
- At the new **1% budget neither half of GPS-0 is switched on**: at 650M the correction
  reaches +0.033 ΔGRAVY where the baseline reaches +0.044 at the same 13 edits. This is
  §59.4's all-or-nothing dose, visible at the cheapest budget.
- Adding the 1% cell widened every interval (a fourth point on a non-monotone baseline
  curve makes the crossing ambiguous), so **no tie on that figure now excludes zero at
  99%**, where three of five did. That is a loss of resolution, not a reversal.

### 4.7 Cross-flow conditioning (§58) — verdict withdrawn

A conditioned flow instead of steer+correct. The first read said the gate failed (0.53
conditioning AUC, samples 44× off-manifold); the preregistered sanity check then came back
at **6.6× the training loss**, so that verdict is **discarded by its own rule** — wrong
harness, not a dead checkpoint. On a trusted stage the conditioning demonstrably **works**:
true tokens beat MASK by −0.138 on annotated residues, with the expected monotone decay in
t. Follow-up is a harness fix, not a new model.

---

## 5. Two audits that changed how results are reported

### 5.1 Seed variance (§61, §62) — the foldability axis needs a wider error bar

One cell existed twice on disk, agreeing on **every** generation field, and disagreed by
up to **5.4 pLDDT** on the net GPS-0 contrast — enough to move it from null to
significant. Two more seeds were run to tell seed noise from a protocol bias:

| run | correction ΔpLDDT | correction Δproperty |
|---|---|---|
| seed 0 | **+2.79** | +0.110 |
| seed 1 | **−0.07** | +0.134 |
| seed 2 | **+0.43** | +0.173 |
| a7 grid | −0.66 | +0.170 |

The a7 run sits inside the plain scatter (p=0.43 on the contrast), so it is **seed noise —
on pLDDT**. Measured SD **1.52 pLDDT** plain-vs-plain against 2.31 from the earlier pair;
figures keep the conservative 2.31. **The alarming number is the range, not the SD**: one
configuration spans −0.07 to +2.79, and several published single-cell results sit at the
top of that span. Every paired bootstrap on this branch resamples init proteins *within*
one run and therefore cannot see this component.

Consequences, applied: foldability effects are now quoted as **directional, single-seed**;
the property axis leads; `run_steering.py` logs `seed`, `glp_ckpt` and `glp_scaler`
(resolved) in every summary.

### 5.2 The mislabelled checkpoint (§64)

A whole family of "8M · prior 1B" dose cells had loaded the **500M** checkpoint. The
launcher defaulted config and checkpoint **independently**, the chain exported only the
first, and the output directory name derives from the config — so the path, the config and
the figure legend all said 1B while only the checkpoint said otherwise. Detected because
the new panel's numbers matched the 500M panel **to three decimals**; confirmed by
identical md5s of the generated sequences.

Fixed three ways: the launcher now **exits 2 on a half-stated pair**, the chain exports
both, and the regeneration chain **hash-gates** the new cells against the 500M family and
aborts if they match. One published figure's "both hosts on the 1B prior" claim was
retracted and the family regenerated. After the fix the correction's matched-property
delta at the real 8M/1B prior is +11.25 pLDDT, where the mislabelled panel gave +9.44 with
an interval crossing zero — **the error was changing a conclusion, not just a label**.

---

## 6. State of play and what comes next

**Established this month**
- The GLP's advantage is real on probing and on reconstruction fidelity; the SAE's is real
  on describability. The mechanism behind the apparent contradiction is identified.
- The steering method's two halves behave differently: the **correction** is the part that
  transfers across hosts, priors and budgets; the **site selection** is 8M-specific and
  its ordering inverts at 650M.
- The correction's efficacy is **joint, not dose-linear**.
- At 650M, more training activations help the prior; at 8M, depth helps and data does not.

**Open, in rough priority order**
1. **Matched efficacy at the 1B prior.** The cell §57 asked for is **measured** (§4.2,
   §57.1) but only with the 100M prior, and §60.2 shows the prior can flip whether a 650M
   contrast is significant. Charge and instability are also still gravy-only here:
   `chain_me650_chargeinst.sh` is written and has **never been launched**. A cheap
   hypothesis for the host reversal is on record — the two hosts are hooked at different
   *relative* depths (0.67 vs 0.55) — and is testable against material already on disk.
2. **`off_manifold` at the high-budget end on 650M with the 1B prior** — the current
   cross-host comparison pits 650M's weakest cell against 8M's weakest.
3. **The scope axis** (§63) — `--steer-scope all` / `probe`, i.e. Huang-faithful
   full-protein steering, which this repo had never run. Five cells are generated and
   folded; **no numbers read yet**.
4. **Autointerp Gate 3 on the circular null**, and the residue level (the protein level is
   the only one scored; the residue level currently measures LLM counting).
5. **Seed replicates for the `off_manifold` rule** — the re-seeding covered `random` only,
   so the selection contrast still has no measured between-run term.
6. Write up this month's steering results as notebook §65.

**Not to be requoted without checking**
- "−41% FD at 8M from 1B activations" — retracted (floor artifact).
- §56's "the density selection costs 3.69 pLDDT at 650M" — attach its **cell, prior and
  budget**; it is null at r10×10% and +1.9 at the 10% dose cell.
- §38.4's "selection passes at p=4.9e-09" — no per-cell test is within six orders of that,
  so it pooled something (alpha, most likely). Chase before reuse.
- Any single-cell foldability number at the ±3 pLDDT scale (§61/§62).
- The continuous-property lead (ρ 0.663 vs 0.605) as a general result — it is **8M-only**;
  at 650M the GLP and the SAE tie (§2.1).
