# The steering half of the extension — narrative structure

Written 2026-11-26, after §59–§61. Supersedes the *framing decision* of
`docs/icml_extension_plan.md` §4 (not its content audit, which stands). Companion:
`docs/steering_history.md`.

---

## 0. What changed, and why the framing is now decidable

`icml_extension_plan.md` §4 said the framing waited on one cell: GPS-0 at matched efficacy
at 650M, with three outcomes — (a) GPS-0 is the method, (b) the correction alone is the
method, (c) diagnose the failure. That cell was never run, and **it no longer decides
anything**, because §61 undercuts the evidence base of option (a) at its own host.

§61: two runs of one configuration, identical on every generation field, differ by **5.4
pLDDT** on the GPS-vs-base contrast. The between-run SD, measured from the two valid
replicate pairs on disk, is **2.31 pLDDT** for foldability and **0.047** for the property.
Every paired bootstrap on this branch resamples init proteins *within* one run, so it
conditions on the generation seed and never saw this term.

Set the measured effects against it:

| axis | effect | between-run SD | ratio |
|---|---|---|---|
| property (GPS − base, pooled 650M) | **+0.193** | 0.047 | **4.1×** |
| foldability (same contrast, pooled 650M) | −0.15 | 2.31 | 0.06× |
| selection axis, best cell (§28/§29, r30) | +8.5 pLDDT | 2.31 (single cells) | ~3.7×, n=1 run |

The property result survives the seed term at both hosts. The foldability axis does not —
**and neither does the selection axis that option (a) was built on**. §38.4's 53.4 → 62.9
pLDDT, §28's +8.5, the fifteen-rule landscape, §56's −3.69 and §60.3's host reversal are
all single-seed cells with a noise term of comparable size that was never estimated.

So the answer is **(b)**, the correction alone — but arrived at from the opposite
direction than the plan imagined. Not "it failed to transfer, so fall back", which reads as
a retreat to workshop scope. Rather: **the one component that transfers is the only one
that was ever measured above noise, and showing that is the contribution.**

---

## 1. The claim set

Three claims, in dependency order. The third is what makes the paper more than a negative.

**C1 — The correction transfers; it is the component that works.**
Steering with an on-manifold correction beats the Huang-style default on the steered
property at **both hosts**, at a size that survives the between-run variance: pooled
+0.159 [8M] and +0.193 [650M], ≈4× the seed SD, significant in 5/5 configurations before
the seed term and in every pooled row after it. Foldability is unchanged — *not detectably
changed*, with the honest bound.

**C2 — The correction is a single indivisible operator, not a knob.**
Applying it to a subset of the edited positions buys **none** of its effect: 23% of the
dose gives 0% of the property gain (m=3 of 13: −0.363 against full correction, p=1.6e-08;
−0.048 against no correction, p=0.77). Its effect is joint over the masked positions. This
closes "apply the prior more cheaply" as a design direction and is the one mechanistic
fact §59 established.

**C3 — The other thing a prior could buy — *where* to edit — is not measurable, and the
field's evaluation protocol is why.**
Fifteen site-selection rules, two hosts, two prior scales, a nine-cell budget grid: nothing
moves both axes, the best rule reverses sign between hosts, and the between-run SD is the
same size as every margin ever claimed for it. Single-seed steering evaluations — the norm
in this literature, ours included until now — cannot resolve effects of this size.

**C4 (supporting) — Foldability is set by the decoder, not the prior.**
Already in the workshop paper qualitatively; here as a law with a functional form
(`post = 0.171 + 0.200·start`, r=+0.80, fixed point 0.214, reached by round 10), plus the
budget result: across nine (R,T) cells at both hosts the split is null and only the product
R×T orders the trade-off.

---

## 2. Section structure

### 1 Introduction
Reframe from "we ported GLP" to the two questions an activation prior poses for steering:
**what to push** (the correction) and **where to push it** (site selection). State that one
transfers and the other is not measurable at the sample sizes this literature uses, and
that establishing the second required measuring a variance component nobody reports.
Cut the port framing and the compute-scaling claim (`icml_extension_plan.md` §6).

### 2 Related work
Keep the workshop's two paragraphs. Add: Zhang et al. [26] on off-manifold collapse (we
locate the collapse elsewhere — in the decoder, not the edit); Huang et al. [8] as the
default we compare against; and a short reproducibility note — steering papers report
single runs, which C3 shows is insufficient.

### 3 Method
- **3.1 GPS.** The operator as *steer → correct all masked positions → decode*, with
  uniform random site choice. Algorithm box. The site-selection axis is deliberately absent
  from the definition; §4.4 says why.
- **3.2 The two axes.** What a prior could act on, as a framing device the results then
  resolve.
- **3.3 Evaluation protocol — a contribution, not boilerplate.** Steering-attributable
  efficacy (per-arm, per-init, direction-signed); the degeneracy gate and its calibration
  against real proteins (3/80 vs 2.9%); why pLDDT must never be a filter (a ≥70 cut takes a
  set from 8% to 38% junk); gated *and* ungated reporting; and the **between-run variance
  component**, with how it is estimated.

### 4 Results
- **4.1 The correction transfers** → C1. *Figure: `gps_both_hosts.png`* (property,
  foldability, and both in units of the between-run SD). Both hosts, both prior scales.
- **4.2 The correction is indivisible** → C2. *Figure: `targeted_correction_650m1b.png`*
  (the dose curve: m=0, m=3, m=T).
- **4.3 The budget is the only knob** → C4 part 1. *Figure: `budget_tradeoff_hosts.png`*
  (nine cells per host collapsing onto one curve).
- **4.4 The selection axis does not survive measurement** → C3. *Figures:
  `selector_landscape.png`, `curve_shift_hosts.png`, `contrast_forest.png`.* Report the
  fifteen rules, the host reversal, **and then the variance**, in that order — the reversal
  is what motivates asking, the variance is the answer.
- **4.5 Foldability is the decoder's** → C4 part 2. The fixed-point law; both arms land
  together.

### 5 Discussion
What an activation prior buys: control over the property, not over the sequence that
carries it (the workshop's line, now with the dose result behind it). What it does not buy:
a site-selection signal distinguishable from random. What the field should change:
replicate seeds before claiming foldability margins.

### 6 Limitations
One hook layer per host at different relative depths (0.67 vs 0.55 — the §4(c) hypothesis,
now a limitation rather than a programme); the masking schedule deviates from Huang et al.
§4.1.1 (`--mask-without-replacement` exists, never run, every number here uses the
deviating schedule); gravy-only at 650M; the variance estimate rests on few pairs.

---

## 3. What does not exist yet, in priority order

1. **More replicate seeds.** The SD rests on two pairs, and in both the plain run sat above
   the `_a7` run — chance half the time at n=2, a protocol bias if not.
   `chain_logs/chain_seedcheck.sh` is running two more seeds of the plain grid to settle it.
   **Everything in C1 and C3 is quoted through this number**, so it comes first.
2. **Charge and instability at 650M.** The three-property runs are 8M-only; 650M is gravy
   only. C1 says "both hosts" — it should say "both hosts, three properties". One job per
   property.
3. **The without-replacement schedule.** Cheap, never run, and it is the schedule the cited
   paper specifies. If the fixed point is an artefact of our deviating schedule, C4 changes
   shape; if not, C4 gets much stronger.
4. **Fix the contradiction** (`icml_extension_plan.md` §3 item 4): §4.3 of the workshop
   paper asserts the corrected arm is no more on-manifold after re-embedding; §19.3
   measures the attenuated opposite (−0.042, p=6e-35). Correct the sentence.

Not needed any more: GPS-0 at matched efficacy at 650M. §61 removed the question it was
meant to answer.
