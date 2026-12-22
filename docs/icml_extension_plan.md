# From the workshop paper to an ICML main-track submission — what is missing, as content

Written 2026-11-16 from the accepted Interp4Discovery paper (NeurIPS 2026) plus everything
measured in this repo. Companion docs: `docs/steering_history.md` (the notebook, §13–§57),
`docs/autointerp_plan.md` (the lens half), `docs/PLAN_steps_3_4.md` (step 4).

Nothing here is a result. It is the content audit and the open decisions.

---

## 1. Why the paper as it stands reads as a port

As a main-track submission it says: (i) we ported GLP to pLMs and it scales smoothly;
(ii) meta-neurons win 1-D probing **but our own falsification test reads that as
concentration, not new information** (§4.2: median R² 0.76/0.73 on the SAE dictionary, a
joint probe over 20 SAE features matches the meta-neuron on 94/104 and 101/105 concepts);
(iii) the on-manifold correction works in isolation **but naturalness does not survive the
decoding loop** (§4.3).

A port, a self-refuted lens result and a negative editing result. The reviewer summary
writes itself: no positive claim survives the authors' own analysis. The fix is not
writing — it is that the paper stops short of the work already done.

---

## 2. Measured, not in the paper

The largest content gap is that the editing section stops at *naive vs corrected*, while
the repo contains a procedure with ablations and a map of what fails.

| what | numbers | where |
|---|---|---|
| **GPS-0**, the conjunction (correction + density site selection) | 53.4 → 62.9 pLDDT and +1.308 → +3.113 efficacy against the Huang-style `naive + random` default, r30 | §38.4, §46 |
| **The prior says *where* to edit** | masking the k most off-manifold positions beats random by +0.046 pTM / +8.5 pLDDT at r30 (round-count-specific; reverses at r1) | §28, §29 |
| **The selector landscape** | 15 rules, none moves both axes; `gain` null against random at r1/r10/r30; GPS-1/-2/-R/-I/-L all discarded against their own parents' chord | §39–§49, §55 |
| **Non-transfer to 650M** | efficacy half reproduces (+0.095/+0.163); adding the selection costs 3.69 pLDDT and 0.037 pTM | §56 |
| **The correction's sign flips with α** | foldability effect negative at α=0, positive at top α, all three properties, **pLDDT only — pTM does not replicate**; §19.2's pooled null was cancellation across the α grid | §51 |
| **Evaluation discipline** | pLDDT and pseudo-perplexity are gamed by degenerate output (67 vs 54; 7.3 vs 14.8); pTM discriminates on charge, is gamed on instability; the degeneracy gate is calibrated against real proteins (3/80) and must not be tightened on complexity | §13 findings 3,4,6 |
| **The beam closes its own open question** | it cannot reach Gibbs's efficacy, so the frontier test of Appendix C.6 is not estimable — the paper leaves this open, the repo closed it | §52 |
| **Instability is compositional, bounded** | order-specific share 6%, 95% CI [−2%, 13%] | §14 |
| **More scaling cells** | b42, b48 at 8M; 1B-activation models at both hosts | `runs/`, `docs/figures/fd_budget_8m_650m.png` |

---

## 3. What is actually missing, as content

1. **Turn the operator into a procedure.** The paper proposes an *operator* (SDEdit on the
   edit). GPS-0 is a four-step *method* with ablations and fifteen mapped failures. That is
   the step from port to method — subject to item 5 below.
2. **Two levers from one prior, not one.** What to push (correction) **and** where to edit
   (density). The paper only tells the first; the second is what makes the prior more than
   a regulariser. Also the honest counterweight: the second lever is the one that fails at
   650M.
3. **GPS-0's coverage.** It is `gravy` only. Charge and instability at r10 were never run
   (`§46.1` item 1). This is the one cheap item that needs new GPU.
4. **A contradiction between the paper and the repo, to fix before anything else.** §4.3
   states that after re-embedding "the corrected arm is no more on-manifold than the naive
   one". §19.3 measures the opposite: −0.042 diffusion loss, p=6.0×10⁻³⁵, significant at
   all seven α, attenuated to ~5% of the activation-space gap. The paper asserts a negative
   its own data refutes. Fix the sentence to the attenuated positive.
5. **The deciding measurement nobody has run** (see §4 below).
6. **The lens half**: describability, the only axis where "concentration" is not an
   available rebuttal, because a unit with no annotation cannot be probed and therefore
   cannot be shown to be spanned by the dictionary either. Spec in
   `docs/autointerp_plan.md`; Stage A ran 2026-11-16 (job 49106347).

---

## 3b The paper's three parts, as fixed 2026-12-03

1. **Interpretability** — probing, possibly autointerp (`docs/autointerp_plan.md`).
2. **On-manifold steering — GPS.** Spine below.
3. **Biologically-conditioned flows.** Preregistered as `docs/steering_history.md` §66
   (annotation grafting; the use case, the A/B/C′/C/D arms, the kill conditions and the
   §58.2 harness gate). Nothing measured.

### Part 2's spine

- **2.1 The operator, swept.** The correction applied across everything on disk: three
  properties × two hosts × prior budgets × the seven-alpha grid. The claim goes on the
  **efficacy axis**, which is where it is robust and significant.
- **2.2 Matched efficacy as the reading rule for all of 2.1 — not a section of its own.**
  The correction is *itself* an efficacy source (§13 finding 1: +1.15 ΔGRAVY at α=0), so a
  matched-α comparison confounds operator with dose, and §51 showed that pooling over α
  cancels the sign. §57 is the cell.
- **2.3 The algorithm, in Huang's own regime, and on OPTIMIZATION rather than generation.**
  Three reasons: (a) our R8×T4 grid **is** their thermostability setting; (b) optimization
  has a defined start and an external oracle, so the pLDDT collapse — an artefact of our r30
  with-replacement schedule (§65.2) — leaves the comparison; (c) ASPO is the variant *with a
  site rule*, which is exactly the axis our prior competes on (density vs relatedness).
  **Caveat to settle first:** their oracle is a trained CNN and ours is compositional
  (IVYWREL for thermo, orthogonalized SWI for solubility). Their code is public
  (github.com/Long-Kai/Steering-PLMs) — pull **their** predictors, or the comparison is ours
  and not theirs. Huang's two methods and their hyper-parameters are written up in §65.1.
- **2.4 The counterweights, in the body and not an appendix.** No transfer to 650M (§56);
  the selection half is round-count-specific and reverses at r1 (§29); fifteen null rules on
  the selection axis (§42.1); pLDDT and pseudo-perplexity are gamed by degenerate output
  (§13 findings 3–4). A reviewer finds these unaided.

---

## 4. The open question that decides the framing: GPS-0 at matched efficacy, 650M

**Can a method be presented when it fails on the larger host? No — not as a method.** A
reviewer with ESM-2-650M would run it and lose foldability, which damages the paper more
than omitting it.

But the §56 verdict rests on **one cell at matched α**, while §38.4's positive is at
**matched efficacy**. These are not the same comparison: E edits is a smaller perturbation,
so a fixed-α comparison systematically favours whichever arm perturbs less. §56 says so
itself ("it refutes the transfer, not §38.4's matched-efficacy reading").

**The matched-efficacy cell at 650M has never been run.** It is one job, not a campaign,
and it decides which of three papers gets written:

- **(a) it survives** → GPS-0 is the method, two levers, with the α-matched cell reported
  as the caveat.
- **(b) it does not** → the method is the **correction alone**, which does transfer, and
  the density selection becomes a host-dependent finding. Back to the workshop's scope,
  but with the fifteen-selector map behind it.
- **(c) diagnose why** → the failure becomes the contribution. One cheap, concrete
  hypothesis: the two hosts are hooked at **different relative depths** — layer 4 of 6
  (0.67) at 8M against layer 18 of 33 (0.55) at 650M — because the layers were chosen for
  having a released InterPLM SAE, not for comparable depth. If density-based site selection
  depends on relative depth rather than host size, that is a result rather than an excuse.
  Testable against the depth scan already on disk.

Until that cell exists, neither "GPS-0 is a method" nor "it does not transfer" is
established. Run it before choosing the framing.

---

## 5. If a positive capability claim is wanted

**Step 4, guidance inside the sampler** (`docs/PLAN_steps_3_4.md`), never run: the edit is
on-manifold by construction and the decoding loop is not fighting the prior. It is the only
route in this repo that could break the decoder's fixed point instead of documenting it.
Its η=0 control has to be redefined first — SDEdit still runs, so η=0 is not the identity.

**Or make the negative the result.** The fixed point is already a quantitative law:
`post = 0.171 + 0.200 × start` (r=+0.80), fixed point 0.214, correlation between how well a
set folds and how much it loses r=−0.98, and it is reached by round 10 rather than
gradually over 30 (§28 incidental). That is a general statement about guided discrete
generation, not an excuse — *the off-manifold collapse is not where Zhang et al. put it,
and here is its functional form*. Two caveats: every number so far used the masking
schedule that deviates from the one the paper cites (Huang et al. §4.1.1 says without
replacement; `masked_gibbs_generate` drew from all L each round, so each position was
rewritten ~3× over 30 rounds — `--mask-without-replacement` exists and has never been
run), and it is established on masked-Gibbs plus a beam that cannot reach its efficacy.

---

## 6. What to cut

- The "port" framing itself.
- Compute scaling as a contribution: one order of magnitude is too short for a law, and
  Appendix A already concedes it. Keep it as a figure, not a claim.

---

## 7. Cluster state, 2026-11-16 (so nobody re-derives it)

- **`acc_debug` rejects every submission** with `QOSMaxSubmitJobPerUserLimit` on an empty
  queue — verified with a bare 5-minute 1-GPU job while `squeue -u $USER -t all` was empty
  and zero `acc_debug` jobs existed cluster-wide. A leaked per-user submit counter, most
  likely from the 2026-11-13 `scontrol update jobid=… qos=acc_debug` promote followed by
  the 16:24 cancel: the jobs were in `acc_debug` by name when they died. Not fixable from a
  user account — needs a slurmctld restart or a BSC ticket. **Opening that ticket is part
  of the paper plan**: with `acc_bsccs` giving ~20 h waits, two months of queue buys one
  large experiment, not three.
- Queued/running at the time of writing: `49106347 glp-loc` (Stage A localization + the
  explainer bundle) **RUNNING** since 14:49; `49106787 glp-explain` pending on
  `afterok:49106347` (the 20-unit positive control).
- The 2026-11-10 8M-1B backlog (six GPS-0 × Huang-regime steering cells + two probing
  sweeps) was **cancelled, not run**. `chain_logs/drain_backlog_8m1b.sh` resubmits all
  eight serially, trying `acc_debug` first on every attempt so it returns to the preferred
  queue by itself once the counter clears. Nothing on the 8M-1B checkpoint exists beyond
  FD/PCA.
