# Overnight queue — 2026-10-18

Agreed when the project lead left: keep working through this list autonomously, one
`acc_debug` job at a time (MaxSubmitPU=1, 2h cap), recording each result in
`docs/steering_history.md` and committing as each lands.

**Rules I will not break while unattended** (from CLAUDE.md):
- `acc_debug` only. No `acc_bsccs` day jobs, no long training runs.
- Nothing irreversible or destructive; no pushing; no large downloads.
- Anything needing a *new* GLP trained, or >2h, waits to be asked.
- Every number verified against the job's real state before it is written down — not
  assumed from having launched it (this bit me earlier today: job 47463776 failed at 24s
  and I reported it as running for two messages).

---

## In flight

**0. Geodesic steering, two modes** — job 47463967.
`--mode geodesic` (same diff-of-means direction, corrected every step) and
`--mode levelset` (nearest typical point with the chord's own GRAVY, with a tolerance
band). Both against the chord at matched effect, measured in behaviour space
(`sum_a p(a)*KD(a)` from one forward pass), so neither passes through the masked-Gibbs
loop. Self-validates its differentiable ESM head first.

---

## Ordered, highest value first

**1. The k-NN referee** (`--knn-referee 10` on `submit_adhoc_density_geodesic.sh`).
*Decides whether a headline is real.* The chord bulges +0.109 on the GLP's own metric and
a 2.4% detour removes it — but both arms were scored by the GLP, which the GLP arm
optimised, so today this only shows the GLP and a Gaussian *disagree* about whether the
chord leaves the data. The referee scores waypoints by distance to real held-out
activations: no model, no stake. **Run before the bulge is quoted anywhere.**

**2. Attribution measured from `z_0`, not from the noised state.**
`adhoc_meta_neuron_attribution.py` currently measures displacement from the SDEdit-noised
state, so it mixes undoing the noise with the drift. It also produced a sign that does not
match the decoded result (activation moves *away* from v̂ while decoded GRAVY goes *up*).
Either a measurement artifact or a real dissociation between the steering axis and the
decoded property — which would matter a lot. Two-line change.

**3. The read/write decoupling, measured directly.**
The paper currently says probing (concentrated read) and attribution (diffuse write)
"jointly suggest" that detection and action are decoupled, and names the direct test as
future work. The test: correlate each unit's probe AUC against its write alignment
`|omega·v̂|`. Both quantities already exist on disk. If they correlate, that sentence in
§3.3 comes out.

**4. Per-concept tables on the complete evaluation set (n=110).**
`docs/glp-prot_icml.tex` promises these are regenerated before camera-ready and they are
not. Bookkeeping, but it is a promise in the text.

**5. Step 3A on charge and instability.**
Flagged open in CLAUDE.md. Lower value now that 3A was discarded on the rounds grid, but
cheap and it closes a stated gap.

---

## Needs the project lead, not started

- **Family-disjoint split** (the reviewer's "robustness to protein families"). Needs
  MMseqs2 over the UniRef50 sample vs the eval set, then a re-probe. Real compute, and the
  split definition is a judgement call.
- **Training-seed variation** of the trained GLP. Needs new training runs.
- **4B / conditional sampling for diversity** — sample `p(h)*exp(-lambda*(gravy-X)^2)`
  rather than returning its mode. This is the capability a covariance provably cannot
  imitate, and the strongest remaining answer to the parity results. Worth doing properly
  and worth discussing first; the justification does *not* depend on 4A having worked.

---

## Title

Do not put "geodesic steering" in the title until item 0 and item 1 have both landed.
`docs/glp-prot_icml.tex` currently has a safe one.
