# Delta LM Loss, GLP vs SAE — Luo et al. Table 2 ported to ESM-2

Run 2026-11-23, job 49336554 (9 min). `scripts/delta_lm_loss.py`, both 24-block GLPs
trained on 1B activations, 500 held-out Swiss-Prot proteins each, GLP reconstruction =
SDEdit at `t_start=0.5`, 20 steps (Luo et al. §3). SAE arm = the released InterPLM SAE's
own encode→decode at the same layer. Residue rows only are replaced, as Luo et al.
("all tokens except special tokens").

Delta = CE with the reconstruction injected, minus CE with no intervention. **Lower is
better.**

| host | convention | GLP | SAE | GLP−SAE (95% CI) | GLP better on | p |
|---|---|---|---|---|---|---|
| 8M (L4) | unmasked | **+0.0075** | +0.0356 | −0.0282 [−0.031, −0.026] | 93% | 1e-76 |
| 8M (L4) | 15% masked | +0.2625 | **+0.0575** | +0.2050 [+0.193, +0.218] | 6% | 5e-77 |
| 650M (L18) | unmasked | **+0.1705** | +0.1935 | −0.0230 [−0.033, −0.013] | 59% | 1e-08 |
| 650M (L18) | 15% masked | **+0.5294** | +0.6458 | −0.1164 [−0.145, −0.090] | 60% | 1e-12 |

Paired per sequence; CIs are a paired bootstrap, p is Wilcoxon.

## Readings

1. **Luo et al.'s result reproduces in three of the four cells**, and the 8M unmasked cell
   reproduces their *magnitude*: SAE/GLP = **4.77x** here against their 3.85x (0.1976 /
   0.0513 on Llama8B-Base). At 650M the GLP still wins but by much less (1.13x / 1.22x).
2. **The GLP reconstructs more faithfully in L2 as well**, so this is not a
   fidelity-for-plausibility trade: relative error ‖recon−x‖/‖x‖ is 0.219 vs the SAE's
   0.316 at 650M, 0.206 vs 0.227 at 8M.
3. **The one loss is 8M + masked, and it is not a fidelity failure.** There the GLP's
   relative error is still *lower* than the SAE's (0.266 vs 0.307) while its CE is 4.6x
   worse. So the GLP's denoising discards specifically the information that identifies a
   masked residue — the high-uncertainty content — while preserving the bulk geometry.
   That is the inward-collapse-toward-typicality theme of `steering_history.md` §21.3,
   measured on a second task. It does **not** appear at 650M/L18, so it is a property of
   this cell (6-layer host, layer 4 of 6, identity CE already 2.59), not of the method.
   Untested: whether it is depth or host size.

## Caveats

- The zero-ablation anchor is "zero every residue", not InterPLM's whole-tensor
  convention, so the %LR values in the JSON are **not** comparable to InterPLM's published
  98–100% per layer.
- Masking is applied to the **input**, so every arm reconstructs the masked sequence's
  activations; the 15%-masked convention is ESM's own training loss, the closer analogue
  of Luo et al.'s next-token loss, and the unmasked one is InterPLM's fidelity convention.
- One seeded GLP noise draw per batch. Not repeated across seeds.
