"""SAE %Loss-Recovered (Gate G2, PLAN §6.4/§9): adapts
`InterPLM/interplm/train/fidelity.py` — reuses its
`interplm.sae.intervention.get_esm_output_with_intervention` directly, but
`calculate_cross_entropy`/`calculate_loss_recovered` are copied in verbatim rather than
imported: `fidelity.py`'s module-level `from esm import pretrained` pulls in the old
`fair-esm` package, which is not one of this project's dependencies (deliberately —
`requirements.txt` and every other InterPLM-reuse point in this codebase go through HF
`transformers`' `EsmForMaskedLM`, never `fair-esm`) and isn't needed for these two pure
functions. Also skips InterPLM's `EvaluationManager`/`ESMFidelityConfig` scaffolding
(built for its own training-loop callback use, not a one-shot eval) in favor of a plain
function this project's scripts call directly, with its own tokenization
(`AutoTokenizer` + `EsmForMaskedLM`, the same pattern `scripts/run_steering.py`'s
`ESMSteerer` already uses for nnsight 0.7 compat).

%LR = 1 - (CE_sae_recon - CE_identity) / (CE_zero_ablation - CE_identity), clipped to
[0, 100]%. 100% = the SAE's reconstruction is as good as not intervening at all; 0% =
as bad as zeroing the hook-layer activation out entirely.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm


def calculate_cross_entropy(model_output, batch_tokens, batch_attn_mask):
    """Verbatim from InterPLM/interplm/train/fidelity.py — cross entropy per sequence
    in batch, excluding start/end tokens."""
    losses = []
    for j, mask in enumerate(batch_attn_mask):
        length = mask.sum()
        seq_logits = model_output[j, 1 : length - 1]
        seq_tokens = batch_tokens[j, 1 : length - 1]
        loss = torch.nn.functional.cross_entropy(seq_logits, seq_tokens)
        losses.append(loss.item())
    return losses


def calculate_loss_recovered(ce_autoencoder, ce_identity, ce_zero_ablation):
    """Verbatim from InterPLM/interplm/train/fidelity.py."""
    numerator = ce_autoencoder - ce_identity
    denominator = ce_zero_ablation - ce_identity
    if np.isclose(denominator, 0):
        return 0.0
    loss_recovered = 1 - (numerator / denominator)
    loss_recovered = np.clip(loss_recovered, 0, 1)
    return loss_recovered * 100


def _stub_ipython_if_broken() -> None:
    """MN5's PYTHON/3.11.5 module ships a `_sqlite3` extension built against
    `sqlite3_deserialize`, which RHEL9's system libsqlite3 doesn't export, so plain
    `import sqlite3` fails there; `nnsight` only imports IPython for `get_ipython()`
    (always False outside a notebook), and the real IPython pulls in sqlite3 via its
    `history` submodule. Stub just that one function instead. Mirrors
    `scripts/run_steering.py`'s `_stub_ipython_if_broken` (same root cause, same fix;
    duplicated rather than shared to keep this module import-light)."""
    import sys

    if "IPython" in sys.modules:
        return
    try:
        import IPython  # noqa: F401
    except Exception:
        import types
        stub = types.ModuleType("IPython")
        stub.get_ipython = lambda: None
        stub.version_info = (8, 24, 0, "")
        sys.modules["IPython"] = stub


_stub_ipython_if_broken()
from interplm.sae.intervention import get_esm_output_with_intervention  # noqa: E402


def _tokenize_batches(tokenizer, sequences: List[str], batch_size: int):
    batches = []
    for i in range(0, len(sequences), batch_size):
        chunk = sequences[i:i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
        batches.append((enc["input_ids"], enc["attention_mask"]))
    return batches


def compute_pct_loss_recovered(sae, sequences: List[str], model_name: str, layer: int,
                                device: str, batch_size: int = 8,
                                nn_model: Optional[object] = None,
                                model: Optional[object] = None,
                                tokenizer: Optional[object] = None) -> dict:
    """%Loss-Recovered for `sae` at `layer` of `model_name`, on `sequences`.

    `model`/`tokenizer`/`nn_model` may be passed in (e.g. reuse `ESMSteerer`'s) to avoid
    loading ESM twice in the same process; otherwise loaded here.
    """
    if model is None or tokenizer is None:
        from transformers import AutoTokenizer, EsmForMaskedLM
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()
    if nn_model is None:
        from nnsight import NNsight
        nn_model = NNsight(model)

    batches = _tokenize_batches(tokenizer, sequences, batch_size)

    orig_losses, zero_losses, sae_losses = [], [], []
    for batch_tokens, batch_attn_mask in tqdm(batches, desc="[loss_recovered]"):
        batch_tokens = batch_tokens.to(device)
        batch_attn_mask = batch_attn_mask.to(device)

        orig_logits, orig_hidden = get_esm_output_with_intervention(
            model, nn_model, batch_tokens, batch_attn_mask, layer)
        orig_losses.extend(calculate_cross_entropy(orig_logits, batch_tokens, batch_attn_mask))

        zero_logits, _ = get_esm_output_with_intervention(
            model, nn_model, batch_tokens, batch_attn_mask, layer,
            torch.zeros_like(orig_hidden))
        zero_losses.extend(calculate_cross_entropy(zero_logits, batch_tokens, batch_attn_mask))

        # SAE operates on standardized/normalized activations internally (same
        # `_normalize_input_and_get_norms` / `_unnormalize_output` convention
        # `scripts/run_steering.py`'s `sae_clamp` uses) — reconstruct in raw
        # activation space so the recon-error add-back convention isn't needed here
        # (unlike steering, we want the SAE's OWN reconstruction error included, not
        # cancelled — that's exactly what %LR is meant to penalize).
        x_norm, orig_norms = sae._normalize_input_and_get_norms(orig_hidden)
        recon = sae._unnormalize_output(sae.decode(sae.encode(x_norm)), orig_norms)
        sae_logits, _ = get_esm_output_with_intervention(
            model, nn_model, batch_tokens, batch_attn_mask, layer, recon)
        sae_losses.extend(calculate_cross_entropy(sae_logits, batch_tokens, batch_attn_mask))

    ce_identity = float(np.mean(orig_losses))
    ce_zero = float(np.mean(zero_losses))
    ce_sae = float(np.mean(sae_losses))
    pct_lr = calculate_loss_recovered(ce_autoencoder=ce_sae, ce_identity=ce_identity,
                                      ce_zero_ablation=ce_zero)
    return {"pct_loss_recovered": float(pct_lr), "ce_identity": ce_identity,
            "ce_zero_ablation": ce_zero, "ce_sae_recon": ce_sae, "n_sequences": len(sequences)}


# ---------------------------------------------------------------------------------------
# Delta LM Loss for several reconstructors at once (Luo et al. Table 2, ported to ESM)
# ---------------------------------------------------------------------------------------

def residue_mask(batch_attn_mask: torch.Tensor) -> torch.Tensor:
    """(B, L) bool: True on residue positions -- not CLS, not EOS, not padding.

    Luo et al. inject "all tokens in the sequence except special tokens"; for ESM that is
    every residue. It is also exactly the row set the GLP was trained on (cls+eos dropped,
    CLAUDE.md guardrail 1), so the GLP never sees a special-token activation.
    """
    lengths = batch_attn_mask.sum(dim=1)
    pos = torch.arange(batch_attn_mask.shape[1], device=batch_attn_mask.device)[None, :]
    return (pos >= 1) & (pos < (lengths[:, None] - 1))


def _ce_per_sequence(logits, targets, score_mask) -> List[float]:
    """Mean CE over the `score_mask` positions of each sequence (NaN if none)."""
    out = []
    for j in range(logits.shape[0]):
        m = score_mask[j]
        if not m.any():
            out.append(float("nan"))
            continue
        out.append(torch.nn.functional.cross_entropy(logits[j][m], targets[j][m]).item())
    return out


def compute_delta_lm_loss(reconstructors: dict, sequences: List[str], model_name: str,
                          layer: int, device: str, batch_size: int = 8,
                          mask_frac: float = 0.0, seed: int = 0,
                          max_len: int = 1022) -> dict:
    """Per-sequence ESM cross-entropy with the layer-`layer` activation replaced.

    `reconstructors`: name -> fn((N, d) raw residue activations) -> (N, d) raw. Each is
    applied to the residue rows only; CLS/EOS/padding keep their original activation.
    `identity` and `zero` (the %LR anchors) are always added.

    `mask_frac=0` is InterPLM's fidelity convention (unmasked input, CE over every
    residue -- what the released SAEs' 98-100% %LR is computed on). `mask_frac>0` masks
    that share of residues (seeded, the same positions for every arm) and scores CE on
    the masked positions only -- ESM's own training loss, the closer analogue of Luo et
    al.'s next-token loss. The mask is applied to the INPUT, so every arm reconstructs
    the activations of the masked sequence.

    Returns {"ce": {name: [per-sequence CE]}, ...}; summaries are the caller's.
    """
    from nnsight import NNsight
    from transformers import AutoTokenizer, EsmForMaskedLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()
    nn_model = NNsight(model)
    rng = torch.Generator().manual_seed(seed)

    seqs = [s[:max_len] for s in sequences]
    names = ["identity", "zero"] + [n for n in reconstructors if n not in ("identity", "zero")]
    ce = {n: [] for n in names}
    # how far each arm moves the activation: sum ||recon - x||^2 and ||x||^2, split by
    # whether the residue was masked in the input (mask_frac>0 only)
    err = {n: {"masked": [0.0, 0.0], "unmasked": [0.0, 0.0]} for n in names[2:]}
    for batch_tokens, batch_attn_mask in tqdm(_tokenize_batches(tokenizer, seqs, batch_size),
                                              desc="[delta_lm]"):
        batch_tokens = batch_tokens.to(device)
        batch_attn_mask = batch_attn_mask.to(device)
        res = residue_mask(batch_attn_mask)
        if mask_frac > 0:
            draw = torch.rand(res.shape, generator=rng).to(device) < mask_frac
            score = res & draw
            inputs = batch_tokens.masked_fill(score, tokenizer.mask_token_id)
        else:
            score, inputs = res, batch_tokens

        logits, hidden = get_esm_output_with_intervention(
            model, nn_model, inputs, batch_attn_mask, layer)
        ce["identity"].extend(_ce_per_sequence(logits, batch_tokens, score))
        rows = hidden[res].float()
        for n in names[1:]:
            new = torch.zeros_like(rows) if n == "zero" else reconstructors[n](rows)
            if n != "zero":
                was_masked = (inputs != batch_tokens)[res]
                for key, sel in (("masked", was_masked), ("unmasked", ~was_masked)):
                    err[n][key][0] += float(((new[sel] - rows[sel]) ** 2).sum())
                    err[n][key][1] += float((rows[sel] ** 2).sum())
            patched = hidden.clone()
            patched[res] = new.to(hidden.dtype)
            logits_n, _ = get_esm_output_with_intervention(
                model, nn_model, inputs, batch_attn_mask, layer, patched)
            ce[n].extend(_ce_per_sequence(logits_n, batch_tokens, score))
    rel = {n: {k: (float(np.sqrt(a / b)) if b > 0 else None) for k, (a, b) in d.items()}
           for n, d in err.items()}
    return {"ce": ce, "rel_error": rel, "n_sequences": len(seqs), "mask_frac": mask_frac,
            "max_len": max_len}
