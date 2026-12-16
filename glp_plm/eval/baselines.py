"""The three probing baselines pinned in PLAN §6.5 (R6), beside GLP meta-neurons.

  sae        InterPLM released SAE features at layer 4      (10,240 dims)
  raw_layer  the residual stream itself (GLP's/SAE's input)    (320 dims)
  raw_mlp    ESM-2's own FFN intermediate at layer 4         (1,280 dims)

`⚠ FAIRNESS` (PLAN §6.5): every method gets the identical candidate budget and
train/val/test discipline downstream — these functions only produce the banks.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch


# --------------------------------------------------------------------------- #
#  SAE features
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sae_bank(sae, x: torch.Tensor, batch_size: int = 8192,
             normalize_features: bool = True) -> torch.Tensor:
    """InterPLM SAE features for RAW (un-standardized) activations `x` -> (N, dict_size).

    Uses `encode_feat_subset` over all features — the path InterPLM's own analysis
    uses (it applies the SAE's internal √d input normalisation, unlike bare
    `encode`). `normalize_features` divides by the released per-feature max
    (the `ae_normalized.pt` convention).
    """
    feats = list(range(sae.dict_size))
    dev = next(sae.parameters()).device      # SAE may sit on mps/cuda; inputs are CPU
    out = []
    for i in range(0, x.shape[0], batch_size):
        chunk = x[i:i + batch_size].float().to(dev)
        out.append(sae.encode_feat_subset(chunk, feats,
                                          normalize_features=normalize_features).detach().cpu())
    return torch.cat(out, dim=0)


# --------------------------------------------------------------------------- #
#  Raw layer output
# --------------------------------------------------------------------------- #
def raw_layer_bank(x: torch.Tensor) -> torch.Tensor:
    """The residual stream itself (what both GLP and the SAE consume)."""
    return x.float()


# --------------------------------------------------------------------------- #
#  Raw ESM MLP neuron (FFN intermediate)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def raw_mlp_to_memmap(sequences: List[str], out_path, layer: int = 4,
                      model_name: str = "facebook/esm2_t6_8M_UR50D",
                      device: str = "cpu", batch_size: int = 8,
                      dtype: str = "float16"):
    """ESM-2 FFN intermediate (post-GELU, pre-output-projection) at `layer` -> memmap.

    Streams straight to disk: at 1.26M residues x 1280 dims an in-RAM bank is 6.4 GB
    (12.8 GB with the concat copy), which OOMs a 16 GB machine.

    Row order matches the activation store: sequences concatenated in order with
    <cls>/<eos>/pad dropped — the same slicing InterPLM's embedder uses
    (`esm.py:181-186`), so rows align with the per-AA labels.

    Indexing note: InterPLM "layer L" = output of block L (1-indexed) =
    `encoder.layer[L-1]` in the 0-indexed HF module list, so we hook
    `encoder.layer[L-1].intermediate`.
    """
    from pathlib import Path

    from interplm.embedders import get_embedder

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    embedder = get_embedder("esm", model_name=model_name, device=device)
    model, tok = embedder.model, embedder.tokenizer
    d_ff = model.config.intermediate_size

    encoder = getattr(model, "encoder", None) or model.esm.encoder
    target = encoder.layer[layer - 1].intermediate

    seqs = [embedder.preprocess_sequence(s) for s in sequences]
    upper = sum(len(s) for s in seqs)            # exact unless a sequence is truncated
    mm = np.memmap(out_path, dtype=dtype, mode="w+", shape=(upper, d_ff))

    captured = {}

    def hook(_mod, _inp, out):
        captured["ffn"] = out.detach()

    handle = target.register_forward_hook(hook)
    pos = 0
    flush_every = 200_000                         # rows; caps dirty page-cache growth
    next_flush = flush_every
    try:
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i + batch_size]
            inputs = tok(batch, return_tensors="pt", padding=True, truncation=True,
                         max_length=embedder.max_length)
            inputs = {k: v.to(embedder.device) for k, v in inputs.items()}
            model(**inputs)
            ffn = captured["ffn"].to("cpu")       # (B, T, d_ff)
            for j, seq in enumerate(batch):
                chunk = ffn[j, 1:len(seq) + 1, :].numpy().astype(dtype, copy=False)
                mm[pos:pos + len(chunk)] = chunk
                pos += len(chunk)
            if pos >= next_flush:                 # write back so RAM doesn't balloon
                mm.flush()
                next_flush = pos + flush_every
        mm.flush()
    finally:
        handle.remove()
        del mm
    if pos < upper:                               # truncation shortened some sequences
        with open(out_path, "r+b") as f:
            f.truncate(pos * d_ff * np.dtype(dtype).itemsize)
    return np.memmap(out_path, dtype=dtype, mode="r", shape=(pos, d_ff))


def raw_mlp_cached_bank(processed: Path, split_shards: List[int], layer: int, model_name: str,
                        device: str, cache: Path):
    """Compute (once) and cache the ESM FFN-intermediate bank for a split, on disk.

    Shared by run_probing.py (residue-level candidates) and probe_continuous.py
    (protein-pooled candidates) — both read the same per-residue cache.

    `d_ff` (FFN intermediate width) must come from the model config, not a fixed
    constant: it's 1280 for ESM-2-8M but 5120 for ESM-2-650M, and a stale hardcoded
    default here previously mis-sized a pre-existing 650M cache on read (silent
    ~4x row-count error, only caught downstream by an unrelated shape assertion).
    """
    from transformers import AutoConfig
    d_ff = AutoConfig.from_pretrained(model_name).intermediate_size
    cache = Path(cache)
    if cache.exists():
        n = cache.stat().st_size // (d_ff * np.dtype("float16").itemsize)
        return np.memmap(cache, dtype="float16", mode="r", shape=(n, d_ff))
    import pandas as pd
    rows = []
    for i in split_shards:
        df = pd.read_csv(processed / f"shard_{i}" / "protein_data.tsv", sep="\t")
        seq_col = next(c for c in df.columns if c.lower() == "sequence")
        rows.extend(str(s) for s in df[seq_col].tolist())
    print(f"[baselines] building raw_mlp cache for {len(rows):,} proteins -> {cache.name}", flush=True)
    return raw_mlp_to_memmap(rows, cache, layer=layer, model_name=model_name, device=device)


# --------------------------------------------------------------------------- #
METHODS = ["glp", "sae", "raw_layer", "raw_mlp"]
