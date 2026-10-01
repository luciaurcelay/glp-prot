#!/usr/bin/env python
"""Per-residue ESM-2 activations for the Swiss-Prot training pool, several layers at once.

Unlike `extract_activations.py` (one layer, flat store, protein boundaries discarded),
this keeps every row addressable as (accession, residue) so activations can be joined
to the pool's per-residue annotations. One forward pass serves all --layers.

Hook parity: extraction goes through InterPLM's ESM embedder
(`extract_embeddings_multiple_layers`), the same call `ActivationExtractor` wraps; the
job ends by re-embedding a few proteins one at a time with `ActivationExtractor` and
comparing.

Layout under --out-dir (each layer_<L>/ is an `ActivationStore` directory):
  index.tsv                  accession, offset, length — in pool.tsv.gz row order;
                             rows are stored length-sorted, so offsets are NOT monotonic
  layer_<L>/activations.dat  fp16 (n_residues, d) memmap, row = index offset + residue
  layer_<L>/meta.json, layer_<L>/rep_statistics.pt
  progress.json              completed batch ids (resume after a timeout)
"""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from glp_plm.data.activation_extractor import ActivationExtractor
from glp_plm.data.activation_store import ActivationStore

csv.field_size_limit(10**9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-tsv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-name", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--layers", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--tokens-per-batch", type=int, default=65536)
    ap.add_argument("--checkpoint-every", type=int, default=200, help="batches")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    accs, seqs = [], []
    with gzip.open(args.pool_tsv, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            accs.append(row["Entry"])
            seqs.append(row["Sequence"])
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    n_rows = int(lens.sum())
    assert lens.max() <= 1022, "pool must be pre-filtered to ESM context (build_swissprot_pool.py)"

    # Rows are laid out in PROCESSING order (length-sorted), not pool order, so every
    # batch is one contiguous append. Pool-order offsets made each batch scatter small
    # writes across the whole file, and GPFS allocates whole blocks per write — the first
    # full run was ~10x slower than the smoke test for that reason. index.tsv (pool row
    # order) maps each accession to its offset, so consumers never assume contiguity.
    order = np.argsort(lens, kind="stable")
    offsets = np.empty_like(lens)
    offsets[order] = np.concatenate([[0], np.cumsum(lens[order])[:-1]])

    # Written fresh unless resuming: a stale index from an earlier layout would
    # silently misalign every row with its residue.
    index_path = out / "index.tsv"
    if not (out / "progress.json").exists():
        with open(index_path, "w") as f:
            f.write("accession\toffset\tlength\n")
            for a, o, l in zip(accs, offsets, lens):
                f.write(f"{a}\t{o}\t{l}\n")

    # Length-sorted batches under a padded-token budget; each batch writes to fixed
    # offsets, so batch ids are stable across restarts.
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (lens[i] + 2) > args.tokens_per_batch:
            batches.append(cur)
            cur = []
        cur.append(int(i))
    batches.append(cur)

    extractor = ActivationExtractor(args.model_name, layer=args.layers[0], device="cuda")
    emb = extractor._embedder
    d = emb.model.config.hidden_size

    progress_path = out / "progress.json"
    done = set(json.loads(progress_path.read_text())["done"]) if progress_path.exists() else set()
    mms = {}
    for L in args.layers:
        p = out / f"layer_{L}" / "activations.dat"
        p.parent.mkdir(exist_ok=True)
        mode = "r+" if (p.exists() and done) else "w+"
        mms[L] = np.memmap(p, dtype=np.float16, mode=mode, shape=(n_rows, d))
    print(f"[pool-extract] {len(seqs):,} proteins, {n_rows:,} residues, layers {args.layers}, "
          f"d={d}; {len(batches):,} batches, {len(done):,} already done", flush=True)

    def checkpoint():
        for mm in mms.values():
            mm.flush()
        progress_path.write_text(json.dumps({"done": sorted(done)}))

    t0, since = time.time(), 0
    for b, idx in enumerate(batches):
        if b in done:
            continue
        batch_seqs = [seqs[i] for i in idx]
        flat = emb.extract_embeddings_multiple_layers(
            batch_seqs, args.layers, batch_size=len(batch_seqs), shuffle=False)
        for L in args.layers:
            x = flat[L].to(torch.float16).numpy()
            assert len(x) == lens[idx].sum(), (b, len(x), lens[idx].sum())
            pos = 0
            for i in idx:
                mms[L][offsets[i]:offsets[i] + lens[i]] = x[pos:pos + lens[i]]
                pos += lens[i]
        done.add(b)
        since += 1
        if since >= args.checkpoint_every:
            checkpoint()
            since = 0
            el = time.time() - t0
            print(f"[pool-extract] {len(done):,}/{len(batches):,} batches  {el/60:.1f} min",
                  flush=True)
    checkpoint()

    for L in args.layers:
        meta = out / f"layer_{L}" / "meta.json"
        meta.write_text(json.dumps({"n": n_rows, "d": d, "dtype": "float16",
                                    "model_name": args.model_name, "layer": L}))
        s = ActivationStore(out / f"layer_{L}", d=d).fit_scaler()
        print(f"[pool-extract] layer {L}: scaler mean|std ~ {s.mean.mean():.3f}|"
              f"{s.std.mean():.3f}", flush=True)

    # Hook-parity spot check: single-sequence path vs stored rows, every layer.
    rng = np.random.default_rng(0)
    for i in rng.choice(len(seqs), 5, replace=False):
        for L in args.layers:
            extractor.layer = L
            ref = extractor.extract_single(seqs[i])
            ref = (ref.cpu().numpy() if torch.is_tensor(ref) else ref).astype(np.float16)
            got = np.asarray(mms[L][offsets[i]:offsets[i] + lens[i]])
            # Relative: batched (padded) vs single forward differ at float noise, and
            # ESM-2 has a few large-magnitude residual dims where fp16 spacing is coarse.
            err = (np.abs(ref.astype(np.float32) - got.astype(np.float32)).max()
                   / np.abs(ref.astype(np.float32)).max())
            assert got.shape == ref.shape and err < 1e-2, (accs[i], L, got.shape, ref.shape, err)
    print("[pool-extract] parity spot-check OK (5 proteins x all layers)", flush=True)


if __name__ == "__main__":
    main()
