#!/usr/bin/env python
"""Train the solubility and thermostability oracles (Zhang et al. arXiv:2608.18597 App. A).

Frozen ESM-2 650M, mean-pooled over residues, MLP head. Solubility on DeepSol's binary
splits; thermostability on FLIP's meltome `mixed_split` median Tm. Their retrains land at
test accuracy 0.651 and test Spearman 0.687 -- `glp_plm/eval/property_oracles.py` explains
why we want our own copy, what deviates, and why a Spearman *above* 0.687 here would be
cause for suspicion rather than celebration (their Tm oracle had no redundancy reduction;
our split is clustered at 20% identity).

Features are cached to .npy next to the checkpoints, keyed by model/layer/split, because
embedding ~100k sequences through 650M is the expensive part and the head trains in
seconds -- re-running to change the head costs nothing after the first pass.

Needs a GPU for the embedding pass. Run via scripts/launchers/submit_train_property_oracles.sh.

Usage:
  python scripts/train_property_oracles.py --out-dir runs/property_oracles
  python scripts/train_property_oracles.py --tasks solubility --layer 17
  python scripts/train_property_oracles.py --limit-train 2000   # smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval.property_benchmarks import (benchmark_root, load_deepsol, load_meltome)
from glp_plm.eval.property_oracles import (ORACLE_LAYER, ORACLE_MODEL, REFERENCE_NUMBERS,
                                           OracleConfig, PropertyOracle, embed_mean_pooled,
                                           evaluate_oracle, train_oracle)
from glp_plm.utils import get_device, set_seed

#: task -> (loader, its three split names). DeepSol ships train/val/test files; FLIP's
#: meltome carries train/test in a `set` column with a `validation` flag inside train,
#: which `load_meltome` exposes as the pseudo-subset "val" below.
TASKS = ("solubility", "thermostability")


def _meltome_subsets(root: Optional[str], aggregate: str) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """train / val / test for the meltome, honoring FLIP's own `validation` flag.

    FLIP marks validation rows *inside* the train set, so a naive read of `set` would
    train on its own validation rows and early-stop against data it had just fit.
    """
    import csv

    from glp_plm.eval.property_benchmarks import meltome_csv
    from glp_plm.eval.property_benchmarks import _clean  # noqa: PLC2701  (same package)

    path = meltome_csv(root)
    buckets: Dict[str, List[Tuple[str, float]]] = {"train": [], "val": [], "test": []}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            target = (row.get("target") or "").strip()
            if not target:
                continue
            split = (row.get("set") or "").strip()
            is_val = (row.get("validation") or "").strip().lower() in ("true", "1", "yes")
            key = "test" if split == "test" else ("val" if is_val else "train")
            buckets[key].append((row.get("sequence", ""), float(target)))
    out = {}
    for key, pairs in buckets.items():
        seqs, targets, n_nc, n_dup = _clean(pairs, aggregate)
        print(f"  meltome {key}: {len(seqs)} sequences "
              f"(dropped {n_nc} non-canonical, collapsed {n_dup} repeat measurements)")
        out[key] = (seqs, np.asarray(targets, dtype=float))
    return out


def _deepsol_subsets(root: Optional[str], aggregate: str) -> Dict[str, Tuple[List[str], np.ndarray]]:
    out = {}
    for key, subset in (("train", "train"), ("val", "val"), ("test", "test")):
        b = load_deepsol(root, subset=subset, aggregate=aggregate)
        print(f"  deepsol {key}: {len(b)} sequences "
              f"(dropped {b.n_dropped_noncanonical} non-canonical, "
              f"{b.n_dropped_duplicate} duplicate/conflicting)")
        out[key] = (list(b.sequences), np.asarray(b.targets, dtype=float))
    return out


def load_task(task: str, root: Optional[str], aggregate: str
              ) -> Dict[str, Tuple[List[str], np.ndarray]]:
    if task == "solubility":
        return _deepsol_subsets(root, aggregate)
    if task == "thermostability":
        return _meltome_subsets(root, aggregate)
    raise KeyError(task)


def features_for(task: str, split: str, seqs: List[str], cache_dir: Path, *,
                 model_name: str, layer: int, device: str, batch_tokens: int,
                 refresh: bool) -> np.ndarray:
    """Embed with an on-disk cache keyed by everything that changes the features.

    The row count is in the key as well as the model and layer: a cache built from a
    --limit-train smoke run must never be silently reused for the full run.
    """
    tag = f"{task}_{split}_{Path(model_name).name}_L{layer}_n{len(seqs)}"
    path = cache_dir / f"feats_{tag}.npy"
    if path.exists() and not refresh:
        feats = np.load(path)
        if feats.shape[0] == len(seqs):
            print(f"  [cache] {path.name} -> {feats.shape}")
            return feats
        print(f"  [cache] {path.name} has {feats.shape[0]} rows, need {len(seqs)}; re-embedding")
    t0 = time.time()
    feats, n_trunc = embed_mean_pooled(seqs, model_name=model_name, layer=layer,
                                       device=device, batch_tokens=batch_tokens)
    print(f"  embedded {task}/{split}: {feats.shape} in {time.time() - t0:.0f}s"
          + (f"; TRUNCATED {n_trunc} sequences to the model limit" if n_trunc else ""))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="runs/property_oracles")
    ap.add_argument("--benchmark-root", default=None)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--model-name", default=ORACLE_MODEL)
    ap.add_argument("--layer", type=int, default=ORACLE_LAYER,
                    help=f"hidden_states index to mean-pool (default {ORACLE_LAYER}, the "
                         "final block; 17 is the layer the paper uses for Mahalanobis)")
    ap.add_argument("--aggregate", default="median", choices=("median", "first"),
                    help="how repeated measurements of one sequence collapse "
                         "(default median, the paper's 'Meltome median Tm')")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--limit-train", type=int, default=0,
                    help="cap train rows for a smoke test (0 = all)")
    ap.add_argument("--limit-eval", type=int, default=0,
                    help="cap val/test rows too (smoke test only -- a capped test number "
                         "is not comparable to the papers')")
    ap.add_argument("--hidden", default="512,128")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh-features", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in TASKS]
    if bad:
        ap.error(f"unknown task(s) {bad}; choose from {list(TASKS)}")

    set_seed(args.seed)
    device = args.device or get_device()
    out = Path(args.out_dir)
    cache = out / "features"
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  benchmark_root={benchmark_root(args.benchmark_root)}")
    print(f"feature extractor: {args.model_name} layer {args.layer}, mean-pooled\n")

    summary: Dict[str, dict] = {}
    for task in tasks:
        print(f"=== {task}")
        splits = load_task(task, args.benchmark_root, args.aggregate)
        if args.limit_train:
            seqs, y = splits["train"]
            splits["train"] = (seqs[:args.limit_train], y[:args.limit_train])
            print(f"  [smoke] train capped to {len(splits['train'][0])} rows")
        if args.limit_eval:
            for k in ("val", "test"):
                seqs, y = splits[k]
                splits[k] = (seqs[:args.limit_eval], y[:args.limit_eval])
            print(f"  [smoke] val/test capped to {args.limit_eval} rows -- "
                  "NOT a comparable test figure")

        feats = {k: features_for(task, k, v[0], cache, model_name=args.model_name,
                                 layer=args.layer, device=device,
                                 batch_tokens=args.batch_tokens,
                                 refresh=args.refresh_features)
                 for k, v in splits.items()}

        cfg = OracleConfig(task=task, model_name=args.model_name, layer=args.layer,
                           hidden=tuple(int(h) for h in args.hidden.split(",") if h),
                           dropout=args.dropout, lr=args.lr, max_epochs=args.max_epochs,
                           patience=args.patience, seed=args.seed)
        oracle = train_oracle(feats["train"], splits["train"][1],
                              feats["val"], splits["val"][1], cfg, device=device)

        metrics = {split: evaluate_oracle(oracle, feats[split], splits[split][1])
                   for split in ("train", "val", "test")}
        ref = REFERENCE_NUMBERS[task]
        key = ref["metric"]
        print(f"  TEST {key} = {metrics['test'][key]:.4f}   "
              f"(Zhang et al. retrain {ref['zhang_retrain']}, "
              f"original published {ref['published']})")
        print(f"  all test metrics: {metrics['test']}")

        ckpt = oracle.save(out / f"oracle_{task}.pt")
        print(f"  saved {ckpt}")
        summary[task] = {"config": {k: v for k, v in vars(cfg).items()},
                         "metrics": metrics, "reference": ref,
                         "n_train": len(splits["train"][0]),
                         "n_val": len(splits["val"][0]),
                         "n_test": len(splits["test"][0]),
                         "checkpoint": str(ckpt)}
        print()

    (out / "oracle_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out / 'oracle_summary.json'}")
    print("\nReminder: an oracle score is never reported alone. Zhang et al. §3 -- a "
          "collapsed generation can score 0.99 here while pLDDT falls to 0.35.")


if __name__ == "__main__":
    main()
