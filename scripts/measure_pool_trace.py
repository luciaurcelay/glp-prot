#!/usr/bin/env python
"""Total variance tr(Sigma) of an activation pool -- the scale FD is quoted against.

WHAT IT IS FOR. FD = ||dmu||^2 + tr(S1) + tr(S2) - 2 tr((S1 S2)^1/2), so it carries the
units of the activations and grows with their total variance. That is why the FD figures
keep the two ESM-2 hosts in separate panels, as Luo et al. Table 1 does: the 8M pool has
tr(Sigma) 224.5 against the 650M pool's 24380.0, a factor of 108.6, while the two hosts'
raw FD at 1000 steps differ by 316x. Most of that 316 is units. This script measures the
number that says so.

IT IS A DIAGNOSTIC, NOT A NORMALISER. Dividing FD by tr(Sigma) to put the hosts on one
axis was tried and dropped: it is an invention of ours, it disagreed by 3x with the other
candidate normaliser (the FD floor), and nothing establishes that a model's distance to a
1280-dim pool should scale with that pool's variance. Two panels need no such assumption.

WHY NOT THE FD FLOOR EITHER, which the figures divided by until 2026-12-02. The floor --
FD between two disjoint real samples of the pool -- is a finite-sample noise level
inflated by dimension: floor/tr(Sigma) is 0.00426 at 8M against 0.01304 at 650M, 3.1x
larger at the bigger host with the same 100M-row store and the same k=50,000 draw. It is
also a one-draw estimate with a 5-8% spread between seeds -- the 0.9563 and 1.2340 on
record for the two 8M pools are one quantity measured twice, not two quantities.

Also useful for the question the trace does NOT answer: two pools with equal trace can
still be different distributions. The two 8M pools match to 0.5% here, and FD between
them is 3.485 against a within-pool floor of ~1.08.

Usage:
  python scripts/measure_pool_trace.py $GLP_DATA_ROOT/uniref50_100m_4096/train_store
  python scripts/measure_pool_trace.py <store> --n-sample 300000 --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pool_trace(store: Path, n_sample: int, seed: int) -> dict:
    meta = json.loads((store / "meta.json").read_text())
    n, d = int(meta["n"]), int(meta["d"])
    mm = np.memmap(store / "activations.dat", dtype=np.dtype(meta["dtype"]),
                   mode="r", shape=(n, d))
    k = min(n_sample, n)
    rng = np.random.default_rng(seed)
    # Sorted indices: a memmap read of scattered rows is seek-bound, and sorting turns it
    # into one forward pass over the file.
    idx = np.sort(rng.choice(n, k, replace=False))
    x = np.asarray(mm[idx], dtype=np.float64)
    return {"store": str(store), "n": n, "d": d, "n_sample": k, "seed": seed,
            "trace_cov": float(np.trace(np.cov(x, rowvar=False))),
            "mean_sq_norm": float((x ** 2).sum(1).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store", nargs="+", type=Path)
    ap.add_argument("--n-sample", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for s in args.store:
        r = pool_trace(s, args.n_sample, args.seed)
        print(f"{r['store']}\n  n={r['n']:,} d={r['d']} sample={r['n_sample']:,} "
              f"seed={r['seed']}\n  tr(Sigma) = {r['trace_cov']:.2f}   "
              f"mean||x||^2 = {r['mean_sq_norm']:.2f}")


if __name__ == "__main__":
    main()
