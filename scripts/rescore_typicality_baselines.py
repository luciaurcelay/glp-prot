#!/usr/bin/env python
"""Add the Mahalanobis baseline to a finished Exp B run, on the SAME protocol as its loss.

Step 2 of the selector experiment, and only worth running because 1B's GLP arm worked
(`scripts/analyze_typicality_selector.py`). Zhang et al. (arXiv:2608.18597) select
completed candidates with a cheap diagonal-Gaussian typicality score over natural
activations and price a GLP at ~90x its cost (their App. F). If that cheap statistic
selects against degenerate sequences as well as the GLP's own flow-matching loss does,
flow matching earns nothing as a selector and the paper has to say so.

"Same protocol" is the whole point, so each sequence is re-embedded exactly as the
generation loop did -- `ActivationExtractor.extract_single` (InterPLM's ESM embedder,
cls/eos dropped), per residue -- and then both statistics are read off those same
activations:

  * diffusion loss : `per_sample_loss(..., n_repeats=4)` averaged over residues, which is
    how `run_steering.py` filled the CSV's `diffusion_loss` column.
  * Mahalanobis    : `maha.distance(acts)`, mean over residues with max alongside, which
    is `run_steering.maha_columns`' documented protocol.

**The recomputed loss is a self-check, not decoration.** It is compared against the
stored column and the correlation is printed. If the two disagree, the re-embedding here
differs from what produced the run, and the Mahalanobis numbers would not be on the same
footing as the loss they are being compared against -- so a low correlation invalidates
the comparison rather than merely looking untidy. They will not match to the digit: both
draws of (t, eps) are random, so a near-1 Spearman with a small mean offset is the
expected outcome.

Note our Mahalanobis uses the FULL covariance (`glp_plm.eval.mahalanobis`), where theirs
is diagonal. That makes this the stronger version of the cheap baseline, which is the
right direction for a test of whether the GLP earns its cost.

Writes `<run-dir>/expB_*_typicality.csv` with the extra columns; feed it to
`analyze_typicality_selector.py --runs <label>=<dir>` (it picks the augmented CSV up
automatically when present).

Usage:
  python scripts/rescore_typicality_baselines.py --run-dir <run> --config <cfg> \
      --ckpt <glp_final.pt> --scaler <rep_statistics.pt> --mahalanobis <mahalanobis.pt>
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Optional

import _bootstrap  # noqa: F401
import numpy as np
import torch

from glp_plm.config import load_config
from glp_plm.diffusion import flow_matching as fm
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval.mahalanobis import MahalanobisModel
from glp_plm.eval.steering_properties import find_run_csv
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, set_seed

#: Columns this script adds.
NEW_COLUMNS = ["mahalanobis_mean", "mahalanobis_max", "diffusion_loss_recomputed"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--mahalanobis", required=True, help="mahalanobis.pt from fit_mahalanobis.py")
    ap.add_argument("--n-repeats", type=int, default=4,
                    help="diffusion-loss (t, eps) draws; 4 is run_steering.py's default "
                         "and therefore what the stored column used")
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="write <out-dir>/<stem>_typicality.csv instead of into --run-dir "
                         "(for runs we cannot write to); --out-csv takes precedence")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = args.device or get_device(cfg.device)
    run_dir = Path(args.run_dir)

    src = find_run_csv(run_dir)
    rows = list(csv.DictReader(src.open(newline="")))
    if args.limit:
        rows = rows[:args.limit]
    print(f"[rescore] {src} -> {len(rows)} rows; device={device}")

    from glp_plm.data.activation_extractor import ActivationExtractor

    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)
    # .to(device) is REQUIRED, not tidiness: Scaler.standardize does
    # `x.to(self.mean.device)`, so a CPU-loaded scaler silently drags z0 back to the CPU
    # while per_sample_loss builds t and eps on the GPU, and the loss dies on a device
    # mismatch. run_steering.py:1913 does the same.
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    # No .to() for the Mahalanobis fit: `whiten` calls `self._on(x.device)`, which caches
    # (mean, chol) per device and meets whatever device its input arrives on.
    maha = MahalanobisModel.load(args.mahalanobis)

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    t0 = time.time()
    n_bad = 0
    for i, r in enumerate(rows):
        seq = (r.get("sequence") or "").strip()
        if not seq:
            n_bad += 1
            for c in NEW_COLUMNS:
                r[c] = ""
            continue
        acts = torch.from_numpy(extractor.extract_single(seq)).float()
        d = maha.distance(acts.to(device))
        dl = fm.per_sample_loss(model, scaler, acts, n_repeats=args.n_repeats,
                                device=device, generator=gen).mean()
        r["mahalanobis_mean"] = f"{float(d.mean()):.6f}"
        r["mahalanobis_max"] = f"{float(d.max()):.6f}"
        r["diffusion_loss_recomputed"] = f"{float(dl):.6f}"
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- the self-check ----
    stored, recomp = [], []
    for r in rows:
        a, b = r.get("diffusion_loss"), r.get("diffusion_loss_recomputed")
        if a not in (None, "") and b not in (None, ""):
            stored.append(float(a))
            recomp.append(float(b))
    check = {"n_compared": len(stored)}
    if len(stored) > 2:
        from scipy.stats import pearsonr, spearmanr

        check.update({
            "spearman": float(spearmanr(stored, recomp).statistic),
            "pearson": float(pearsonr(stored, recomp).statistic),
            "mean_stored": float(np.mean(stored)),
            "mean_recomputed": float(np.mean(recomp)),
            "mean_abs_diff": float(np.mean(np.abs(np.array(stored) - np.array(recomp)))),
        })
        verdict = ("protocol MATCHES" if check["spearman"] >= 0.95 else
                   "protocol DIFFERS -- the Mahalanobis comparison is not on equal footing")
        check["verdict"] = verdict
        print(f"\n[self-check] recomputed vs stored diffusion_loss: "
              f"Spearman {check['spearman']:.4f}, Pearson {check['pearson']:.4f}, "
              f"means {check['mean_stored']:.4f} / {check['mean_recomputed']:.4f}")
        print(f"[self-check] {verdict}")

    name = f"{src.stem}_typicality.csv"
    dest = (Path(args.out_csv) if args.out_csv else
            Path(args.out_dir) / name if args.out_dir else run_dir / name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with dest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (dest.with_suffix(".selfcheck.json")).write_text(json.dumps(check, indent=2))
    print(f"\nwrote {dest}" + (f"  ({n_bad} rows had no sequence)" if n_bad else ""))


if __name__ == "__main__":
    main()
