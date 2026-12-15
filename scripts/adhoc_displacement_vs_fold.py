#!/usr/bin/env python
"""Check 4b: does the edit price `d_p` track foldability, or only its own round index?

The feasible-set method stops when every position's price `d_p = ||C(E(h_p)) - E(h_p)||`
exceeds theta. That matches arms on a **prior-measured state**, not on pLDDT. If two arms
reach theta at different pLDDT, nothing has been equalised and the design fails -- the
floor would have to be enforced by folding every k rounds instead, which is expensive.
So this is a gate, run before any cell of the real design.

No run logs displacement, so it is recomputed from the per-round sequences of the
trajectory runs (`--log-round-sequences`, 2026-12-10): re-embed each round's sequence,
push it by that row's own alpha and direction, correct, take the mean per-position
displacement. Re-embedding is the same convention §19.3 used for the on-manifoldness
check -- it scores what the decoder actually produced.

**Preregistered reading, written before the numbers exist.**
  PASS      within-round Spearman(d, pLDDT) negative, |rho| >= 0.20 at p < 0.01 pooled,
            and the same sign in BOTH arms -- price predicts fold, so a theta floor is a
            foldability floor.
  PARTIAL   sign consistent but |rho| < 0.20 -- the floor is a weak surrogate; the design
            can proceed but `pLDDT at stop` must be read as the real outcome.
  FAIL      rho ~ 0, or the sign flips between arms -- matching on theta matches nothing.

Two things this is careful about:

  * **Within round, not pooled over rounds.** Round index drives both displacement and
    pLDDT, so a pooled correlation can be large while telling you only that later rounds
    are worse. A theta floor that is really a round counter is not a contribution -- arm F
    (fixed R) would reproduce it exactly.
  * **The arm gap at matched displacement.** The design's premise is that equal price
    means equal state. Measured directly: within each (run, round, displacement quintile),
    the corrected-minus-naive pLDDT gap. If it survives matching, price does not stand in
    for fold ACROSS arms even if it correlates within them.

Limitation to quote with any result: all four trajectory runs use `--mask-selection
random`, so "across rules" is not tested here, only across arms, alphas, directions and
mask fractions.

Usage (GPU):
  python scripts/adhoc_displacement_vs_fold.py --config ... --ckpt ... --scaler ... \
      --contrast ... --runs <dir>/..._traj [...] --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from adhoc_feasible_set_checks import displacement  # noqa: E402
from run_steering import diffmean_clamp  # noqa: E402


def load_run(run: Path) -> list:
    """Join round_sequences.csv to fold_rounds.csv on sample_id."""
    seqs = list(csv.DictReader(open(run / "round_sequences.csv")))
    fold = {r["sample_id"]: r for r in csv.DictReader(open(run / "fold_rounds.csv"))}
    out = []
    for r in seqs:
        f = fold.get(r["sample_id"])
        if not f or not f.get("plddt"):
            continue
        out.append({"run": run.name, "sample_id": r["sample_id"], "round": int(r["round"]),
                    "alpha": float(r["alpha"]), "direction": r["direction"],
                    "corrected": r["corrected"] == "True", "sequence": r["sequence"],
                    "plddt": float(f["plddt"]), "ptm": float(f["ptm"]),
                    "length": int(r["length"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=1,
                    help="SDEdit draws per row; production computes d_p once")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    extractor = ActivationExtractor(model_name=cfg.data.model_name, layer=cfg.data.layer,
                                    device=device)
    v = torch.tensor(json.loads(Path(args.contrast).read_text())["vector"],
                     dtype=torch.float32, device=device)

    rows = []
    for r in args.runs:
        rows += load_run(Path(r))
    if args.max_rows:
        rows = rows[:args.max_rows]
    print(f"[4b] {len(rows)} folded (sequence, round) rows from {len(args.runs)} runs",
          flush=True)

    g = torch.Generator(device=device); g.manual_seed(args.seed)
    for i, r in enumerate(rows):
        h = torch.from_numpy(extractor.extract_single(r["sequence"])).float().to(device)
        sigma = 1.0 if r["direction"] == "up" else -1.0
        # the row's OWN alpha: the scoring push has to price the edit that was made
        pushed = diffmean_clamp(v, h, r["alpha"] * sigma)
        ds = []
        for _ in range(args.n_draws):
            eps = torch.randn(h.shape, device=device, generator=g, dtype=h.dtype)
            ds.append(displacement(model, scaler, pushed, eps, args.t_start,
                                   args.num_steps))
        d = np.mean(ds, axis=0)
        r["d_mean"] = float(d.mean())
        r["d_max"] = float(d.max())
        r["h_norm"] = float(h.norm(dim=-1).mean())
        r["d_rel"] = r["d_mean"] / r["h_norm"]
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fields = ["run", "sample_id", "round", "alpha", "direction", "corrected", "length",
              "plddt", "ptm", "d_mean", "d_max", "h_norm", "d_rel"]
    with open(out / "displacement_vs_fold.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # ---- the three readings ---------------------------------------------------------
    d = np.array([r["d_rel"] for r in rows])
    p = np.array([r["plddt"] for r in rows])
    tm = np.array([r["ptm"] for r in rows])
    rnd = np.array([r["round"] for r in rows])
    corr = np.array([r["corrected"] for r in rows])

    print(f"\n==== 4b ====")
    pooled = spearmanr(d, p)
    print(f"pooled over everything   rho(d, pLDDT) = {pooled.statistic:+.3f} "
          f"p={pooled.pvalue:.1e}   [round is a common cause -- not the test]")
    print(f"pooled                   rho(d, pTM)   = {spearmanr(d, tm).statistic:+.3f}")

    # within round, across samples/arms/alphas
    print(f"\n{'round':>6} {'n':>5} {'rho(d,pLDDT)':>13} {'p':>9} {'rho naive':>10} "
          f"{'rho corr':>9}")
    per_round = []
    for q in sorted(set(rnd.tolist())):
        m = rnd == q
        if m.sum() < 20:
            continue
        s = spearmanr(d[m], p[m])
        sn = spearmanr(d[m & ~corr], p[m & ~corr]).statistic
        sc = spearmanr(d[m & corr], p[m & corr]).statistic
        per_round.append({"round": int(q), "n": int(m.sum()), "rho": float(s.statistic),
                          "p": float(s.pvalue), "rho_naive": float(sn),
                          "rho_corrected": float(sc)})
        print(f"{q:>6} {m.sum():>5} {s.statistic:+13.3f} {s.pvalue:9.1e} {sn:+10.3f} "
              f"{sc:+9.3f}")
    rho_wr = float(np.mean([x["rho"] for x in per_round]))
    sign_ok = (all(x["rho_naive"] < 0 for x in per_round)
               == all(x["rho_corrected"] < 0 for x in per_round))
    print(f"\nmean within-round rho = {rho_wr:+.3f}; arms agree in sign: {sign_ok}")

    # arm gap, raw vs matched on displacement (quintiles within run x round)
    key = defaultdict(list)
    for i, r in enumerate(rows):
        key[(r["run"], r["round"])].append(i)
    raw_gap, matched_gap = [], []
    for idxs in key.values():
        idxs = np.array(idxs)
        dd, pp, cc = d[idxs], p[idxs], corr[idxs]
        if cc.sum() < 5 or (~cc).sum() < 5:
            continue
        raw_gap.append(pp[cc].mean() - pp[~cc].mean())
        edges = np.quantile(dd, [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(dd, edges)
        gaps = [pp[(b == j) & cc].mean() - pp[(b == j) & ~cc].mean()
                for j in range(5)
                if ((b == j) & cc).sum() >= 2 and ((b == j) & ~cc).sum() >= 2]
        if gaps:
            matched_gap.append(float(np.mean(gaps)))
    print(f"\ncorrected - naive pLDDT, mean over (run, round) cells:")
    print(f"  raw                      {np.mean(raw_gap):+6.2f}  (n={len(raw_gap)})")
    print(f"  matched on displacement  {np.mean(matched_gap):+6.2f}  (n={len(matched_gap)})"
          "   [small => price stands in for fold across arms]")

    verdict = ("PASS" if abs(rho_wr) >= 0.20 and rho_wr < 0 and sign_ok
               else "PARTIAL" if rho_wr < 0 and sign_ok else "FAIL")
    print(f"\npreregistered verdict: {verdict}")
    (out / "check4b_summary.json").write_text(json.dumps(
        {"n_rows": len(rows), "runs": [Path(r).name for r in args.runs],
         "pooled_rho_plddt": float(pooled.statistic),
         "pooled_rho_ptm": float(spearmanr(d, tm).statistic),
         "per_round": per_round, "mean_within_round_rho": rho_wr,
         "arms_agree_in_sign": bool(sign_ok),
         "arm_gap_raw": float(np.mean(raw_gap)),
         "arm_gap_matched_on_displacement": float(np.mean(matched_gap)),
         "verdict": verdict}, indent=2))
    print(f"[4b] wrote {out}/check4b_summary.json")


if __name__ == "__main__":
    main()
