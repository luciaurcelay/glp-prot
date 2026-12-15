#!/usr/bin/env python
"""§74 checks 3 and 4: does `resid(L | pppl)` move along the loop, and what round should
have been chosen?

Check 3 is the gate for a stopping rule. §73.5 measured the two prices against the
decoding loop and both were effectively blind to it: `d_rel` rises 0.2-4.2% and
`delta_rel` 2.2-6.5% over ten rounds (Kendall tau 0.010-0.107) while pLDDT falls 12-16%,
in every alpha x arm cell. If `resid` is as flat, no threshold on it can serve as a
stopping criterion either, and check 4's regression is the only remaining route to R.

Check 4 does not invent a rule and test it. It finds the round that SHOULD have been
chosen -- per trajectory, the round maximising property gain subject to retaining that
trajectory's own round-0 pLDDT -- and then asks which available signal predicts it. The
constraint is each protein's own round-0 value, which is pairing (§13 finding 1's rule),
not a pLDDT filter (§13 finding 4's ban).

**Report the spread of oracle rounds first.** If it is narrow, a constant R is the right
answer and no signal is needed -- which is still more than Huang et al. justify, since they
pick R by hand and differently per property with no stated criterion.

Sequence-level `resid` is fitted two ways, because §21.5's convention and §74's
per-protein rule disagree at this level and the choice is not obvious:
  * `resid_pooled`   -- one OLS of seq-L on seq-pppl across the whole generation set
                        (§21.5's convention, where the residual was defined)
  * `resid_perprot`  -- one fit per init protein, across its own rows (§74's rule, since
                        pppl scales differ between proteins)
Both are reported for every number below; if they disagree, that is the finding.

`d_rel` and `delta_rel` come from §73.5's `displacement_vs_fold.csv`, joined on
`sample_id`, so no displacement is recomputed.

Limitation to quote with any result: all four trajectory runs use `--mask-selection
random`, so this is one site rule, not "across rules". Round 0 is the state after the
first round of editing, not the init, so "round-0 foldability" is that.

Usage (GPU):
  python scripts/adhoc_resid_rounds.py --config ... --ckpt ... --scaler ... \
      --runs <dir>/..._traj [...] --displacement-csv <dir>/displacement_vs_fold.csv \
      --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.eval.steering_properties import is_degenerate_sequence  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from adhoc_resid_site_checks import _MLMShim, pppl_per_residue, residualise  # noqa: E402

SIGNALS = ["resid_pooled", "resid_perprot", "L_seq", "pppl", "d_rel", "delta_rel",
           "max_aa_frac", "plddt"]


def load_run(run: Path) -> list:
    """Join round_sequences.csv to fold_rounds.csv on sample_id (as §73.3 did)."""
    seqs = list(csv.DictReader(open(run / "round_sequences.csv")))
    fold = {r["sample_id"]: r for r in csv.DictReader(open(run / "fold_rounds.csv"))}
    out = []
    for r in seqs:
        f = fold.get(r["sample_id"])
        if not f or not f.get("plddt"):
            continue
        out.append({"run": run.name, "sample_id": r["sample_id"],
                    "traj": f'{run.name}|{r["base_sample_id"]}',
                    "init": r["init_sequence_id"], "round": int(r["round"]),
                    "alpha": float(r["alpha"]), "direction": r["direction"],
                    "corrected": r["corrected"] == "True", "sequence": r["sequence"],
                    "prop": float(r["prop_current"]), "length": int(r["length"]),
                    "plddt": float(f["plddt"]), "ptm": float(f["ptm"])})
    return out


@torch.no_grad()
def seq_loss(model, scaler, h: torch.Tensor, n_draws: int,
             generator: torch.Generator) -> float:
    """Sequence-level GLP loss: shared t per draw, averaged over positions and draws."""
    z0 = scaler.standardize(h)
    L = z0.shape[0]
    vals = []
    for _ in range(n_draws):
        t = torch.rand((1,), device=z0.device, generator=generator).expand(L)
        eps = torch.randn(z0.shape, device=z0.device, generator=generator, dtype=z0.dtype)
        vals.append(float(fm._loss_at(model, z0, t, eps).double().mean().item()))
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--displacement-csv", default=None,
                    help="§73.5's displacement_vs_fold.csv, joined on sample_id")
    ap.add_argument("--loss-draws", type=int, default=8)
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
    shim = _MLMShim(cfg.data.model_name, device)

    rows = []
    for r in args.runs:
        rows += load_run(Path(r))
    if args.max_rows:
        rows = rows[:args.max_rows]
    disp = {}
    if args.displacement_csv and Path(args.displacement_csv).exists():
        disp = {r["sample_id"]: r
                for r in csv.DictReader(open(args.displacement_csv))}
        print(f"[§74.3] joined {len(disp)} displacement rows from §73.5", flush=True)
    print(f"[§74.3] {len(rows)} folded (sequence, round) rows from {len(args.runs)} runs",
          flush=True)

    g = torch.Generator(device=device); g.manual_seed(args.seed)
    cache = {}
    for i, r in enumerate(rows):
        seq = r["sequence"]
        if seq not in cache:
            h = torch.from_numpy(extractor.extract_single(seq)).float().to(device)
            cache[seq] = (seq_loss(model, scaler, h, args.loss_draws, g),
                          float(np.exp(pppl_per_residue(shim, seq, device).mean())))
        r["L_seq"], r["pppl"] = cache[seq]
        r["degenerate"] = bool(is_degenerate_sequence(seq))
        cnt = Counter(seq)
        r["max_aa_frac"] = max(cnt.values()) / len(seq)
        d = disp.get(r["sample_id"])
        r["d_rel"] = float(d["d_rel"]) if d else np.nan
        r["delta_rel"] = float(d["delta_rel"]) if d else np.nan
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)}  (unique sequences cached: {len(cache)})",
                  flush=True)

    # ---- the two residualisations ----------------------------------------------------
    Ls = np.array([r["L_seq"] for r in rows])
    pp = np.array([r["pppl"] for r in rows])
    for r, val in zip(rows, residualise(Ls, pp)):
        r["resid_pooled"] = float(val)
    by_init = defaultdict(list)
    for i, r in enumerate(rows):
        by_init[r["init"]].append(i)
    for idxs in by_init.values():
        idxs = np.array(idxs)
        res = residualise(Ls[idxs], pp[idxs])
        for j, val in zip(idxs, res):
            rows[j]["resid_perprot"] = float(val)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fields = ["run", "traj", "init", "sample_id", "round", "alpha", "direction",
              "corrected", "length", "plddt", "ptm", "prop", "degenerate", "L_seq",
              "pppl", "resid_pooled", "resid_perprot", "max_aa_frac", "d_rel", "delta_rel"]
    with open(out / "resid_rounds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    alpha = np.array([r["alpha"] for r in rows])
    corr = np.array([r["corrected"] for r in rows])
    rnd = np.array([r["round"] for r in rows])
    plddt = np.array([r["plddt"] for r in rows])

    # ---- check 3: flat along the loop? (§73.5's format exactly) -----------------------
    print(f"\n==== check 3: does resid move along the loop? (within alpha x arm) ====")
    print(f"{'alpha':>6} {'arm':>10} {'n':>5} | " + " | ".join(
        f"{s:>12} {'%':>7} {'tau':>6}" for s in
        ("resid_pooled", "resid_perprt", "L_seq", "pppl", "pLDDT")))
    flat = []
    for a in sorted(set(alpha.tolist())):
        for c in (False, True):
            m = (alpha == a) & (corr == c)
            if m.sum() < 100:
                continue
            r0 = sorted(set(rnd[m].tolist()))
            first, last = r0[0], r0[-1]
            cell = {"alpha": a, "corrected": bool(c), "n": int(m.sum())}
            line = f"{a:>6.2f} {'corrected' if c else 'naive':>10} {m.sum():>5} | "
            parts = []
            for name in ("resid_pooled", "resid_perprot", "L_seq", "pppl", "plddt"):
                s = np.array([r[name] for r in rows])
                f_, l_ = s[m & (rnd == first)].mean(), s[m & (rnd == last)].mean()
                pct = (l_ - f_) / abs(f_) * 100.0 if f_ else np.nan
                tau = float(kendalltau(rnd[m], s[m]).statistic)
                cell.update({f"{name}_first": float(f_), f"{name}_last": float(l_),
                             f"{name}_pct_change": float(pct), f"{name}_tau_round": tau})
                parts.append(f"{l_:>12.4f} {pct:+7.1f} {tau:+6.3f}")
            flat.append(cell)
            print(line + " | ".join(parts))
    print("  benchmarks (§73.5): delta_d +2.2..+6.5% with tau 0.020-0.055, d up to "
          "tau 0.107,\n  both while pLDDT falls 12-16%. A usable stopping signal has to "
          "move WITH pLDDT.")

    # ---- check 4: the oracle stopping round ------------------------------------------
    traj = defaultdict(list)
    for i, r in enumerate(rows):
        traj[r["traj"]].append(i)

    def oracle(idxs, gated: bool):
        """Round maximising property gain subject to keeping this trajectory's own
        round-0 pLDDT. Returns None if no round qualifies (stop at once)."""
        idxs = sorted(idxs, key=lambda i: rows[i]["round"])
        r0 = rows[idxs[0]]
        sgn = 1.0 if r0["direction"] == "up" else -1.0
        best, best_gain = None, 0.0
        for i in idxs[1:]:
            r = rows[i]
            if gated and r["degenerate"]:
                continue
            if r["plddt"] < r0["plddt"]:
                continue
            gain = sgn * (r["prop"] - r0["prop"])
            if gain > best_gain:
                best, best_gain = r["round"], gain
        return best, best_gain

    print(f"\n==== check 4: the oracle stopping round ====")
    oracle_rows = []
    for key, idxs in traj.items():
        r0 = rows[sorted(idxs, key=lambda i: rows[i]["round"])[0]]
        rec = {"traj": key, "alpha": r0["alpha"], "corrected": r0["corrected"],
               "direction": r0["direction"], "init": r0["init"], "run": r0["run"]}
        for gated in (False, True):
            o, gn = oracle(idxs, gated)
            rec[f"oracle_round{'_gated' if gated else ''}"] = o
            rec[f"oracle_gain{'_gated' if gated else ''}"] = gn
        for s in SIGNALS:
            rec[f"{s}_r0"] = r0.get(s, np.nan)
        oracle_rows.append(rec)
    with open(out / "oracle_rounds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(oracle_rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(oracle_rows)

    summary4 = {}
    for gated in (False, True):
        tag = "_gated" if gated else ""
        label = "gated" if gated else "ungated"
        print(f"\n---- {label}: spread of oracle rounds, per alpha (never pooled) ----")
        print(f"{'alpha':>6} {'arm':>10} {'n_traj':>7} {'no round':>9} {'mean':>6} "
              f"{'sd':>6} {'median':>7} {'mode':>5} {'at last':>8}")
        for a in sorted({r["alpha"] for r in oracle_rows}):
            for c in (False, True):
                sel = [r for r in oracle_rows
                       if r["alpha"] == a and r["corrected"] == c]
                if not sel:
                    continue
                vals = [r[f"oracle_round{tag}"] for r in sel]
                ok = [x for x in vals if x is not None]
                n_none = sum(1 for x in vals if x is None)
                mode = Counter(ok).most_common(1)[0][0] if ok else None
                last = sum(1 for x in ok if x == max(rnd))
                summary4[f"{label}/a{a}/{'corr' if c else 'naive'}"] = {
                    "n_traj": len(sel), "n_no_round": n_none,
                    "mean": float(np.mean(ok)) if ok else None,
                    "sd": float(np.std(ok, ddof=1)) if len(ok) > 1 else None,
                    "median": float(np.median(ok)) if ok else None,
                    "mode": mode, "frac_at_last": last / len(ok) if ok else None}
                print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} {len(sel):>7} "
                      f"{n_none:>9} {np.mean(ok) if ok else float('nan'):>6.2f} "
                      f"{(np.std(ok, ddof=1) if len(ok) > 1 else float('nan')):>6.2f} "
                      f"{(np.median(ok) if ok else float('nan')):>7.1f} "
                      f"{str(mode):>5} {last / len(ok) if ok else float('nan'):>8.2f}")

    # constant-R baseline: what does per-protein adaptivity actually buy?
    print(f"\n---- is a constant R enough? mean achieved gain (violation scores 0) ----")
    print(f"{'alpha':>6} {'arm':>10} | " + " ".join(f"{('R=' + str(q)):>7}"
                                                    for q in sorted(set(rnd.tolist()))[1:])
          + f" | {'best R':>7} {'oracle':>7} {'regret':>7}")
    const = {}
    for a in sorted(set(alpha.tolist())):
        for c in (False, True):
            keys = [k for k, idxs in traj.items()
                    if rows[idxs[0]]["alpha"] == a and rows[idxs[0]]["corrected"] == c]
            if not keys:
                continue
            per_R = {}
            for q in sorted(set(rnd.tolist()))[1:]:
                gains = []
                for k in keys:
                    idxs = sorted(traj[k], key=lambda i: rows[i]["round"])
                    r0 = rows[idxs[0]]
                    sgn = 1.0 if r0["direction"] == "up" else -1.0
                    hit = [rows[i] for i in idxs if rows[i]["round"] == q]
                    if not hit:
                        gains.append(0.0); continue
                    r = hit[0]
                    gains.append(sgn * (r["prop"] - r0["prop"])
                                 if r["plddt"] >= r0["plddt"] else 0.0)
                per_R[q] = float(np.mean(gains))
            orc = float(np.mean([r["oracle_gain"] for r in oracle_rows
                                 if r["alpha"] == a and r["corrected"] == c]))
            bestR = max(per_R, key=per_R.get)
            const[f"a{a}/{'corr' if c else 'naive'}"] = {
                "per_R": per_R, "best_R": bestR, "best_R_gain": per_R[bestR],
                "oracle_gain": orc, "regret": orc - per_R[bestR]}
            print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} | "
                  + " ".join(f"{per_R[q]:7.3f}" for q in sorted(per_R))
                  + f" | {bestR:>7} {orc:>7.3f} {orc - per_R[bestR]:>7.3f}")
    print("  regret = what a per-protein rule could buy over the best single R. Small "
          "regret => R is a constant.")

    # which signal predicts the oracle round?
    print(f"\n---- which signal predicts the oracle round? Spearman(signal at round 0, "
          f"oracle round) ----")
    print(f"{'alpha':>6} {'arm':>10} {'n':>5} | " + " ".join(f"{s[:11]:>12}"
                                                             for s in SIGNALS))
    pred = {}
    for a in sorted({r["alpha"] for r in oracle_rows}):
        for c in (False, True):
            sel = [r for r in oracle_rows if r["alpha"] == a and r["corrected"] == c
                   and r["oracle_round"] is not None]
            if len(sel) < 20:
                continue
            y = np.array([r["oracle_round"] for r in sel], dtype=float)
            cells = {}
            for s in SIGNALS:
                x = np.array([r[f"{s}_r0"] for r in sel], dtype=float)
                cells[s] = (float(spearmanr(x, y).statistic)
                            if np.isfinite(x).all() and x.std() > 0 else np.nan)
            pred[f"a{a}/{'corr' if c else 'naive'}"] = cells
            print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} {len(sel):>5} | "
                  + " ".join(f"{cells[s]:+12.3f}" for s in SIGNALS))
    print("  the round index itself is the constant-R baseline and needs no signal.")

    (out / "resid_rounds_summary.json").write_text(json.dumps(
        {"n_rows": len(rows), "n_trajectories": len(traj),
         "runs": [Path(r).name for r in args.runs],
         "check3_flatness": flat, "check4_oracle": summary4,
         "check4_constant_R": const, "check4_predictors": pred}, indent=2))
    print(f"\n[§74.3] wrote {out}/resid_rounds_summary.json")


if __name__ == "__main__":
    main()
