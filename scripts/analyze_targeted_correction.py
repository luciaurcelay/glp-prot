#!/usr/bin/env python
"""§59: does it matter WHERE the correction is applied, at matched dose?

Reads the five-cell proportional chain (`chain_logs/chain_s59_r10f10.sh`) and answers
§59.3's preregistered question: against `random` at matched m, does ranking the T masked
positions by the prior's score of the STEERED state improve foldability without costing
steering-attributable efficacy?

What this script does NOT do is compare a partially-corrected cell against the fully
corrected one and call a difference a result. Correcting fewer positions is itself an
intervention, so the only contrast that isolates the prior's aim is targeted-vs-random at
the same m (§59.1). `all` and the naive arm enter only as the two ends of the dose chord,
because a rule that merely tracks that chord is a discard by §43's standard.

Every definition is imported:
  - the degeneracy gate and the fold join: `adhoc_property_axis_hre.load_prop`
  - steering-attributable efficacy (per-arm, per-init, direction-signed): `plot_gps0_tradeoff.per_init_at`
  - the coherent bootstrap over init proteins: resampled once per draw and applied to
    every arm, so an arm-minus-arm difference stays paired on the proteins.

Reported every time, per §59.3: effects gated and ungated with each arm's degenerate
rate, and the alpha=0 drift per m -- the toll this experiment exists to reduce is
measured AT alpha=0, where there is no steering to attribute anything to.

Usage:
    python scripts/analyze_targeted_correction.py \
      --runs-root runs/esm650m_1b_stream_d24_steer --name-tag _650m1b
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_gps0_tradeoff import per_init_at  # noqa: E402

from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402

#: (label, run-leaf suffix after the cell tag, corrected?). The leaf for a §59 cell is
#: the base cell plus `_c{off,on,rnd}3`; the 2x2 cells carry no suffix. `m` is the
#: correction dose: 0 = the naive arm (nothing corrected), None = `all` (every masked
#: position), an int = that many of T.
ARMS: List[Tuple[str, str, str, bool, Optional[int]]] = [
    # label                                  mask rule       leaf suffix  corrected  m
    ("no correction (naive + random)",        "random",       "",          False, 0),
    ("all corrected (random mask)",           "random",       "",          True,  None),
    ("m=3 off-manifold sites",                "random",       "_coff3",    True,  3),
    ("m=3 on-manifold sites",                 "random",       "_con3",     True,  3),
    ("m=3 random sites (dose control)",       "random",       "_crnd3",    True,  3),
]
#: The 2x2 reading that comes free with the chain: the same cell's site axis, which is
#: what §56 measured at this host. Printed, not part of the §59 verdict.
ARMS_2X2: List[Tuple[str, str, str, bool, Optional[int]]] = [
    ("naive + random (Huang-style default)",  "random",       "",          False, 0),
    ("naive + off-manifold mask",             "off_manifold", "",          False, 0),
    ("corrected + random",                    "random",       "",          True,  None),
    ("corrected + off-manifold mask (GPS-0)", "off_manifold", "",          True,  None),
]
#: §59.3's primary contrast and its two companions. Each is (treatment, reference, why).
CONTRASTS = [
    ("m=3 off-manifold sites", "m=3 random sites (dose control)",
     "PRIMARY (§59.3): targeted vs random at matched m"),
    ("m=3 on-manifold sites", "m=3 random sites (dose control)",
     "mirror end (§28's rule: a one-sided rule cannot separate a null from a flat axis)"),
    ("m=3 off-manifold sites", "m=3 on-manifold sites",
     "does the axis order anything at all"),
    ("m=3 off-manifold sites", "all corrected (random mask)",
     "dose, not aim: m=3 vs m=T"),
    ("m=3 off-manifold sites", "no correction (naive + random)",
     "dose, not aim: m=3 vs m=0"),
]
#: The same per-component decomposition §38.4 uses on the site axis, so this cell's 2x2
#: can be read against §56's verdict at this host rather than eyeballed.
CONTRASTS_2X2 = [
    ("corrected + off-manifold mask (GPS-0)", "naive + random (Huang-style default)",
     "GPS-0 over the Huang-style default"),
    ("corrected + random", "naive + random (Huang-style default)",
     "the correction half, at matched (random) masking"),
    ("corrected + off-manifold mask (GPS-0)", "corrected + random",
     "the selection half, inside the corrected arm"),
    ("naive + off-manifold mask", "naive + random (Huang-style default)",
     "the selection half, inside the naive arm"),
]


def run_dir(root: str, infix: str, rule: str, prop: str, cell: str,
            tag: str, suffix: str) -> str:
    """The leaf `_cell_tag.sh` builds: rule, property, cell, then the §59 suffix, then
    the host tag. The suffix sits BEFORE the host tag, which is why this is one
    function and not an f-string at each call site."""
    return (f"{root}/steering_diffmean_{infix}_hre_{rule}_{prop}_{cell}"
            f"{suffix}{tag}")


def degenerate_rate(root: str, a: argparse.Namespace, rule: str, suffix: str,
                    corrected: bool) -> Tuple[float, int]:
    """That arm's degenerate fraction over all alphas -- an OUTCOME, never a filter
    (§13 finding 4: the arms survive the gate at different rates)."""
    d = load_prop(run_dir(root, a.infix, rule, a.property, a.cell, a.name_tag, suffix),
                  a.property, corrected, gate=False)
    if d is None or not len(d):
        return float("nan"), 0
    flags = d.apply(is_degenerate_row, axis=1)
    return float(flags.mean()), int(len(d))


def load_arms(a: argparse.Namespace, specs, alpha: float,
              gate: bool) -> Dict[str, pd.DataFrame]:
    """Per-init efficacy + pLDDT/pTM at one alpha, for every arm in `specs`."""
    out: Dict[str, pd.DataFrame] = {}
    for label, rule, suffix, corrected, _m in specs:
        rd = run_dir(a.runs_root, a.infix, rule, a.property, a.cell, a.name_tag, suffix)
        d = load_prop(rd, a.property, corrected, gate=gate)
        if d is None:
            print(f"  MISSING {label}: {rd}")
            continue
        p = per_init_at(d, alpha)
        if not len(p):
            print(f"  EMPTY at alpha={alpha}: {label}")
            continue
        out[label] = p
    return out


def paired(t: pd.DataFrame, r: pd.DataFrame, metric: str, n_boot: int,
           seed: int) -> Optional[dict]:
    """Treatment-minus-reference on the inits both arms have, with a bootstrap CI over
    those inits and a Wilcoxon signed-rank p on the same pairs."""
    shared = sorted(set(t.index) & set(r.index))
    x = t.loc[shared, metric].to_numpy(float) - r.loc[shared, metric].to_numpy(float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return None
    rng = np.random.default_rng(seed)
    draws = np.array([np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.percentile(draws, (2.5, 97.5))
    p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
    return {"n": len(x), "mean": float(np.mean(x)), "lo": float(lo), "hi": float(hi),
            "p": float(p)}


def chord_residual(arms: Dict[str, pd.DataFrame], label: str, metric: str,
                   n_boot: int, seed: int) -> Optional[dict]:
    """How far `label` sits above the no-correction -> all-corrected chord in the
    (efficacy, metric) plane, resampled coherently over the inits all three arms share.

    §43's standard: a blend that lands ON the chord between its own parents is a
    discard, because the chord is reachable by dosing alone.
    """
    lo_end, hi_end = "no correction (naive + random)", "all corrected (random mask)"
    need = [lo_end, hi_end, label]
    if any(k not in arms for k in need):
        return None
    shared = sorted(set.intersection(*[set(arms[k].index) for k in need]))
    if len(shared) < 5:
        return None
    cols = {k: arms[k].loc[shared, ["eff", metric]].to_numpy(float) for k in need}
    rng = np.random.default_rng(seed)

    # The chord is a ratio with the two ends' efficacy gap in the denominator. When that
    # gap is itself indistinguishable from zero the residual is unbounded, and a
    # bootstrap of it returns an interval that spans the whole metric -- which READS as
    # "no effect" when it actually means "no chord". Refuse instead.
    gap = paired(arms[hi_end], arms[lo_end], "eff", n_boot, seed)
    if gap is None or gap["lo"] <= 0.0 <= gap["hi"]:
        return {"undefined": True,
                "why": "the m=0 and m=T ends do not differ in efficacy here, "
                       "so there is no chord to sit on or above"}

    def resid(idx) -> float:
        (e0, m0), (e1, m1), (e, m) = (np.nanmean(cols[k][idx], axis=0) for k in need)
        if not np.isfinite(e1 - e0) or abs(e1 - e0) < 1e-9:
            return float("nan")
        return float(m - (m0 + (m1 - m0) * (e - e0) / (e1 - e0)))

    point = resid(np.arange(len(shared)))
    draws = np.array([resid(rng.integers(0, len(shared), len(shared)))
                      for _ in range(n_boot)])
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return None
    lo, hi = np.percentile(draws, (2.5, 97.5))
    return {"n": len(shared), "mean": point, "lo": float(lo), "hi": float(hi)}


def alpha0_drift(a: argparse.Namespace, specs, gate: bool) -> List[dict]:
    """The toll at alpha=0: the property change a cell produces with no steering at all,
    per correction dose. §13 finding 1's +1.15 ΔGRAVY, measured per m."""
    rows = []
    for label, rule, suffix, corrected, m in specs:
        rd = run_dir(a.runs_root, a.infix, rule, a.property, a.cell, a.name_tag, suffix)
        d = load_prop(rd, a.property, corrected, gate=gate)
        if d is None:
            continue
        z = d[d["alpha"] == 0.0]
        if not len(z):
            continue
        rows.append({"label": label, "m": m, "n": len(z),
                     "delta_prop": float(z["delta_prop"].mean()),
                     "plddt": float(np.nanmean(z["plddt"].to_numpy(float))),
                     "ptm": float(np.nanmean(z["ptm"].to_numpy(float)))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--cell", default="r10_f10_n20")
    ap.add_argument("--name-tag", default="")
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--infix", default="hydro")
    ap.add_argument("--alphas", default="1,5", help="alphas to report the arms at")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/targeted_correction.png")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]

    print(f"§59 targeted correction — {args.runs_root} cell={args.cell}{args.name_tag} "
          f"property={args.property}")

    print("\n--- degenerate rate per arm (an outcome, never a filter) ---")
    for label, rule, suffix, corrected, _m in ARMS:
        rate, n = degenerate_rate(args.runs_root, args, rule, suffix, corrected)
        print(f"  {label:<36s} {rate*100:5.1f}%  of {n} rows")

    print("\n--- alpha=0 drift per correction dose (the toll, gated) ---")
    for r in alpha0_drift(args, ARMS, gate=True):
        m = "0 (naive)" if r["m"] == 0 else ("T (all)" if r["m"] is None else str(r["m"]))
        print(f"  m={m:<10s} {r['label']:<36s} Δ{args.property}={r['delta_prop']:+.3f} "
              f"pLDDT={r['plddt']:5.1f}  pTM={r['ptm']:.3f}  (n={r['n']})")

    figure_data: Dict[Tuple[float, str], Dict[str, pd.DataFrame]] = {}
    for gate in (True, False):
        tag = "gated" if gate else "UNGATED"
        for alpha in alphas:
            print(f"\n=== alpha={alpha:g}  [{tag}] ===")
            arms = load_arms(args, ARMS, alpha, gate)
            figure_data[(alpha, tag)] = arms
            print(f"  {'arm':<36s} {'n':>3s} {'eff':>8s} {'pLDDT':>7s} {'pTM':>7s}")
            for label, *_ in ARMS:
                if label not in arms:
                    continue
                p = arms[label]
                print(f"  {label:<36s} {len(p):>3d} "
                      f"{p['eff'].mean():>+8.3f} "
                      f"{np.nanmean(p['plddt'].to_numpy(float)):>7.1f} "
                      f"{np.nanmean(p['ptm'].to_numpy(float)):>7.3f}")
            for treat, ref, why in CONTRASTS:
                if treat not in arms or ref not in arms:
                    continue
                print(f"\n  {treat}  −  {ref}")
                print(f"    ({why})")
                for metric, fmt in (("plddt", "6.2f"), ("ptm", "6.3f"),
                                    ("eff", "6.3f")):
                    s = paired(arms[treat], arms[ref], metric, args.boot, args.seed)
                    if s is None:
                        print(f"    {metric:<6s} too few paired inits")
                        continue
                    print(f"    {metric:<6s} {s['mean']:+{fmt}}  "
                          f"[{s['lo']:+.3f}, {s['hi']:+.3f}]  "
                          f"p={s['p']:.2g}  n={s['n']}")
            for label in ("m=3 off-manifold sites", "m=3 on-manifold sites",
                          "m=3 random sites (dose control)"):
                for metric in ("plddt", "ptm"):
                    c = chord_residual(arms, label, metric, args.boot, args.seed)
                    if c is None:
                        continue
                    if c.get("undefined"):
                        if metric == "plddt" and label == "m=3 off-manifold sites":
                            print(f"  chord residual: UNDEFINED — {c['why']}")
                        continue
                    print(f"  chord residual ({metric}) {label:<34s} "
                          f"{c['mean']:+7.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] n={c['n']}")

    print("\n=== the 2x2 site axis in the same cell (context, not part of §59) ===")
    for alpha in alphas:
        arms2 = load_arms(args, ARMS_2X2, alpha, gate=True)
        print(f"  alpha={alpha:g}")
        for label, *_ in ARMS_2X2:
            if label not in arms2:
                continue
            p = arms2[label]
            print(f"    {label:<40s} n={len(p):>3d} eff={p['eff'].mean():+.3f} "
                  f"pLDDT={np.nanmean(p['plddt'].to_numpy(float)):5.1f} "
                  f"pTM={np.nanmean(p['ptm'].to_numpy(float)):.3f}")
        for treat, ref, why in CONTRASTS_2X2:
            if treat not in arms2 or ref not in arms2:
                continue
            bits = []
            for metric in ("plddt", "ptm", "eff"):
                s = paired(arms2[treat], arms2[ref], metric, args.boot, args.seed)
                if s is None:
                    continue
                bits.append(f"{metric}={s['mean']:+.3f} [{s['lo']:+.3f},{s['hi']:+.3f}] "
                            f"p={s['p']:.2g}")
            print(f"    {why}: " + "  ".join(bits))

    if not args.no_figure:
        from plot_targeted_correction import draw, draw_efficiency
        draw(args, figure_data, ARMS)
        # The efficiency figure needs the dose arms AND the two site-axis cells on one
        # pair of axes, so it reloads the union rather than reusing either block's dict.
        # `corrected + random` is the same run as `all corrected (random mask)`; the dose
        # label wins, so the method appears once.
        top = max(alphas)
        combined = load_arms(args, ARMS, top, gate=True)
        for spec in ARMS_2X2:
            if spec[0] in ("naive + off-manifold mask",
                           "corrected + off-manifold mask (GPS-0)"):
                combined.update(load_arms(args, [spec], top, gate=True))
        n_max = max((len(p) for p in combined.values()), default=0)
        draw_efficiency(args, combined, paired, top, n_max)


if __name__ == "__main__":
    main()
