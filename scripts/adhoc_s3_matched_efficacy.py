#!/usr/bin/env python
"""§76's cell read at MATCHED EFFICACY, which is the reading §76 does not contain.

§76 reported the two axes separately: efficacy at alpha=5 (shared-t +0.559 against its own
parent's +0.402 and random's +0.463 at 8M) and pLDDT per alpha (-2.28 against the parent at
alpha=5). Read that way the cell "moves one axis and not the other". But a selector that
steers 39% harder at the same alpha is not being compared like for like on foldability:
alpha is an input, efficacy is the thing the two rules differ on, so the fold numbers are
being read at three different perturbation sizes. §38.3/§39.1 settled that the defensible
comparison on this branch is fold AT A GIVEN PROPERTY CHANGE.

What this does. Each (rule, arm, host) has three alphas -- 0, 1, 5 -- so it has a
three-point curve in (attributable efficacy, pLDDT), with alpha=0 pinned at efficacy 0 by
construction (each row is differenced against its own arm's alpha=0 row on the same init,
§13 finding 1). The curve is linearly interpolated and evaluated at targets every rule can
reach; the rule that keeps more pLDDT at the same efficacy wins the comparison §41 asks for.

Four things the reader has to know:

  - Efficacy is per-arm steering-attributable and DIRECTION-SIGNED (`down` sign-flipped),
    exactly as in `plot_nu_tradeoff.per_init`. Never a raw corrected-minus-naive gap.
  - Foldability is the ABSOLUTE pLDDT/pTM of the steered output, never a filter; degenerate
    rows leave only through the shared gate (§13 finding 4), and the script prints gated and
    ungated (§13 finding 6).
  - Intervals are a COHERENT bootstrap over the held-out init proteins -- one resample of
    the (direction, init) ids applied to all three rules at once -- so a rule-minus-rule
    difference is paired on proteins.
  - INTERPOLATION BETWEEN THREE POINTS IS A MODEL. With alphas 0/1/5 the segment that
    carries almost every target is 1->5, so a target in it is a linear read of a curve we
    know is not linear in alpha. The script prints each rule's three raw points next to
    every interpolated value so the reader can see what was interpolated through, and it
    refuses a target above a rule's reach rather than extrapolating.

Single-seed pLDDT margins under ~3 points are directions, not findings (between-run
SD = 2.31, §62).

Usage:
  python scripts/adhoc_s3_matched_efficacy.py --runs-root <...> [--metric plddt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402

BETWEEN_RUN_SD = 2.31  # §62

HOSTS = {
    "8m": ("esm8m_1b_stream_d24_steer", {
        "parent":  "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b",
        "sharedt": "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b_sharedt",
        "random":  "steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n20_8m1b_prior1b",
    }),
    "650m": ("esm650m_1b_stream_d24_steer", {
        "parent":  "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b",
        "sharedt": "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b_sharedt",
        "random":  "steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n20_650m1b",
    }),
}
ALPHAS = (0.0, 1.0, 5.0)


def load(run: Path, gated: bool, corrected: bool) -> pd.DataFrame | None:
    """Rows of one run with folding joined, gate applied (or not), one arm kept."""
    main = run / "expB_diffmean_gravy.csv"
    fold = run / "fold_confidence.csv"
    if not main.exists() or not fold.exists():
        return None
    d = pd.read_csv(main)
    f = pd.read_csv(fold)[["sample_id", "plddt", "ptm", "direction"]]
    d = (d.drop(columns=[c for c in ("plddt", "ptm", "direction") if c in d])
          .merge(f, on="sample_id", how="inner"))
    d = d[d["plddt"].notna()]
    if gated:
        d = d[~d.apply(is_degenerate_row, axis=1)]
    return d[d["corrected"] == corrected]


def per_init(d: pd.DataFrame, metric: str) -> pd.DataFrame:
    """index (direction:init) x columns eff_a / met_a for each alpha a."""
    out = {}
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        by = {a: s[s["alpha"] == a].set_index("init_sequence_id") for a in ALPHAS}
        base = by[0.0]
        for init in base.index:
            row = {}
            ok = True
            for a in ALPHAS:
                if init not in by[a].index:
                    ok = False
                    break
                row[f"eff_{a}"] = sign * (by[a].loc[init, "delta_gravy"]
                                          - base.loc[init, "delta_gravy"])
                row[f"met_{a}"] = by[a].loc[init, metric]
            if ok:
                out[f"{direction}:{init}"] = row
    return pd.DataFrame.from_dict(out, orient="index")


def curve(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean (efficacy, metric) at each alpha, sorted by efficacy."""
    eff = np.nanmean(block[:, 0::2], axis=0)
    met = np.nanmean(block[:, 1::2], axis=0)
    o = np.argsort(eff)
    return eff[o], met[o]


def at_target(eff: np.ndarray, met: np.ndarray, target: float) -> float:
    """Metric at `target` efficacy by linear interpolation; nan above the rule's reach."""
    if target > eff[-1] + 1e-12:
        return float("nan")
    return float(np.interp(target, eff, met))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.runs_root)
    rng = np.random.default_rng(args.seed)
    summary: dict = {}

    for host, (fam, runs) in HOSTS.items():
        for corrected in (True, False):
            arm = "corrected" if corrected else "naive"
            for gated in (True, False):
                tag = "gated" if gated else "ungated"
                frames = {}
                for label, name in runs.items():
                    d = load(root / fam / name, gated, corrected)
                    if d is None:
                        print(f"[{host}] MISSING {label}: {name}")
                        continue
                    p = per_init(d, args.metric)
                    if len(p):
                        frames[label] = p
                if len(frames) < 2:
                    continue

                shared = None
                for p in frames.values():
                    shared = p.index if shared is None else shared.intersection(p.index)
                shared = np.array(sorted(shared))
                blocks = {n: frames[n].loc[shared].to_numpy(float) for n in frames}

                print(f"\n{'=' * 86}")
                print(f"==== {host} / {arm} / {tag} / {args.metric}  "
                      f"(n={len(shared)} paired init x direction)")
                print(f"{'=' * 86}")
                print(f"{'rule':>9}  " + "  ".join(
                    f"a={a:g}: eff/{args.metric[:3]}" for a in ALPHAS))
                curves = {}
                for n, b in blocks.items():
                    e, m = curve(b)
                    curves[n] = (e, m)
                    raw = "  ".join(
                        f"{np.nanmean(b[:, 2 * i]):+.3f}/{np.nanmean(b[:, 2 * i + 1]):6.2f}"
                        for i in range(len(ALPHAS)))
                    print(f"{n:>9}  {raw}")
                    if not np.all(np.diff(e) >= 0) or list(np.argsort(
                            [np.nanmean(b[:, 2 * i]) for i in range(len(ALPHAS))])) != [0, 1, 2]:
                        print(f"{'':>9}  NOTE: efficacy is not monotone in alpha for "
                              f"{n}; the curve is sorted by efficacy, not by alpha.")

                reach = {n: c[0][-1] for n, c in curves.items()}
                tmax = min(reach.values())
                # 0.999 on the top target, not 1.0: rounding the product can push it a
                # hair above the reach it was taken from, which reads as "out of reach".
                targets = [round(f * tmax, 4) for f in (0.5, 0.75, 0.999)]
                print(f"\n  reach (max attributable efficacy): "
                      + ", ".join(f"{n} {v:+.3f}" for n, v in reach.items())
                      + f"  ->  targets at {targets}")

                # coherent bootstrap: one resample of inits for all rules at once
                draws = {n: [] for n in curves}
                for _ in range(args.boot):
                    idx = rng.integers(0, len(shared), len(shared))
                    for n, b in blocks.items():
                        e, m = curve(b[idx])
                        draws[n].append([at_target(e, m, t) for t in targets])
                draws = {n: np.array(v) for n, v in draws.items()}

                print(f"\n{'target':>8} {'rule':>9} {args.metric:>8} "
                      f"{'[95% CI]':>18} {'vs parent':>9} {'[95% CI]':>18} "
                      f"{'vs random':>9} {'[95% CI]':>18}")
                for j, t in enumerate(targets):
                    for n in curves:
                        v = at_target(*curves[n], t)
                        col = draws[n][:, j]
                        lo, hi = np.nanpercentile(col, [2.5, 97.5])
                        cells = []
                        for base in ("parent", "random"):
                            if base not in draws or base == n:
                                cells.append(f"{'-':>9} {'-':>18}")
                                continue
                            dd = col - draws[base][:, j]
                            dlo, dhi = np.nanpercentile(dd, [2.5, 97.5])
                            cells.append(f"{np.nanmean(dd):>+9.2f} "
                                         f"[{dlo:+7.2f},{dhi:+7.2f}]")
                            summary[f"{host}/{arm}/{tag}/t{t}/{n}-{base}"] = {
                                "delta": float(np.nanmean(dd)),
                                "ci": [float(dlo), float(dhi)], "n": int(len(shared))}
                        print(f"{t:>8.3f} {n:>9} {v:>8.2f} [{lo:>7.2f},{hi:>7.2f}] "
                              + " ".join(cells))
                    print()
                print(f"  reminder: between-run SD is {BETWEEN_RUN_SD} pLDDT (§62); a "
                      f"single-seed margin under ~3 is a direction.")
                print("  reminder: targets at or near the top one are read off the 1->5 "
                      "segment, which is a linear model of a curve that is not linear.")

    if args.out:
        o = Path(args.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "s3_matched_efficacy.json").write_text(json.dumps(summary, indent=2))
        print(f"\n[S3-ME] wrote {o}/s3_matched_efficacy.json")


if __name__ == "__main__":
    main()
