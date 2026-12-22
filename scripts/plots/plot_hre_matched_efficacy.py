#!/usr/bin/env python
"""Which site-selection rule folds best at the SAME property change, with intervals.

`plot_huang_regime.py` draws the four rules as curves over the 9-cell budget grid and
leaves the matched-efficacy reading to the eye. That reading is a comparison ACROSS
cells -- rule A at R8xT4 against rule B at R4xT8 -- so it has no paired test in it, and
eyeballing it already produced one wrong headline in this project: off-manifold's margin
looked like +4 to +7 pLDDT when measured against relatedness and composite, and is ~+1
against uniform random, because those two sit BELOW random rather than off-manifold
sitting far above it.

What this script adds is the interval. For each (rule, arm) it builds the Pareto frontier
over the grid -- the best clean-row foldability reachable at or above a given property
change -- and evaluates it at four preregistered targets. Uncertainty comes from a
bootstrap over the held-out starting proteins, resampled COHERENTLY: one resample of the
init ids is applied to every rule, every cell and both arms at once, so a rule-minus-random
difference is paired on the proteins and the protein-to-protein variance cancels out of it
instead of being counted twice.

Three things the frontier does that the reader must know:
  - It is a MAX over ~18 noisy cell means, so every absolute level is biased UPWARD.
    Differences between rules are the defensible output; absolute pLDDT is not.
  - A target above a rule's reach yields nothing, and the row says so rather than
    silently comparing a shorter frontier.
  - Cells whose composition distance clears the gate's cut still enter. pLDDT rewards
    compositionally skewed output, so the highest-efficacy cells can score HIGH while
    being junk (CLAUDE.md finding 3). `--max-comp` drops them and the figure reports
    both, because dropping them is a selection on an outcome.

Efficacy is per-arm steering-attributable (each row differenced against its own arm's
alpha=0 on the same init, CLAUDE.md finding 1), never a raw corrected-minus-naive gap.
Degenerate rows are excluded by the shared gate, never a local copy.

Usage:
    python scripts/plots/plot_hre_matched_efficacy.py
    python scripts/plots/plot_hre_matched_efficacy.py --metric ptm --out docs/figures/x.png
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.eval.steering_properties import is_degenerate_row

STEER_ROOT = Path("runs/uniref50_500m_4096_d24_steering")
CELLS = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
#: Run-dir suffix for hosts whose cells are name-tagged so RunLogger cannot key two
#: hosts' metrics onto the same leaf. Empty for the 8M grid these defaults describe;
#: set by --name-tag, exactly as in plot_huang_regime.py.
NAME_TAG = ""
#: `random` must stay first: it is the regression's reference level, so every
#: coefficient is a rule-minus-random margin. The rest are ordered along the lambda
#: axis of `--mask-selection composite` (lambda=0 IS relatedness, lambda->inf IS
#: off_manifold), which is what §39 sweeps.
RULES = [
    ("random", "uniform random", style.MUTED, "D"),
    ("relatedness", "relatedness ($\\lambda$=0)", style.ORANGE_MID, "o"),
    ("composite", "composite $\\lambda$=1", style.PURPLE_LIGHT, "^"),
    ("composite_lam3", "composite $\\lambda$=3", style.PURPLE_MID, "v"),
    ("composite_lam10", "composite $\\lambda$=10", style.ORANGE_DARK, "<"),
    ("off_manifold", "off-manifold ($\\lambda\\to\\infty$)", style.PURPLE_DARK, "s"),
]
#: Where each rule sits on that axis, for the lambda-axis figure. inf is drawn at the
#: right edge as a boundary, never interpolated to.
RULE_LAMBDA = {"relatedness": 0.0, "composite": 1.0, "composite_lam3": 3.0,
               "composite_lam10": 10.0, "off_manifold": float("inf")}
#: Preregistered before the intervals were computed: the same four levels
#: plot_matched_efficacy.py already uses, so this figure cannot be accused of having
#: picked the targets where the answer looked best.
TARGETS = [0.25, 0.50, 0.75, 1.00]
ARMS = {"naive": False, "corrected": True}


def truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes")


#: The steered property. `leaf` is the run-dir prefix run_steering.py builds
#: (`steering_diffmean_<leaf>_...`), which is "hydro" for gravy and the property's own
#: name otherwise; `col` is the generation CSV's per-row column. Set by --property.
PROPS = {"gravy": ("hydro", "gravy"), "charge": ("charge", "charge"),
         "instability": ("instability", "instability")}
#: How the steered property is named in the figure. Three properties now share this
#: layout and the panels are otherwise indistinguishable, so the property goes IN the
#: PNG -- the figure states what is plotted (CLAUDE.md).
PROP_LABEL = {"gravy": "hydrophobicity (ΔGRAVY)",
              "charge": "net charge per residue (Δcharge)",
              "instability": "instability (ΔGuruprasad index)"}
PROP = "gravy"


def hre_dir(rule: str, k: int, t: int) -> Path:
    """Cell directory for a rule. A `_lamN` suffix on the rule name is a composite
    lambda cell, whose leaf carries the same tag `submit_huang_regime.sh` derives."""
    base, _, lam = rule.partition("_lam")
    suffix = f"_lam{lam}" if lam else ""
    leaf, _ = PROPS[PROP]
    return (STEER_ROOT /
            f"steering_diffmean_{leaf}_hre_{base}_{PROP}_r{k}_t{t}_n20{suffix}"
            f"{NAME_TAG}")


def load_cell(run_dir: Path, metric: str) -> List[dict]:
    """Generation rows joined to the fold sidecar, with `_y` the chosen outcome.

    `metric="coverage"` reads the generation row's own `sites_coverage` (the fraction of
    DISTINCT residues the loop ended up editing) instead of a fold column, so the same
    matched-efficacy machinery answers "how many residues did it have to touch" as well
    as "how well did it fold". That is a legitimate outcome at FIXED (R, T): the budget
    is held constant and coverage is what the rule spends it on. It is only when cells
    are MATCHED on coverage that it becomes a post-treatment matching variable, which is
    the mistake `plot_huang_regime`'s docstring refuses.
    """
    gen = run_dir / f"expB_diffmean_{PROPS[PROP][1]}.csv"
    if not gen.exists():
        return []
    rows = list(csv.DictReader(gen.open()))
    if metric == "coverage":
        for r in rows:
            r["_y"] = r.get("sites_coverage", "")
        return rows
    fold = run_dir / "fold_confidence.csv"
    conf: Dict[str, dict] = {}
    if fold.exists():
        conf = {r["sample_id"]: r for r in csv.DictReader(fold.open())}
    for r in rows:
        c = conf.get(r["sample_id"], {})
        r["_y"] = c.get(metric, "")
    return rows


def load(metric: str, alphas: Tuple[float, ...]
         ) -> Tuple[dict, dict, set]:
    """{rule: {cell: {arm: {init: {up, down, y}}}}}, mean composition, and the init ids."""
    data: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    comp: Dict[Tuple[str, Tuple[int, int], bool], List[float]] = defaultdict(list)
    inits: set = set()
    for rule, _, _, _ in RULES:
        for (k, t) in CELLS:
            rows = load_cell(hre_dir(rule, k, t), metric)
            if not rows:
                continue
            base = {(r["init_sequence_id"], r["direction"], truthy(r["corrected"])):
                    float(r[DELTA_COL])
                    for r in rows if float(r["alpha"]) == 0.0}
            for r in rows:
                a = float(r["alpha"])
                if a not in alphas:
                    continue
                arm = truthy(r["corrected"])
                key = (r["init_sequence_id"], r["direction"], arm)
                if key not in base:
                    continue
                i = r["init_sequence_id"]
                inits.add(i)
                slot = data[rule][(k, t, a)][arm].setdefault(
                    i, {"up": [], "down": [], "y": []})
                slot[r["direction"]].append(float(r[DELTA_COL]) - base[key])
                # The gate applies to the FOLD metric only. Efficacy is a property
                # measurement and is defined on every row; dropping degenerate rows
                # from it would make the x-axis a function of the gate too, and the
                # gate's rejection rate differs by rule.
                if r["_y"] and not is_degenerate_row(r):
                    slot["y"].append(float(r["_y"]))
                if r.get("composition_distance") and not is_degenerate_row(r):
                    comp[(rule, (k, t), arm)].append(float(r["composition_distance"]))
    return (data, {k: statistics.mean(v) for k, v in comp.items() if v}, inits)


def cell_point(d: dict, sample: List[str]) -> Optional[Tuple[float, float]]:
    """(efficacy, fold metric) for one cell+arm over a bootstrap sample of inits."""
    up, dn, y = [], [], []
    for i in sample:
        s = d.get(i)
        if s:
            up += s["up"]; dn += s["down"]; y += s["y"]
    if not up or not dn or not y:
        return None
    return statistics.mean(up) - statistics.mean(dn), statistics.mean(y)


def frontier_at(points: List[Tuple[float, float, Optional[float]]],
                target: float) -> Optional[float]:
    """Best fold metric among cells reaching AT LEAST `target` property change."""
    ok = [p[1] for p in points if p[0] >= target]
    return max(ok) if ok else None


def regression(per_rule: Dict[str, List[Tuple[float, float, Optional[float]]]],
               rules: List[str],
               with_comp: bool = False) -> Optional[Dict[str, float]]:
    """Rule offsets at matched efficacy, from OLS of y on efficacy + rule dummies.

    The frontier estimator throws away every cell but the best one and is a MAX, so it
    is both low-power and biased toward whichever rule owns the most extreme cell --
    which on this grid is the compositionally-broken one, where pLDDT is inflated
    (CLAUDE.md finding 3). This uses all ~18 cells per rule and asks the matched-efficacy
    question directly: holding the property change fixed, how much does the rule shift
    foldability? `random` is the reference level, so each coefficient IS the
    rule-minus-random margin.

    The common-slope assumption is the price. It is defensible here only because the
    cells span the same efficacy range for every rule; it would not be if one rule's
    cells sat entirely at one end. Checked by eye on the curves: they overlap over
    roughly 0.1-1.2 dGRAVY.

    `with_comp` adds the cell's mean composition distance as a second covariate, which
    is what §39's decision rule requires: pLDDT rewards compositionally skewed output
    (CLAUDE.md finding 3), and ~30% of off-manifold's margin was composition. Cells with
    no composition mean are dropped from that fit only, so the two fits can differ in n.
    """
    import numpy as np
    base = 2 if with_comp else 1  # columns before the rule dummies
    xs, ys = [], []
    for ri, rule in enumerate(rules):
        for p in per_rule.get(rule, []):
            e, y, c = p[0], p[1], (p[2] if len(p) > 2 else None)
            if with_comp and c is None:
                continue
            row = ([1.0, e] + ([float(c)] if with_comp else [])
                   + [1.0 if j == ri else 0.0 for j in range(1, len(rules))])
            xs.append(row); ys.append(y)
    if len(xs) < len(rules) + base + 1:
        return None
    X = np.asarray(xs); Y = np.asarray(ys)
    try:
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return {rule: float(beta[base + j]) for j, rule in enumerate(rules[1:], start=1)}


def ci(xs: List[float]) -> Tuple[float, float, float]:
    """Bootstrap median and 95% percentile interval."""
    xs = sorted(xs)
    n = len(xs)
    return (statistics.median(xs), xs[int(0.025 * n)], xs[int(0.975 * n) - 1])


def bootstrap(data: dict, comp: dict, inits: List[str],
              n_boot: int, seed: int, arm_rule: Optional[str] = None) -> dict:
    """Coherent bootstrap over the starting proteins -> frontier and regression draws.

    One resample of the init ids is applied to every rule, cell and arm at once, which
    is what makes a rule-minus-rule difference PAIRED on the proteins. `reg_s`/`reg_cs`
    keep each resample's offsets whole (a dict per draw) so such a contrast can be
    differenced within the draw instead of across two marginal intervals.

    Lives here, not in each figure script, because the lambda-axis figure asks the same
    question as the forest plot and must not re-derive the estimator.
    """
    rng = random.Random(seed)
    samples = [[rng.choice(inits) for _ in inits] for _ in range(n_boot)]

    # boot[arm][rule][target] = list of frontier values; diff[...] = minus random's
    boot: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    diff: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    reg: dict = defaultdict(lambda: defaultdict(list))
    reg_c: dict = defaultdict(lambda: defaultdict(list))
    reg_s: dict = defaultdict(list)
    reg_cs: dict = defaultdict(list)
    #: The CORRECTION at matched efficacy, inside one selection rule: the same OLS with
    #: the arm as the dummy instead of the rule, so `naive` is the reference level and
    #: the coefficient IS corrected-minus-naive at a held-fixed property change. This is
    #: the contrast for the method-is-the-correction-alone reading (the audit's branch b),
    #: and it is NOT what the rule table above reports. `arm_front` is the same question
    #: on the frontier estimator, for the targets the cells can reach.
    arm_reg: List[float] = []
    arm_reg_c: List[float] = []
    arm_front: dict = defaultdict(list)
    #: Only rules with cells on disk enter the regression. A rule with no cells
    #: contributes no rows, so lstsq returns exactly 0 for its dummy and the table
    #: printed "+0.00 [+0.00, +0.00]" -- an absent condition rendered as a measured null,
    #: which is the §37 failure mode (a missing cell read as data) in a second place.
    rule_names = [r for r, _, _, _ in RULES if data.get(r)]
    absent = [r for r, _, _, _ in RULES if not data.get(r)]
    if absent:
        print(f"  note: no cells on disk for {', '.join(absent)} "
              f"-- omitted from the table, not reported as zero")
    for sample in samples:
        arm_pts: Dict[str, dict] = {}
        for arm_name, flag in ARMS.items():
            per_rule = {}
            for rule, _, _, _ in RULES:
                pts = []
                for (k, t, _a), d in data[rule].items():
                    if flag not in d:
                        continue
                    p = cell_point(d[flag], sample)
                    if p:
                        pts.append((p[0], p[1], comp.get((rule, (k, t), flag))))
                per_rule[rule] = pts
            arm_pts[arm_name] = per_rule
            co = regression(per_rule, rule_names)
            co_c = regression(per_rule, rule_names, with_comp=True)
            if co_c:
                reg_cs[arm_name].append(co_c)
                for rule, v in co_c.items():
                    reg_c[arm_name][rule].append(v)
            if co:
                reg_s[arm_name].append(co)
                for rule, v in co.items():
                    reg[arm_name][rule].append(v)
            for target in TARGETS:
                base = frontier_at(per_rule["random"], target)
                for rule, _, _, _ in RULES:
                    v = frontier_at(per_rule[rule], target)
                    if v is not None:
                        boot[arm_name][rule][target].append(v)
                        if base is not None and rule != "random":
                            diff[arm_name][rule][target].append(v - base)
        if arm_rule is not None:
            # `naive` first: it is the reference level, so the coefficient is the
            # correction's own offset. Both arms' cells are the SAME (R, T, alpha)
            # points of one rule, so the common-slope assumption is on firmer ground
            # here than in the rule table, where the rules own different cells.
            pr = {a: arm_pts[a].get(arm_rule, []) for a in ("naive", "corrected")}
            co = regression(pr, ["naive", "corrected"])
            if co:
                arm_reg.append(co["corrected"])
            co_c = regression(pr, ["naive", "corrected"], with_comp=True)
            if co_c:
                arm_reg_c.append(co_c["corrected"])
            for target in TARGETS:
                b = frontier_at(pr["naive"], target)
                v = frontier_at(pr["corrected"], target)
                if b is not None and v is not None:
                    arm_front[target].append(v - b)
    return {"boot": boot, "diff": diff, "reg": reg, "reg_c": reg_c,
            "reg_s": reg_s, "reg_cs": reg_cs,
            "arm_reg": arm_reg, "arm_reg_c": arm_reg_c, "arm_front": arm_front}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt",
                    choices=["plddt", "ptm", "coverage"])
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--max-comp", type=float, default=None,
                    help="drop cells whose mean composition distance exceeds this "
                         "(pp). Dropping is a selection on an outcome, so the default "
                         "keeps everything and the caption must say which was used.")
    ap.add_argument("--property", default="gravy", choices=sorted(PROPS),
                    help="which steered property's cells to read (default gravy). "
                         "The run-dir prefix and the delta column both follow from it.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steer-root", default=None,
                    help="the host's steering tree (default: the 8M/500M one). With "
                         "--name-tag and --cells, draws the same plane for another host.")
    ap.add_argument("--name-tag", default="", help="run-dir suffix, e.g. _650m")
    ap.add_argument("--cells", default=None,
                    help="comma-separated RxT subset, e.g. 4x8,8x4,16x2, for a host "
                         "where only part of the grid was generated")
    ap.add_argument("--arm-contrast", default=None,
                    help="also print the CORRECTION at matched efficacy inside this "
                         "selection rule (e.g. `random`): corrected minus naive with "
                         "the arm as the dummy and efficacy as the covariate. This is "
                         "the contrast for a method defined as the correction alone; "
                         "the rule table answers a different question.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global STEER_ROOT, NAME_TAG
    if args.steer_root:
        STEER_ROOT = Path(args.steer_root)
    NAME_TAG = args.name_tag
    if args.cells:
        cs = [tuple(int(v) for v in c.strip().lower().split("x"))
              for c in args.cells.split(",")]
        if any(len(c) != 2 for c in cs):
            raise SystemExit(f"--cells wants RxT pairs, got: {args.cells}")
        CELLS[:] = cs
    global PROP, DELTA_COL
    PROP = args.property
    DELTA_COL = f"delta_{PROPS[PROP][1]}"

    alphas = tuple(float(a) for a in args.alphas.split(","))
    data, comp, inits = load(args.metric, alphas)
    inits = sorted(inits)
    if not inits:
        raise SystemExit("no rows loaded")

    dropped = []
    if args.max_comp is not None:
        for rule, _, _, _ in RULES:
            for (k, t, a) in list(data[rule]):
                for arm in (False, True):
                    c = comp.get((rule, (k, t), arm))
                    if c is not None and c > args.max_comp:
                        data[rule][(k, t, a)].pop(arm, None)
                        dropped.append((rule, f"R{k}xT{t}", "corrected" if arm else "naive", c))

    ylab = {"plddt": "pLDDT", "ptm": "pTM",
            "coverage": "site coverage"}[args.metric]
    print(f"{len(inits)} starting proteins; alphas {alphas}; metric {ylab}; "
          f"{args.n_boot} bootstrap resamples")
    if dropped:
        print(f"dropped {len(dropped)} (rule, cell, arm) over --max-comp={args.max_comp}:")
        for d in dropped:
            print(f"   {d[0]:>13} {d[1]:>7} {d[2]:>9}  comp={d[3]:.1f}pp")

    if args.arm_contrast and not data.get(args.arm_contrast):
        raise SystemExit(f"--arm-contrast {args.arm_contrast}: no cells on disk for "
                         f"that rule (have: {', '.join(sorted(data)) or 'none'})")
    b = bootstrap(data, comp, inits, args.n_boot, args.seed,
                  arm_rule=args.arm_contrast)
    boot, diff = b["boot"], b["diff"]
    reg, reg_c, reg_s, reg_cs = b["reg"], b["reg_c"], b["reg_s"], b["reg_cs"]

    if args.arm_contrast:
        print(f"\n===== the CORRECTION at matched efficacy, inside "
              f"`{args.arm_contrast}` site selection =====")
        print(f"  corrected minus naive, OLS of {ylab} on efficacy + arm dummy, "
              f"paired per resample")
        for tag, xs in (("raw", b["arm_reg"]), ("+comp", b["arm_reg_c"])):
            if xs:
                m, lo, hi = ci(xs)
                star = "*" if (lo > 0) == (hi > 0) else " "
                print(f"    {tag:>6} {m:+8.2f}   [{lo:+.2f}, {hi:+.2f}] {star}")
            else:
                print(f"    {tag:>6}      n/a (the fit never had enough points)")
        print(f"  frontier estimator, same contrast, per preregistered target:")
        for target in TARGETS:
            xs = b["arm_front"].get(target)
            if xs:
                m, lo, hi = ci(xs)
                star = "*" if (lo > 0) == (hi > 0) else " "
                # The COUNT, not a rounded percentage: a target both arms reach in a
                # handful of resamples printed "0% of resamples" next to a tight
                # interval built from those same few draws, which reads as a strong
                # result from no data. Anything under ~100 draws is not an interval.
                print(f"    {target:>6.2f} {m:+8.2f}   [{lo:+.2f}, {hi:+.2f}] {star}"
                      f"   ({len(xs)}/{args.n_boot} resamples reached it"
                      f"{'' if len(xs) >= 100 else ' -- TOO FEW, not an interval'})")
            else:
                print(f"    {target:>6.2f}      out of reach for at least one arm")

    for arm_name in ARMS:
        print(f"\n===== {arm_name} arm =====")
        print(f"{'target':>7} {'rule':>20} {'reach%':>7} {ylab:>8} "
              f"{'vs random':>10} {'95% CI':>18} {'':>6}")
        for target in TARGETS:
            for rule, label, _, _ in RULES:
                vals = boot[arm_name][rule][target]
                reach = 100.0 * len(vals) / args.n_boot
                if not vals:
                    print(f"{target:>7.2f} {label:>20} {reach:6.0f}% "
                          f"{'out of reach':>8}")
                    continue
                med, lo, hi = ci(vals)
                tail = ""
                if rule != "random" and diff[arm_name][rule][target]:
                    dm, dlo, dhi = ci(diff[arm_name][rule][target])
                    sig = "*" if (dlo > 0 or dhi < 0) else ""
                    tail = (f"{dm:+10.2f} {f'[{dlo:+.2f}, {dhi:+.2f}]':>18} {sig:>6}")
                print(f"{target:>7.2f} {label:>20} {reach:6.0f}% {med:8.2f} {tail}")
        print(f"\n  regression (all cells, random = reference): "
              f"{ylab} offset at matched efficacy")
        print(f"  {'rule':>28} {'raw':>8} {'95% CI':>18}   "
              f"{'+comp':>8} {'95% CI':>18}")
        for rule, label, _, _ in RULES[1:]:
            vals = reg[arm_name][rule]
            if not vals:
                continue
            dm, lo, hi = ci(vals)
            sig = "*" if (lo > 0 or hi < 0) else ""
            tail = ""
            if reg_c[arm_name][rule]:
                cm, clo, chi = ci(reg_c[arm_name][rule])
                csig = "*" if (clo > 0 or chi < 0) else ""
                tail = (f"   {cm:+8.2f} {f'[{clo:+.2f}, {chi:+.2f}]':>18} {csig:>3}")
            print(f"  {label:>28} {dm:+8.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>18} {sig:>3}"
                  f"{tail}")

        # §39's decision rule is against PURE OFF-MANIFOLD, not random, with the
        # bootstrap CI on the paired difference excluding zero after composition
        # enters as a covariate, AND the sign replicating in the naive arm. Each
        # resample's offsets are differenced within that resample, so the init-to-init
        # variance cancels instead of being counted twice.
        print(f"\n  §39 contrast: rule minus pure off-manifold "
              f"(paired per resample; '+comp' is the preregistered test)")
        for rule, label, _, _ in RULES[1:]:
            if rule == "off_manifold":
                continue
            cols = []
            for tag, per_sample in (("raw", reg_s[arm_name]), ("+comp", reg_cs[arm_name])):
                d = [s[rule] - s["off_manifold"] for s in per_sample
                     if rule in s and "off_manifold" in s]
                if not d:
                    cols.append(f"{tag:>6} {'n/a':>8}")
                    continue
                dm, lo, hi = ci(d)
                sig = "*" if (lo > 0 or hi < 0) else ""
                cols.append(f"{tag:>6} {dm:+8.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>18} {sig:>3}")
            print(f"  {label:>28}  " + "   ".join(cols))

    # ---- figure: one row per target, rules as points with CI bars, random at zero
    style.apply_style()
    plt.rcParams.update({"font.size": 7.5})
    arms_order = ["naive", "corrected"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), facecolor=style.SURFACE,
                             sharey=True, sharex=True)
    rules_plot = [r for r in RULES if r[0] != "random"]
    # The REGRESSION offset is what the figure plots, not the per-target frontier. The
    # frontier is a max over ~18 noisy cell means: it has little power at n=20 inits and
    # it is drawn to whichever rule owns the most extreme cell, which on this grid is the
    # compositionally-broken one where pLDDT is inflated. The regression uses every cell,
    # survives dropping those cells, and is the only estimator here whose interval
    # excludes zero. The per-target frontier stays in the printed table as a diagnostic.
    for ax, arm_name in zip(axes, arms_order):
        ax.set_facecolor(style.SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.axvline(0.0, color=style.BASELINE, lw=1.0, ls="--", zorder=1)
        yticks, ylabels = [], []
        for ri, (rule, label, col, marker) in enumerate(rules_plot):
            vals = reg[arm_name][rule]
            if not vals:
                continue
            dm, lo, hi = ci(vals)
            ax.plot([lo, hi], [ri, ri], color=col, lw=2.0, solid_capstyle="round",
                    zorder=3, alpha=0.9)
            ax.scatter([dm], [ri], s=40, color=col, marker=marker, zorder=4,
                       edgecolors=style.SURFACE, linewidths=0.9)
            # The value past the RIGHT END of its own interval, not above the marker:
            # adjacent rows (relatedness and composite λ=1 are one apart) put a label
            # straight through the bar above it. Anchoring to `hi` cannot collide
            # vertically with anything, whatever rows are present on a given property.
            ax.annotate(f"{dm:+.2f}", (hi, ri), textcoords="offset points",
                        xytext=(4, 0), ha="left", va="center", color=col,
                        fontsize=6.5, fontweight="bold")
            yticks.append(ri); ylabels.append(label)
        ax.set_yticks(yticks); ax.set_yticklabels(ylabels)
        ax.tick_params(colors=style.MUTED, labelsize=7)
        ax.set_title(arm_name, color=style.SECONDARY, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].margins(y=0.35, x=0.12)   # room for the value labels past the bar ends
    # No legend: the y-tick labels already name every row, so a legend would repeat
    # them and (at this figure size) land on the intervals it is explaining.
    fig.suptitle(f"Site rules at matched efficacy · {PROP_LABEL[args.property]}\n"
                 f"9-cell R×T budget grid, α∈{{"
                 f"{', '.join(f'{a:g}' for a in alphas)}}}",
                 color=style.INK, fontsize=8.0, y=0.995, va="top")
    fig.supxlabel(f"{ylab} vs uniform random at matched efficacy"
                  "   ($\\leftarrow$ worse $\\cdot$ better $\\rightarrow$)",
                  color=style.SECONDARY, fontsize=7.5)
    out = Path(args.out or f"docs/figures/hre_matched_efficacy_{args.metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
