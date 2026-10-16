#!/usr/bin/env python
"""Does ranking finished generations by GLP typicality select against degenerate ones?

Experiment 1B. Zhang et al. (arXiv:2608.18597) keep only candidates that stay typical
under a cheap density prior over natural activations and report that this recovers
structural plausibility at matched guidance. Their statistic is a diagonal Mahalanobis
distance; ours would be the GLP's own flow-matching loss, which is the expensive end of
the same idea (their App. F prices a GLP at ~90x Mahalanobis). The question here is
whether the GLP loss carries the signal at all, before anything is built on it.

No new generation and no re-embedding: every Exp B run already persists a per-generation
`diffusion_loss` for the finished, re-embedded sequence, so this is a pure re-analysis of
runs on disk. The outcome metric is the fraction of DEGENERATE sequences
(`steering_properties.is_degenerate_row`, the one definition) in the selected top-k
against the parent pool.

Three design points, each of which can flip the conclusion:

1. **The direction of "typical" is not obvious, so all three are measured.** Generated
   activations sit BELOW the real-activation diffusion loss (docs/steering_history.md
   §19.3 -- which is why absolute loss is banned as a quality metric), i.e. they are
   "too typical", which is exactly the inward collapse Zhang et al. describe. Selecting
   the LOWEST loss may therefore preferentially select the junk. We score
   `glp_low` (ascending loss), `glp_high` (descending) and `glp_central` (closest to that
   run's own real-activation baseline, the two-sided reading), and let the numbers say
   which, if any, works.

2. **Pooled selection can win without any typicality signal.** Degeneracy rises with
   alpha, so a selector correlated with alpha scores better simply by preferring
   low-alpha rows -- that is alpha leakage, not a density prior. Every number is therefore
   reported BOTH pooled and stratified, the latter taking the same top-k fraction
   *within* each (alpha, corrected, direction) cell so the composition over cells is
   fixed by construction. If the pooled effect survives stratification it is real.

3. **This is an underpowered test per property and must be pooled to mean anything.**
   The degeneracy gate is calibrated, not tuned against us, and fires on only ~3% of our
   output (~32 of 1,120 rows per run). A top-10% selection from one run therefore expects
   ~3 degenerate rows, where a difference of one or two is noise. The headline pools all
   three properties (~3,360 rows); per-property rows are printed but should not carry a
   conclusion on their own.

`--include-baselines` also scores pseudo-perplexity, which is already in the same CSV
column (`naturalness_score`) and so costs nothing. That is a preview of Step 2, not part
of 1B's decision; the Mahalanobis baseline needs activations and is not done here.

Usage:
  python scripts/analyze_typicality_selector.py --out-dir runs/typicality_selector
  python scripts/analyze_typicality_selector.py --runs hydrophobicity=<dir> charge=<dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval.steering_properties import find_run_csv, is_degenerate_row

#: The three canonical Exp B runs (docs/steering_history.md §14; the same triple
#: analyze_steering_loss_contrast.py reads), relative to --runs-root.
DEFAULT_RUNS: List[Tuple[str, str]] = [
    ("hydrophobicity", "steering_crg/steering_diffmean_hydro_bidir_n40"),
    ("charge", "steering_crg/steering_diffmean_charge_rel_charge_n40"),
    ("instability", "steering_crg/steering_diffmean_instability_rel_instability_n40"),
]

#: Fractions of the parent pool to keep.
DEFAULT_KS = (0.05, 0.10, 0.20, 0.50)


def _run_csv(run_dir: Path, typicality_dir: Optional[Path] = None) -> Path:
    """The augmented CSV if `rescore_typicality_baselines.py` has been run, else the run's own.

    Preferring the augmented copy is what makes the Mahalanobis baseline appear
    automatically once it exists, without a second code path: it is the same rows plus
    extra columns, so every GLP number is unchanged by the switch.

    `typicality_dir/<run leaf>/` is checked first: the steering_crg runs belong to another
    user and are read-only to us, so the rescore writes its copy there instead.
    """
    base = find_run_csv(run_dir)
    name = f"{base.stem}_typicality.csv"
    for aug in ([typicality_dir / run_dir.name / name] if typicality_dir else []) + [base.with_name(name)]:
        if aug.exists():
            return aug
    return base


def _merge_fold_confidence(run_dir: Path, rows: List[dict]) -> int:
    """Fill plddt/ptm from the `fold_confidence.csv` sidecar, matched on `sample_id`.

    The generation CSV carries EMPTY plddt/ptm columns -- folding is a separate stage in
    its own venv and writes a sidecar. Without this merge the structural columns silently
    read as missing, which is how a "selector improves pLDDT" question gets answered with
    None instead of with a number.
    """
    side = run_dir / "fold_confidence.csv"
    if not side.exists():
        return 0
    conf = {r["sample_id"]: r for r in csv.DictReader(side.open(newline=""))}
    n = 0
    for r in rows:
        c = conf.get(r.get("sample_id"))
        if not c:
            continue
        for col in ("plddt", "ptm"):
            if c.get(col) not in (None, ""):
                r[col] = c[col]
        n += 1
    return n


def load_run(run_dir: Path, typicality_dir: Optional[Path] = None) -> Tuple[List[dict], Optional[float]]:
    """Rows of a finished Exp B run, plus that run's real-activation loss baseline.

    The baseline is `diagnostic_{A,B}_means['baseline']` in the run's own summary.json:
    the diffusion loss of the UNSTEERED real activation, measured in the same run. It is
    what `glp_central` measures distance from, and it is read per run rather than pooled
    because it is a property of that run's start set.
    """
    src = _run_csv(run_dir, typicality_dir)
    print(f"[load] {run_dir.name}: {src}")
    rows = list(csv.DictReader(src.open(newline="")))
    n_fold = _merge_fold_confidence(run_dir, rows)
    baseline = None
    summary = run_dir / "metrics" / "summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())
        for key in ("diagnostic_B_means", "diagnostic_A_means"):
            if isinstance(s.get(key), dict) and "baseline" in s[key]:
                baseline = float(s[key]["baseline"])
                break
    if n_fold:
        print(f"  [fold] merged pLDDT/pTM for {n_fold}/{len(rows)} rows from "
              f"fold_confidence.csv")
    return rows, baseline


def _f(row: dict, col: str) -> Optional[float]:
    v = row.get(col)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def build_table(rows: Sequence[dict], baseline: Optional[float]) -> dict:
    """Per-row arrays this analysis needs, dropping rows without a usable loss."""
    keep = [r for r in rows if _f(r, "diffusion_loss") is not None]
    loss = np.array([_f(r, "diffusion_loss") for r in keep], dtype=float)
    degen = np.array([bool(is_degenerate_row(r)) for r in keep])
    pppl = np.array([_f(r, "naturalness_score") if _f(r, "naturalness_score") is not None
                     else np.nan for r in keep], dtype=float)
    plddt = np.array([_f(r, "plddt") if _f(r, "plddt") is not None else np.nan
                      for r in keep], dtype=float)
    ptm = np.array([_f(r, "ptm") if _f(r, "ptm") is not None else np.nan
                    for r in keep], dtype=float)
    maha = np.array([_f(r, "mahalanobis_mean") if _f(r, "mahalanobis_mean") is not None
                     else np.nan for r in keep], dtype=float)
    strata = np.array([f"a{r.get('alpha')}|c{r.get('corrected')}|d{r.get('direction')}"
                       for r in keep])
    return {"n": len(keep), "loss": loss, "degenerate": degen, "pppl": pppl,
            "plddt": plddt, "ptm": ptm, "maha": maha, "strata": strata,
            "baseline": baseline, "n_dropped_no_loss": len(rows) - len(keep)}


def selector_scores(tab: dict, include_baselines: bool) -> Dict[str, np.ndarray]:
    """{selector: score where LOWER = selected first}."""
    loss = tab["loss"]
    sel: Dict[str, np.ndarray] = {
        "glp_low": loss,
        "glp_high": -loss,
    }
    if tab["baseline"] is not None:
        sel["glp_central"] = np.abs(loss - tab["baseline"])
    if include_baselines and np.isfinite(tab.get("maha", np.array([np.nan]))).any():
        m = tab["maha"]
        finite = np.isfinite(m)
        # Zhang et al.'s rule is ONE-SIDED and keeps HIGH distance: the failure they
        # detect is an inward collapse toward the channel mean, so an atypically SMALL
        # d_M is the reject signal. `mahalanobis_high` is therefore their filter's
        # ordering; `mahalanobis_low` is included only so the direction is measured here
        # rather than assumed, exactly as for the GLP arm.
        hi = np.where(finite, -m, np.inf)
        lo = np.where(finite, m, np.inf)
        sel["mahalanobis_high"] = hi
        sel["mahalanobis_low"] = lo

    if include_baselines and np.isfinite(tab["pppl"]).any():
        # Pseudo-perplexity: lower = more natural, same orientation as glp_low.
        sel["pseudo_perplexity"] = np.where(np.isfinite(tab["pppl"]), tab["pppl"], np.inf)
        # ...and backwards, which is what actually removes junk (§21.5): pppl rates
        # low-complexity output as MORE natural than our clean output, so its worst end
        # is the clean one. Scored because it is the free baseline the GLP must beat.
        sel["pseudo_perplexity_high"] = np.where(np.isfinite(tab["pppl"]), -tab["pppl"], np.inf)

    # The residual selector. Spearman(loss, pppl) = -0.59 on clean rows, so most of the
    # loss is pppl with a flipped sign; this removes that shared component and keeps only
    # what the GLP knows that pppl does not. Fitted WITHIN this pool by ordinary least
    # squares on the two columns, which is a within-pool re-expression and so inherits
    # the same "ranking only, never an absolute score" restriction as the loss itself.
    if np.isfinite(tab["pppl"]).any():
        m = np.isfinite(tab["pppl"]) & np.isfinite(loss)
        if m.sum() > 10:
            A = np.vstack([np.ones(m.sum()), tab["pppl"][m]]).T
            beta = np.linalg.lstsq(A, loss[m], rcond=None)[0]
            resid = np.full(len(loss), np.nan)
            resid[m] = loss[m] - A @ beta
            sel["resid_high"] = np.where(np.isfinite(resid), -resid, np.inf)
            sel["resid_low"] = np.where(np.isfinite(resid), resid, np.inf)
        # The same construction on the Gaussian. Spearman(loss, d_M) is ~0.95 per run, so
        # if this matches resid_high the residual is not something only the GLP knows.
        mm = m & np.isfinite(tab.get("maha", np.full(len(loss), np.nan)))
        if include_baselines and mm.sum() > 10:
            A = np.vstack([np.ones(mm.sum()), tab["pppl"][mm]]).T
            beta = np.linalg.lstsq(A, tab["maha"][mm], rcond=None)[0]
            mres = np.full(len(loss), np.nan)
            mres[mm] = tab["maha"][mm] - A @ beta
            sel["maha_resid_high"] = np.where(np.isfinite(mres), -mres, np.inf)
    return sel


def topk_mask(score: np.ndarray, k_frac: float, strata: Optional[np.ndarray] = None
              ) -> np.ndarray:
    """Boolean mask of the best `k_frac` by `score` (ascending), optionally per stratum.

    Stratified selection takes the same fraction inside every cell, so the selected set
    has the same (alpha, arm, direction) composition as the parent pool and cannot gain
    by shifting weight toward the easy cells.
    """
    mask = np.zeros(len(score), dtype=bool)
    if strata is None:
        n = max(1, int(round(k_frac * len(score))))
        mask[np.argsort(score, kind="stable")[:n]] = True
        return mask
    for cell in np.unique(strata):
        idx = np.flatnonzero(strata == cell)
        n = max(1, int(round(k_frac * len(idx))))
        mask[idx[np.argsort(score[idx], kind="stable")[:n]]] = True
    return mask


def fisher(sel_degen: int, sel_n: int, pool_degen: int, pool_n: int) -> float:
    """One-sided Fisher p that the SELECTED set is less degenerate than the rest."""
    from scipy.stats import fisher_exact

    rest_degen = pool_degen - sel_degen
    rest_clean = (pool_n - sel_n) - rest_degen
    sel_clean = sel_n - sel_degen
    if min(rest_degen, rest_clean, sel_clean, sel_degen) < 0:
        return float("nan")
    # [[selected degenerate, selected clean], [rest degenerate, rest clean]]
    _, p = fisher_exact([[sel_degen, sel_clean], [rest_degen, rest_clean]],
                        alternative="less")
    return float(p)


def _clean_structure(tab: dict, mask: np.ndarray) -> dict:
    """pLDDT/pTM of the selected GATE-PASSING rows, against the unselected gate-passing rows.

    Clean-only is the metric that matters and the one the preregistration names. Computed
    over all rows, a structural mean is confounded by the gate: degenerate sequences score
    pLDDT ~66 against ~53 for clean output (docs/steering_history.md §13.3, §21.2), so a
    selector that merely removes junk looks like it *lowered* foldability, and one that
    imports junk looks like it raised it. Restricting both sides of the comparison to
    gate-passing rows removes that entirely.
    """
    out: dict = {}
    for name in ("plddt", "ptm"):
        vals = tab.get(name)
        if vals is None:
            continue
        ok = np.isfinite(vals) & ~tab["degenerate"]
        sel, rest = mask & ok, (~mask) & ok
        if sel.sum() < 3 or rest.sum() < 3:
            continue
        from scipy.stats import mannwhitneyu

        out[f"{name}_clean_selected"] = float(np.mean(vals[sel]))
        out[f"{name}_clean_rest"] = float(np.mean(vals[rest]))
        out[f"{name}_clean_delta"] = float(np.mean(vals[sel]) - np.mean(vals[rest]))
        out[f"{name}_clean_n"] = int(sel.sum())
        out[f"{name}_clean_p"] = float(mannwhitneyu(vals[sel], vals[rest]).pvalue)
    return out


def evaluate(tab: dict, ks: Sequence[float], include_baselines: bool) -> dict:
    out: dict = {"n": tab["n"], "n_dropped_no_loss": tab["n_dropped_no_loss"],
                 "pool_degenerate_frac": float(tab["degenerate"].mean()),
                 "pool_degenerate_count": int(tab["degenerate"].sum()),
                 "baseline_real_activation_loss": tab["baseline"],
                 "loss_mean": float(np.mean(tab["loss"])),
                 "loss_below_baseline_frac":
                     (float(np.mean(tab["loss"] < tab["baseline"]))
                      if tab["baseline"] is not None else None),
                 "selectors": {}}
    for name, score in selector_scores(tab, include_baselines).items():
        per_k = {}
        for k in ks:
            entry = {}
            for mode, strata in (("pooled", None), ("stratified", tab["strata"])):
                m = topk_mask(score, k, strata)
                d = int(tab["degenerate"][m].sum())
                entry[mode] = {
                    "n_selected": int(m.sum()),
                    "degenerate_count": d,
                    "degenerate_frac": float(tab["degenerate"][m].mean()),
                    "lift_vs_pool": float(tab["degenerate"][m].mean()
                                          - tab["degenerate"].mean()),
                    "fisher_p_less": fisher(d, int(m.sum()),
                                            int(tab["degenerate"].sum()), tab["n"]),
                    "plddt_mean": (float(np.nanmean(tab["plddt"][m]))
                                   if np.isfinite(tab["plddt"][m]).any() else None),
                    "ptm_mean": (float(np.nanmean(tab["ptm"][m]))
                                 if np.isfinite(tab["ptm"][m]).any() else None),
                    **_clean_structure(tab, m),
                }
            per_k[f"{k:.2f}"] = entry
        out["selectors"][name] = per_k
    return out


def format_block(label: str, res: dict, ks: Sequence[float]) -> str:
    L = [f"\n=== {label}",
         f"    n={res['n']}  degenerate in pool: {res['pool_degenerate_count']} "
         f"({100 * res['pool_degenerate_frac']:.1f}%)"]
    if res["baseline_real_activation_loss"] is not None:
        L.append(f"    real-activation loss baseline {res['baseline_real_activation_loss']:.4f}; "
                 f"generated mean {res['loss_mean']:.4f}; "
                 f"{100 * res['loss_below_baseline_frac']:.0f}% of generations score BELOW it")
    L.append(f"    {'selector':<18}{'k':>6}  {'pooled %degen':>14}  {'p':>8}   "
             f"{'stratified %degen':>18}  {'p':>8}")
    for name, per_k in res["selectors"].items():
        for k in ks:
            e = per_k.get(f"{k:.2f}")
            if not e:
                continue
            p_, s_ = e["pooled"], e["stratified"]
            pl = s_.get("plddt_clean_selected")
            dl = s_.get("plddt_clean_delta")
            struct = (f"  | clean pLDDT {pl:5.1f} ({dl:+5.1f}, p={s_['plddt_clean_p']:.2g})"
                      if pl is not None else "")
            L.append(f"    {name:<22}{k:>5.2f}  "
                     f"{100 * p_['degenerate_frac']:>12.1f}%  {p_['fisher_p_less']:>8.3g}   "
                     f"{100 * s_['degenerate_frac']:>16.1f}%  {s_['fisher_p_less']:>8.3g}"
                     f"{struct}")
    L.append(f"    (pool rate {100 * res['pool_degenerate_frac']:.1f}% is the number to beat)")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--runs", nargs="*", default=None,
                    help="label=path pairs; default = the three canonical Exp B runs")
    ap.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS))
    ap.add_argument("--include-baselines", action="store_true", default=True,
                    help="also score pseudo-perplexity (free, already in the CSV)")
    ap.add_argument("--no-baselines", dest="include_baselines", action="store_false")
    ap.add_argument("--arm", choices=("all", "naive", "corrected"), default="all",
                    help="restrict to one arm. 'naive' is the circularity-free read: the "
                         "GLP never touched those generations, so it cannot be rating its "
                         "own repair work (corrected activations were explicitly pulled "
                         "toward this very model's manifold)")
    ap.add_argument("--out-dir", default="runs/typicality_selector")
    ap.add_argument("--typicality-dir", default=os.environ.get("GLP_TYPICALITY_DIR"),
                    help="where rescore_typicality_baselines.py wrote <run leaf>/*_typicality.csv "
                         "when the run dir itself is not writable")
    args = ap.parse_args()
    typ_dir = Path(args.typicality_dir) if args.typicality_dir else None

    ks = [float(k) for k in args.ks.split(",") if k.strip()]
    root = Path(args.runs_root)
    if args.runs:
        runs = []
        for spec in args.runs:
            label, _, path = spec.partition("=")
            runs.append((label, path))
    else:
        runs = DEFAULT_RUNS

    per_run: Dict[str, dict] = {}
    pooled_tabs: List[dict] = []
    report: List[str] = []
    for label, rel in runs:
        run_dir = Path(rel) if Path(rel).is_absolute() else root / rel
        if not run_dir.exists():
            print(f"[skip] {label}: {run_dir} not found")
            continue
        rows, baseline = load_run(run_dir, typ_dir)
        if args.arm != "all":
            want = "True" if args.arm == "corrected" else "False"
            rows = [r for r in rows
                    if str(r.get("corrected", "")).strip().capitalize() == want]
            print(f"  [arm] {args.arm}: {len(rows)} rows")
        tab = build_table(rows, baseline)
        per_run[label] = evaluate(tab, ks, args.include_baselines)
        per_run[label]["run_dir"] = str(run_dir)
        pooled_tabs.append(tab)
        report.append(format_block(label, per_run[label], ks))

    if not pooled_tabs:
        raise SystemExit("no runs found; pass --runs-root or --runs")

    # Pooled across properties: the headline, because one run carries only ~32 degenerate
    # rows. `glp_central` is pooled on each run's OWN baseline via a per-run re-centering,
    # so the concatenated score stays comparable across runs with different baselines.
    pooled = {
        "n": sum(t["n"] for t in pooled_tabs),
        "loss": np.concatenate([t["loss"] for t in pooled_tabs]),
        "degenerate": np.concatenate([t["degenerate"] for t in pooled_tabs]),
        "pppl": np.concatenate([t["pppl"] for t in pooled_tabs]),
        "maha": np.concatenate([t["maha"] for t in pooled_tabs]),
        "plddt": np.concatenate([t["plddt"] for t in pooled_tabs]),
        "ptm": np.concatenate([t["ptm"] for t in pooled_tabs]),
        "strata": np.concatenate([np.char.add(f"r{i}|", t["strata"])
                                  for i, t in enumerate(pooled_tabs)]),
        "baseline": 0.0,
        "n_dropped_no_loss": sum(t["n_dropped_no_loss"] for t in pooled_tabs),
    }
    # Re-center each run's loss on its own baseline so a pooled |loss - baseline| is
    # meaningful; glp_low/glp_high are unaffected by a shift within run but ARE affected
    # across runs, so the pooled ranking uses the centered loss for every selector.
    centered = []
    for t in pooled_tabs:
        b = t["baseline"] if t["baseline"] is not None else float(np.median(t["loss"]))
        centered.append(t["loss"] - b)
    pooled["loss"] = np.concatenate(centered)
    pooled_res = evaluate(pooled, ks, args.include_baselines)
    pooled_res["note"] = ("loss re-centered per run on that run's own real-activation "
                          "baseline before pooling; glp_central = |centered loss|")
    report.append(format_block("POOLED (all properties) -- the headline", pooled_res, ks))

    text = "\n".join(report)
    print(text)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "typicality_selector.json").write_text(json.dumps(
        {"ks": ks, "arm": args.arm,
         "runs": {k: v for k, v in per_run.items()}, "pooled": pooled_res},
        indent=2, default=float))
    (out / "typicality_selector.txt").write_text(text + "\n")
    print(f"\nwrote {out / 'typicality_selector.json'}")

    best = None
    for name, per_k in pooled_res["selectors"].items():
        if not (name.startswith("glp_") or name.startswith("resid_")):
            continue
        for k, e in per_k.items():
            lift = e["stratified"]["lift_vs_pool"]
            if best is None or lift < best[2]:
                best = (name, k, lift, e["stratified"]["fisher_p_less"])
    if best:
        print(f"\nbest GLP selector (stratified): {best[0]} at k={best[1]} -> "
              f"{100 * best[2]:+.2f}pp vs pool, Fisher p={best[3]:.3g}")
        print("Decision rule (1B): a selector that does not reduce %degenerate under "
              "STRATIFIED selection has not been shown to work.")


if __name__ == "__main__":
    main()
