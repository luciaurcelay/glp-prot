"""Read out the facets experiment (scripts/launchers/submit_autointerp_facets.sh).

Two questions, answered on the probe WINNERS of both arms:

1. DIAGNOSTIC, no LLM: do a meta-neuron's top proteins span more Swiss-Prot families than
   an SAE feature's? For each unit, over its top-K proteins by max activation
   (`top_proteins_dump`, contiguous ranks), the share covered by the single most common
   domain / zinc-finger label (`cover1`) and by the best pair of labels (`cover2`). A
   unit that fires on one family has cover1 near 1; one that fires on two has a low
   cover1 and a cover2 well above it. Then: does cover1 predict the baseline simulator
   score within each arm?

2. VARIANTS: mean simulator Pearson per (arm, variant), paired per unit against the
   baseline description on the SAME held-out proteins. Single-candidate variants are
   scored on all 20 held-out proteins like the baseline; `base_cand5` reports on the 10
   `report` proteins only, so its baseline is recomputed on those same 10.

Labels come from `Domain [FT]` and `Zinc finger` notes with repeat numbers stripped
("EF-hand 3" -> "EF-hand"). Proteins with neither count as uncovered, which is the
conservative reading for cover1. There is no Swiss-Prot family column in this corpus.

    python scripts/analyze_autointerp_facets.py [--top 24] [--out docs/autointerp/facets]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

A = Path("docs/autointerp")
BASE = {"glp": (A / "650m_simulate_ho1000/simulations.jsonl",
                A / "650m_simulate_ho1000/simulation_scores.jsonl",
                A / "650m_explain_ho1000/explanations.jsonl"),
        "sae": (A / "650m_sae_simulate_pilot100/simulations.jsonl",
                A / "650m_sae_simulate_pilot100/simulation_scores.jsonl",
                A / "650m_sae_explain_pilot100/explanations.jsonl")}
VARIANTS = ["extra_single", "base_multi", "extra_multi", "base_cand5"]
NOTE = re.compile(r'/note="([^"]+)"')


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def labels_of(row: pd.Series) -> set[str]:
    out = set()
    for col in ("Domain [FT]", "Zinc finger"):
        v = row.get(col)
        if isinstance(v, str):
            for n in NOTE.findall(v):
                n = n.split(";")[0].strip()
                out.add(re.sub(r"\s+\d+$", "", n))
    return out


def coverage(label_sets: list[set[str]]) -> tuple[float, float, str | None]:
    n = len(label_sets)
    allv = sorted(set().union(*label_sets)) if label_sets else []
    if not n or not allv:
        return 0.0, 0.0, None
    cnt = {l: sum(l in s for s in label_sets) for l in allv}
    top = max(allv, key=lambda l: cnt[l])
    c1 = cnt[top] / n
    cand = sorted(allv, key=lambda l: -cnt[l])[:15]       # best pair is among the commonest
    c2 = max([c1] + [sum((a in s) or (b in s) for s in label_sets) / n
                     for a, b in combinations(cand, 2)])
    return c1, c2, top


def pearson(t: list[float], p: list[float]) -> float:
    t, p = np.asarray(t, float), np.asarray(p, float)
    if len(t) < 3 or t.std() == 0 or p.std() == 0:
        return float("nan")
    return float(np.corrcoef(t, p)[0, 1])


def per_unit_from_sims(sims: list[dict], split: str | None) -> dict[int, float]:
    by: dict[int, tuple[list, list]] = {}
    for r in sims:
        if r.get("level") != "protein" or r.get("predicted") is None:
            continue
        if split and r.get("split") != split:
            continue
        t, p = by.setdefault(r["unit_index"], ([], []))
        t.append(r["true"]); p.append(r["predicted"])
    return {u: pearson(t, p) for u, (t, p) in by.items()}


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    ks = [k for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
    if len(ks) < 5:
        return {"n": len(ks)}
    x, y = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
    d = x - y
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return {"n": len(ks), "variant": x.mean(), "baseline": y.mean(), "diff": d.mean(),
            "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "p": float(wilcoxon(x, y).pvalue) if np.any(d) else 1.0,
            "better": float((d > 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/autointerp/facets")
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--meta-glob", default=os.path.expandvars(
        "$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed/shard_*/protein_data.tsv"))
    args = ap.parse_args()
    out = Path(args.out)
    report: list[str] = []
    say = lambda s="": (print(s), report.append(s))

    # --------------------------------------------------------------- baseline per unit
    base_all, base_rep, winners = {}, {}, {}
    for arm, (sims, scores, _) in BASE.items():
        b = json.load(open(out / f"{arm}_extra/explainer_bundle.json"))
        winners[arm] = {u["unit_index"]: u for u in b["units"] if u["group"] == "winner"}
        sc = {r["unit_index"]: r["pearson"] for r in jl(scores) if r["level"] == "protein"}
        base_all[arm] = {u: sc[u] for u in winners[arm] if u in sc}
        rep = per_unit_from_sims(jl(sims), "report")
        base_rep[arm] = {u: rep[u] for u in winners[arm] if u in rep}

    # --------------------------------------------------------------- 1. diagnostic
    files = sorted(glob.glob(args.meta_glob))
    meta = pd.concat([pd.read_csv(f, sep="\t", usecols=lambda c: c in
                                  ("Entry", "Protein names", "Domain [FT]", "Zinc finger"))
                      for f in files]).drop_duplicates("Entry").set_index("Entry")
    say(f"# Facets experiment readout\n\n## 1. Family diversity of each unit's top-{args.top} proteins")
    say(f"Labels: Swiss-Prot Domain [FT] + Zinc finger notes, repeat numbers stripped. "
        f"{len(files)} metadata shards.\n")
    rows = []
    for arm in ("glp", "sae"):
        for ui, u in winners[arm].items():
            accs = [p["accession"] for p in u["top_proteins_dump"][:args.top]]
            sets = [labels_of(meta.loc[a]) if a in meta.index else set() for a in accs]
            c1, c2, top = coverage(sets)
            rows.append({"arm": arm, "unit": ui, "cover1": c1, "cover2": c2,
                         "second_gain": c2 - c1, "top_label": top,
                         "unlabelled": float(np.mean([not s for s in sets])),
                         "r_base": base_all[arm].get(ui, np.nan)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "family_diversity.csv", index=False)
    say("| arm | n | cover1 (one label) | cover2 (best two) | gain from 2nd label | unlabelled | units cover1 < 0.5 |")
    say("|---|---|---|---|---|---|---|")
    for arm in ("glp", "sae"):
        d = df[df.arm == arm]
        say(f"| {arm} | {len(d)} | {d.cover1.mean():.3f} | {d.cover2.mean():.3f} | "
            f"{d.second_gain.mean():.3f} | {d.unlabelled.mean():.3f} | {(d.cover1 < .5).mean():.0%} |")
    g, s = df[df.arm == "glp"], df[df.arm == "sae"]
    for col in ("cover1", "second_gain"):
        say(f"\n{col}: GLP vs SAE Mann-Whitney p = {mannwhitneyu(g[col], s[col]).pvalue:.2g}")
    say("\nDoes family concentration predict the baseline simulator score?")
    for arm, d in (("glp", g), ("sae", s)):
        d = d.dropna(subset=["r_base"])
        rho, p = spearmanr(d.cover1, d.r_base)
        say(f"- {arm}: Spearman(cover1, baseline r) = {rho:+.3f} (p={p:.2g}, n={len(d)})")
    say("\nUnit 57394 (the RING/kinase case): " + (
        df[(df.arm == "glp") & (df.unit == 57394)][["cover1", "cover2", "top_label"]]
        .to_string(index=False) if 57394 in set(g.unit) else "not a winner here"))

    # --------------------------------------------------------------- 2. variants
    say("\n## 2. Variants against the baseline description, same held-out proteins\n")
    say("| arm | variant | n | variant r | baseline r | diff [95% CI] | Wilcoxon p | units improved |")
    say("|---|---|---|---|---|---|---|---|")
    var_scores: dict[tuple[str, str], dict[int, float]] = {}
    for v in VARIANTS:
        for arm in ("glp", "sae"):
            sc = jl(out / f"{arm}_{v}_sim/simulation_scores.jsonl")
            if not sc:
                say(f"| {arm} | {v} | — | not run yet | | | | |")
                continue
            vs = {r["unit_index"]: r["pearson"] for r in sc if r["level"] == "protein"}
            var_scores[(arm, v)] = vs
            ref = base_rep[arm] if v == "base_cand5" else base_all[arm]
            r = paired(vs, ref)
            if "diff" not in r:
                say(f"| {arm} | {v} | {r['n']} | too few | | | | |"); continue
            say(f"| {arm} | {v}{' (report 10)' if v == 'base_cand5' else ''} | {r['n']} | "
                f"{r['variant']:.3f} | {r['baseline']:.3f} | {r['diff']:+.3f} "
                f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['p']:.2g} | {r['better']:.0%} |")

    say("\nGLP minus SAE gap per variant (unpaired, winners):")
    say(f"- baseline: {np.nanmean(list(base_all['glp'].values())) - np.nanmean(list(base_all['sae'].values())):+.3f}")
    for v in VARIANTS:
        if ("glp", v) in var_scores and ("sae", v) in var_scores:
            a, b = (np.array(list(var_scores[(k, v)].values()), float) for k in ("glp", "sae"))
            say(f"- {v}: {np.nanmean(a) - np.nanmean(b):+.3f} "
                f"(Mann-Whitney p={mannwhitneyu(a[np.isfinite(a)], b[np.isfinite(b)]).pvalue:.2g})")

    say("\nHow often the multi prompt actually names more than one group (';' in the description):")
    for v in ("base_multi", "extra_multi"):
        for arm in ("glp", "sae"):
            ex = [r for r in jl(out / f"{arm}_{v}/explanations.jsonl") if r.get("parsed_ok")]
            if ex:
                say(f"- {arm} {v}: {np.mean([';' in r['description'] for r in ex]):.0%} of {len(ex)}")

    # does the gain concentrate where the diagnostic says it should?
    if not df.empty:
        say("\nGain vs family spread (Spearman of per-unit gain with second_gain):")
        for v in VARIANTS:
            for arm in ("glp", "sae"):
                if (arm, v) not in var_scores:
                    continue
                ref = base_rep[arm] if v == "base_cand5" else base_all[arm]
                d = df[df.arm == arm].copy()
                d["gain"] = [var_scores[(arm, v)].get(u, np.nan) - ref.get(u, np.nan) for u in d.unit]
                d = d.dropna(subset=["gain"])
                if len(d) > 5:
                    rho, p = spearmanr(d.second_gain, d.gain)
                    say(f"- {arm} {v}: rho={rho:+.3f} (p={p:.2g}, n={len(d)})")

    (out / "readout.md").write_text("\n".join(report) + "\n")
    print(f"\nwrote {out / 'readout.md'} and {out / 'family_diversity.csv'}")


if __name__ == "__main__":
    main()
