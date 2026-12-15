#!/usr/bin/env python
"""The three appendix probing tables, both hosts side by side -> docs/tables/.

  per_concept_both_hosts.tex   110 discrete concepts x 4 representations x 2 hosts
  continuous_both_hosts.tex    10 continuous properties, same shape
  falsification_both_hosts.tex R^2 / k* summary per host + the concepts no probe reaches

Everything is read from the run JSONs/CSVs; nothing is inlined, so pointing the flags at
a newer run regenerates all three. Shared conventions:
  * bold marks the highest of the four representations WITHIN a host, in every row --
    that is "largest", not a significance claim;
  * shaded rows are aggregates, and there an asterisk means the lead over the runner-up
    is significant (two-sided Wilcoxon signed-rank over the rows aggregated, p < 0.05,
    uncorrected). Groups of n <= 4 cannot reach p < 0.05 at any margin;
  * the row set is always the intersection over both hosts and all four methods,
    computed and printed rather than assumed.

  python scripts/make_probing_tables.py                 # all three
  python scripts/make_probing_tables.py --only concepts
"""
import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from glp_plm.eval.concept_selection import categorize

METHODS = ["glp", "sae", "raw_mlp", "raw_layer"]
HEADS = {"glp": "GLP", "sae": "SAE", "raw_mlp": "FFN", "raw_layer": "Res."}

CATEGORIES = [
    ("domain_motif", "Domain / motif"),
    ("chemical_ptm", "Chemical / PTM"),
    ("structural", "Structural"),
    ("topology_localization", "Topology / localisation"),
    ("binding_catalytic", "Binding / catalytic"),
]

PROPERTY_LABELS = {
    "gravy": "GRAVY (hydropathy)",
    "molecular_weight": "Molecular weight",
    "isoelectric_point": "Isoelectric point",
    "aromaticity": "Aromaticity",
    "instability_index": "Instability index",
    "charge_at_ph7": "Net charge at pH 7",
    "helix_fraction": "Helix fraction",
    "turn_fraction": "Turn fraction",
    "sheet_fraction": "Sheet fraction",
    "aliphatic_index": "Aliphatic index",
}

RUN_8M = Path("runs/uniref50_500m_4096_d24_steering/metrics")
RUN_650M = Path("runs/esm650m_100m_4096_d24/metrics")

PREAMBLE_NOTE = "% Requires: booktabs, longtable, array, \\usepackage[table]{xcolor}"
CATCOLOR = r"\definecolor{catbg}{HTML}{EDEAF4}"
SIG_MARK = r"\rlap{\textsuperscript{*}}"   # \rlap: must not push the digits out of alignment


# --------------------------------------------------------------------------- #
#  loading
# --------------------------------------------------------------------------- #
def load_rows(path: Path) -> list:
    blob = json.loads(path.read_text())
    return blob.get("results", blob) if isinstance(blob, dict) else blob


def by_method(path: Path, key: str, value: str) -> dict:
    out: dict = {}
    for r in load_rows(path):
        out.setdefault(r["method"], {})[r[key]] = float(r[value])
    return out


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


# --------------------------------------------------------------------------- #
#  shared formatting
# --------------------------------------------------------------------------- #
def best_bold(vals: list, fmt: str = "{:.3f}") -> list:
    top = max(vals)
    return [rf"\textbf{{{fmt.format(v)}}}" if v == top else fmt.format(v) for v in vals]


def wilcoxon_top_vs_second(d: dict, names: list) -> tuple:
    """(top method, p) for the best mean against the runner-up, paired over `names`."""
    from scipy.stats import wilcoxon

    means = {m: sum(d[m][c] for c in names) / len(names) for m in METHODS}
    order = sorted(METHODS, key=lambda m: -means[m])
    top, second = order[0], order[1]
    x = [d[top][c] for c in names]
    y = [d[second][c] for c in names]
    try:
        p = float(wilcoxon(x, y).pvalue)
    except ValueError:                       # all differences zero
        p = 1.0
    return top, p, means


def aggregate_row(label: str, names: list, a: dict, b: dict, ncols: int,
                  first: bool = False) -> str:
    """Shaded summary row: means per column, bold = highest, * = significant lead."""
    cells = []
    for d in (a, b):
        top, p, means = wilcoxon_top_vs_second(d, names)
        col = best_bold([means[m] for m in METHODS])
        if p < 0.05:
            col[METHODS.index(top)] += SIG_MARK
        cells += col
    gap = "" if first else r"\addlinespace[0.9ex] "
    return (gap + rf"\rowcolor{{catbg}} \textbf{{{label}}} \textit{{(n={len(names)})}} & "
            + " & ".join(cells) + r" \\")


def longtable_header(ncols: int, first_col: str, heads: list) -> list:
    """\\toprule + two-level host header + \\endfirsthead/\\endhead machinery."""
    h = f"{first_col} & " + " & ".join(heads) + r" \\"
    span = len(heads) // 2
    two_level = [
        r"\toprule",
        rf" & \multicolumn{{{span}}}{{c}}{{ESM-2-8M}} & \multicolumn{{{span}}}{{c}}{{ESM-2-650M}} \\",
        rf"\cmidrule(lr){{2-{1 + span}}}\cmidrule(lr){{{2 + span}-{1 + 2 * span}}}",
        h,
        r"\midrule",
    ]
    return (two_level + [r"\endfirsthead",
                         rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{(continued)}}}} \\"]
            + two_level + [r"\endhead",
                           rf"\midrule \multicolumn{{{ncols}}}{{r}}{{\textit{{continued on next page}}}} \\",
                           r"\endfoot", r"\bottomrule", r"\endlastfoot"])


# --------------------------------------------------------------------------- #
#  table 1: discrete concepts
# --------------------------------------------------------------------------- #
def table_concepts(out: Path) -> None:
    a = by_method(RUN_8M / "probing_full4shards.json", "concept", "test_auc")
    b = by_method(RUN_650M / "probing_frozen110.json", "concept", "test_auc")
    shared = sorted(set.intersection(*[set(d[m]) for d in (a, b) for m in METHODS]))
    print(f"[concepts] {len(shared)} shared concepts")

    by_cat: dict = {}
    for c in shared:
        by_cat.setdefault(categorize(c) or "other", []).append(c)

    L = [f"% Generated by scripts/make_probing_tables.py -- do not edit by hand.",
         PREAMBLE_NOTE, CATCOLOR,
         r"\begingroup\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{longtable}{>{\raggedright\arraybackslash}p{4.8cm}rrrrrrrr}",
         rf"\caption{{Per-concept test AUC, all {len(shared)} concepts, both hosts. "
         r"Bold marks the highest value in each row within a host. Shaded rows are "
         r"category means; an asterisk marks a lead over the runner-up with $p{<}0.05$ "
         r"(two-sided paired Wilcoxon over the category's concepts, uncorrected). "
         r"With $n{\le}4$ no representation can reach this threshold, whatever the "
         r"margin.} \label{tab:app-per-concept-both} \\"]
    L += longtable_header(9, "Concept", [HEADS[m] for m in METHODS] * 2)

    first = True
    for key, label in CATEGORIES + [(k, k.title()) for k in sorted(set(by_cat) - {c for c, _ in CATEGORIES})]:
        names = sorted(by_cat.get(key, []))
        if not names:
            continue
        L.append(aggregate_row(label, names, a, b, 9, first=first))
        first = False
        for n in names:
            cells = []
            for d in (a, b):
                cells += best_bold([d[m][n] for m in METHODS])
            L.append(f"{tex_escape(n)} & " + " & ".join(cells) + r" \\")
        print(f"[concepts]   {label:<24} {len(names)}")

    L += [r"\end{longtable}", r"\endgroup"]
    out.write_text("\n".join(L) + "\n")
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  table 2: continuous properties
# --------------------------------------------------------------------------- #
def table_continuous(out: Path, float_spec: str = "t") -> None:
    a = by_method(RUN_8M / "probing_continuous.json", "property", "test_spearman")
    b = by_method(RUN_650M / "probing_continuous.json", "property", "test_spearman")
    shared = sorted(set.intersection(*[set(d[m]) for d in (a, b) for m in METHODS]))
    print(f"[continuous] {len(shared)} shared properties")

    L = [f"% Generated by scripts/make_probing_tables.py -- do not edit by hand.",
         PREAMBLE_NOTE, CATCOLOR,
         rf"\begin{{table}}[{float_spec}]",
         r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         rf"\caption{{Per-property test Spearman $\rho$, all {len(shared)} continuous "
         r"properties, both hosts. Bold marks the highest value in each row within a "
         r"host. The shaded row is the mean; an asterisk marks a lead over the runner-up "
         r"with $p{<}0.05$ (two-sided paired Wilcoxon over the properties, uncorrected).}",
         r"\label{tab:app-continuous-both}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}"
         r">{\raggedright\arraybackslash}p{4.0cm}rrrrrrrr}",
         r"\toprule",
         r" & \multicolumn{4}{c}{ESM-2-8M} & \multicolumn{4}{c}{ESM-2-650M} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         "Property & " + " & ".join([HEADS[m] for m in METHODS] * 2) + r" \\",
         r"\midrule"]

    for p in sorted(shared, key=lambda x: PROPERTY_LABELS.get(x, x)):
        cells = []
        for d in (a, b):
            cells += best_bold([d[m][p] for m in METHODS])
        L.append(f"{tex_escape(PROPERTY_LABELS.get(p, p))} & " + " & ".join(cells) + r" \\")

    L.append(r"\midrule")
    L.append(aggregate_row("Mean", shared, a, b, 9, first=True))
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    out.write_text("\n".join(L) + "\n")
    print("wrote", out)


# --------------------------------------------------------------------------- #
#  table 3: falsification
# --------------------------------------------------------------------------- #
def _falsification_host(metrics: Path) -> dict:
    """{concept: (r2, k_star_or_None, u, unit)} for that host's winning concepts."""
    r2 = {r["concept"]: (float(r["r2"]), float(r["u"]), int(r["feature_index"]))
          for r in load_rows(metrics / "falsification.json")}
    kstar: dict = {}
    gap: dict = {}
    with (metrics / "probing_sae_topk.csv").open() as fh:
        for row in csv.DictReader(fh):
            c = row["concept"]
            v = row["min_k_reaching_glp"].strip()
            kstar[c] = int(v) if v else None
            # how far the BEST joint probe still trails the meta-neuron
            short = float(row["glp_test_auc"]) - float(row["sae_topk_test_auc"])
            gap[c] = min(gap.get(c, short), short)
    return {c: (r2[c][0], kstar.get(c, "absent"), gap.get(c, float("nan")), r2[c][2])
            for c in r2}


def _kstar_summary(d: dict) -> str:
    """'7/23/36/28 at k=2/5/10/20, 10 never' -- the whole distribution in one clause."""
    counts = {k: 0 for k in (2, 5, 10, 20)}
    never = 0
    for _, k, _, _ in d.values():
        if k is None:
            never += 1
        elif k in counts:
            counts[k] += 1
    nums = "/".join(str(counts[k]) for k in (2, 5, 10, 20))
    return rf"{nums} at $k^*{{=}}$2/5/10/20 and {never} \textit{{never}}"


# Hand-picked to span k* at 8M (2 -> never), plus the two rows where the tests disagree:
# SH2 has the lowest R^2 of all yet a probe matches it; Disulfide bond the highest-but-one
# R^2 yet no probe does at 8M. Selection is by label, the numbers are read from the runs.
FALSIFICATION_EXAMPLES = [
    "Transit peptide_Chloroplast",
    "Domain_Protein kinase",
    "Region_Disordered",
    "Beta strand",
    "Domain_SH2",
    "Disulfide bond",
]


def table_falsification(out: Path) -> None:
    """Both tests summarised per host, in ~a third of a page: the tallies the old
    104-row dump left the reader to count, plus the one concept per host with a real gap."""
    import statistics as st

    a, b = _falsification_host(RUN_8M), _falsification_host(RUN_650M)
    hosts = (a, b)
    n_concepts = [json.loads((m / "falsification.json").read_text())["n_concepts"]
                  for m in (RUN_8M, RUN_650M)]
    print(f"[falsification] 8M wins {len(a)}, 650M wins {len(b)}, "
          f"both {len(set(a) & set(b))}")

    def r2_summary(d: dict) -> str:
        v = sorted(x[0] for x in d.values())
        q = st.quantiles(v, n=4)
        return f"{st.median(v):.3f} [{q[0]:.3f}, {q[2]:.3f}]"

    def kdist(d: dict) -> str:
        return "/".join(str(sum(1 for x in d.values() if x[1] == k)) for k in (2, 5, 10, 20))

    def misses(d: dict) -> dict:
        return {c: x[2] for c, x in d.items() if x[1] is None}

    def worst(d: dict) -> str:
        c, g = max(misses(d).items(), key=lambda kv: kv[1])
        return f"{tex_escape(c)} ({g:.3f})"

    def row(label: str, vals: list) -> str:
        return f"{label} & " + " & ".join(vals) + r" \\"

    L = [f"% Generated by scripts/make_probing_tables.py -- do not edit by hand.",
         r"% Requires: booktabs",
         r"\begin{table}[t]", r"\centering\small",
         r"\caption{Falsification tests on the concepts GLP wins. $R^2$: meta-neuron "
         r"regressed on the full SAE dictionary (held-out). $k^*$: fewest top-$k$ SAE "
         r"features whose joint probe matches its test AUC (``none'' if no $k\le20$ does).}",
         r"\label{tab:app-falsification}",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lll}",
         r"\toprule",
         r" & ESM-2-8M & ESM-2-650M \\",
         r"\midrule",
         row("Concepts tested", [f"{len(d)} of {n}" for d, n in zip(hosts, n_concepts)]),
         row(r"$R^2$, median [IQR]", [r2_summary(d) for d in hosts]),
         row(r"Concepts at $k^*=2/5/10/20$", [kdist(d) for d in hosts]),
         row(r"No $k\le20$ reaches it", [str(len(misses(d))) for d in hosts]),
         row(r"\quad short by, median", [f"{st.median(misses(d).values()):.4f}"
                                         for d in hosts]),
         row(r"\quad largest gap", [worst(d) for d in hosts]),
         r"\midrule",
         r"\textit{Examples} & \multicolumn{2}{l}{\textit{$R^2$ / $k^*$ at each host}} \\"]
    for c in FALSIFICATION_EXAMPLES:
        assert c in a and c in b, f"example {c!r} is not a win at both hosts"
        L.append(row(r"\quad " + tex_escape(c),
                     [f"{d[c][0]:.3f} / {'none' if d[c][1] is None else d[c][1]}"
                      for d in hosts]))
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    out.write_text("\n".join(L) + "\n")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["concepts", "continuous", "falsification"])
    ap.add_argument("--out-dir", type=Path, default=Path("docs/tables"))
    ap.add_argument("--float", default="t", help="float spec for the continuous "
                    "table, e.g. H for exactly here (needs \\usepackage{float})")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cont = lambda o: table_continuous(o, float_spec=args.float)
    jobs = {"concepts": (table_concepts, "per_concept_both_hosts.tex"),
            "continuous": (cont, "continuous_both_hosts.tex"),
            "falsification": (table_falsification, "falsification_both_hosts.tex")}
    for name, (fn, fname) in jobs.items():
        if args.only in (None, name):
            fn(args.out_dir / fname)


if __name__ == "__main__":
    main()
