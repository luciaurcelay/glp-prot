#!/usr/bin/env python
"""GLP d24: FD vs sampler steps across activation budgets, for both ESM-2 hosts.

One row per host (ESM-2-8M, ESM-2-650M). FD is only comparable between runs graded
against the SAME reference store, and the two hosts do not have the same pair available:

  650M row, shared reference = the 100M d24 train store (floor 317.91)
    - 100M acts -> esm650m_100m_4096_d24      (its own training pool)
    - 1B   acts -> esm650m_1b_stream_d24      (job 48947669, graded on the 100M pool)
  8M row, shared reference = the 500M train store (floor 1.0640)
    - 500M acts -> uniref50_500m_4096_d24     (its own training pool)
    - 1B   acts -> esm8m_1b_stream_d24        (configs/esm8m_1b_stream_d24_fdref500m.yaml)

So the 8M row's left panel is a 500M-vs-1B comparison, not 100M-vs-1B: the 8M 1B model
was never graded against the 100M store. Its exact counterpart to the 650M row does not
exist on disk, and would need a new eval job against uniref50_100m_4096's pool.

The right column divides each run by its own reference's intrinsic floor, which is what
makes differently-referenced runs comparable (the rule plot_fd_8m_depth_data.py follows).
That lets it carry every budget on disk, including each 1B model graded against its OWN
streamed pool (the *_fdown eval dirs, floors 1.2340 / 319.79, built by
build_stream_fd_reference.py).

Both columns sweep the sampler-step grid, because FD at 20 steps reports sampler error,
not model quality (CLAUDE.md: always quote FD with its step count).

Colour is the activation budget, fixed across both rows; the two gradings of one 1B model
share that budget's hue and differ by dash — colour follows the entity, not the row. The
three hues are style slots 0/1/2; the pair style.py records as failing the 15 dE
normal-vision floor (dark orange next to dark purple) is never adjacent here, because
light purple always separates them.

Numbers read live from $GLP_RUNS_ROOT/*/metrics/fd_vs_steps.json. Saves
docs/figures/fd_budget_8m_650m.png.
"""
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, ScalarFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))

# Colour slot per activation budget, fixed across rows. 1B keeps slot 1 so that the
# only pair style.py records as failing the 15 dE floor (slot 0's dark orange beside
# slot 2's dark purple) is never adjacent: light purple always sits between them.
BUDGET_SLOT = {"100M acts": 0, "1B acts": 1, "500M acts": 2}
BUDGET_ORDER = ["100M acts", "500M acts", "1B acts"]  # legend order, ascending

# host label -> (shared-reference caption, [(budget, run, in_left_panel, dashed), ...])
# in_left_panel is False for a run on a different reference, which is ratio-only.
HOSTS = [
    ("ESM-2-8M", "shared 500M reference pool", [
        ("100M acts", "uniref50_100m_4096_b24", False, False),
        ("500M acts", "uniref50_500m_4096_d24", True, False),
        ("1B acts", "esm8m_1b_stream_d24", True, False),
        ("1B acts", "esm8m_1b_stream_d24_fdown", False, True),
    ]),
    ("ESM-2-650M", "shared 100M reference pool", [
        ("100M acts", "esm650m_100m_4096_d24", True, False),
        ("1B acts", "esm650m_1b_stream_d24", True, False),
        ("1B acts", "esm650m_1b_stream_d24_fdown", False, True),
    ]),
]


def load(run: str) -> dict:
    d = json.loads((RUNS / run / "metrics" / "fd_vs_steps.json").read_text())
    return {"floor": d["lower_bound"],
            "steps": [s["steps"] for s in d["sweep"]],
            "fd": [s["fd"] for s in d["sweep"]],
            "ratio": [s["fd"] / d["lower_bound"] for s in d["sweep"]]}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    hosts = [(host, ref, [(b, load(r), left, dash) for b, r, left, dash in rows])
             for host, ref, rows in HOSTS]
    grid = hosts[0][2][0][1]["steps"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6))
    for row, (host, ref, rows) in enumerate(hosts):
        shared_floor = next(m["floor"] for _, m, left, _ in rows if left)
        for col, (key, ylab) in enumerate([
            ("fd", "FD vs real activations"),
            ("ratio", "FD lower-bound ratio  (FD / floor)"),
        ]):
            ax = axes[row][col]
            for budget, m, left, dash in rows:
                if key == "fd" and not left:
                    continue  # different reference store: absolute FD not comparable
                c = style.color(BUDGET_SLOT[budget])
                label = budget + (", graded on its own pool" if dash else "")
                # Dashed + hollow marker: same model, second reference.
                ax.plot(m["steps"], m[key], "o", color=c, lw=2.0, ms=8,
                        ls=(0, (5, 2)) if dash else "-",
                        mfc=style.SURFACE if dash else c,
                        mec=c if dash else style.SURFACE,
                        mew=2.0 if dash else 1.2, label=label, zorder=3)
            if key == "fd":
                ax.axhline(shared_floor, color=style.BASELINE, lw=1.0, ls=":", zorder=1)
                floor_txt = (f"{shared_floor:.0f}" if shared_floor > 10
                             else f"{shared_floor:.3f}")
                ax.annotate(f"shared FD floor ({floor_txt})", xy=(0.03, 0.06),
                            xycoords="axes fraction", fontsize=9, color=style.MUTED,
                            style="italic")
                ax.set_title(f"{host} — {ref}", fontsize=10, color=style.SECONDARY)
            else:
                ax.axhline(1.0, color=style.BASELINE, lw=1.0, ls=":", zorder=1)
                # Sit the caption clear of the ratio-1.0 line, whose height in axes
                # fraction depends on the panel's own y-range.
                y_line = 1.0 / ax.get_ylim()[1]
                ax.annotate("ratio 1.0 = each reference's own floor",
                            xy=(0.03, y_line + 0.03), xycoords="axes fraction",
                            fontsize=9, color=style.MUTED, style="italic")
                ax.set_title(f"{host} — each run on its own pool, floor divided out",
                             fontsize=10, color=style.SECONDARY)

            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(grid))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(FixedLocator([]))
            ax.set_xlim(17, 1250)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("sampler steps (Euler)")
            ax.set_ylabel(ylab)
            y_hint = 0.13 if key == "fd" else (1.0 / ax.get_ylim()[1]) + 0.10
            ax.annotate("lower = closer to real", xy=(0.03, y_hint),
                        xycoords="axes fraction", fontsize=9, color=style.MUTED,
                        style="italic")

    # One shared legend: no single panel carries every series, so collect across all
    # four and de-duplicate by label.
    seen: dict[str, object] = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    # Order the legend by budget (ascending), own-pool grading last, rather than by
    # the panel-sweep order the handles happened to be collected in.
    seen = dict(sorted(seen.items(),
                       key=lambda kv: (BUDGET_ORDER.index(kv[0].split(",")[0]),
                                       "own pool" in kv[0])))
    fig.legend(list(seen.values()), list(seen), loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.13, hspace=0.42)
    out = style.save_fig(fig, "docs/figures/fd_budget_8m_650m.png")
    print("saved", out)
    for host, _, rows in hosts:
        for budget, m, left, dash in rows:
            tag = f"{budget}{' (own pool)' if dash else ''}"
            print(f"  {host:<11} {tag:<22} floor {m['floor']:8.4f}  " + "  ".join(
                f"s{s}: {fd:.3f} ({r:.3f})"
                for s, fd, r in zip(m["steps"], m["fd"], m["ratio"])))


if __name__ == "__main__":
    main()
