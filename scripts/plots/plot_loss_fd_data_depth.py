#!/usr/bin/env python
"""GLP scaling at ESM-2-8M and -650M: loss and FD, against activation budget and depth.

2x2. Rows are the two metrics, columns the two axes we can scale:

           | activation budget (d24)      | depth (blocks)
  loss     | (a) absolute, comparable      | (b) absolute, comparable
  FD@1000  | (c) relative, see below       | (d) relative, see below

**Loss is comparable everywhere; absolute FD is not.** FD is computed on raw
(de-standardized) activations against a reference pool, so its scale is set by that pool
(8M ~ 3-4, 650M ~ 1000-1350) and two cells are only comparable if they were graded on the
SAME pool. Normalising by each pool's own floor does not fix this -- at 8M the floors
disagree with the pool variances by 29% (see the header of
configs/esm8m_1b_stream_d24_fdref100m.yaml), which is what produced a spurious -41%
"improvement" for the 8M 1B model in an earlier revision of docs/figures/fd_budget_8m_650m.png.

So the bottom row plots **FD relative to one anchor cell graded on the same pool** -- a pure
within-pool ratio, which cancels the pool scale and nothing else. The anchor is the lowest
budget in (c) and the 24-block cell in (d), and every series is annotated with its pool.

That is also why (c) is drawn as disconnected segments rather than one 8M curve: the three
8M budgets were graded on two different pools, and no model has been graded on both.
  - 100M store (floor 0.9563): the 100M-trained model (3.881) and the 1B model (4.042)
  - 500M store (floor 1.0640): the 500M-trained model (2.577) and the 1B model (2.800)
  - 650M store (floor 317.91): the 100M-trained model (1227.4) and the 1B model (1026.5)
To join the two 8M segments, grade the 100M and 500M models on each other's store
(two ~10 min eval_generation jobs); until then the gap is real and the figure shows it.

Numbers read live from $GLP_RUNS_ROOT: FD from metrics/fd_vs_steps.json (the 1000-step
entry -- a 20-step FD reports sampler error, not model quality), loss from
metrics/summary.json's final_loss. Cells whose metrics do not exist yet are skipped with a
note on stderr, so the pending 48-block cell joins the figure as soon as it lands.

Saves docs/figures/loss_fd_data_depth.png.
"""
import json
import os
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, FuncFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
FD_STEPS = 1000

# Host identity is the HUE (8M vs 650M), the activation budget is the DASH -- the same
# convention as docs/figures/fd_budget_8m_650m.png, so the two figures read together.
HOST_SLOT = {"ESM-2-8M": 0, "ESM-2-650M": 1}   # style.PALETTE slots; validated adjacency
HOST_MARKER = {"ESM-2-8M": "o", "ESM-2-650M": "s"}
DASH = {"100M acts": (0, (5, 2)), "500M acts": (0, (1, 1.6)), "1B acts": "-"}
# In (c) the x axis IS the budget, so the dash cannot encode it; it encodes the reference
# pool instead, which is what makes the two same-hue 8M segments tellable apart.
POOL_DASH = {"100M store": (0, (5, 2)), "500M store": (0, (1, 1.6)), "650M store": "-"}

# --- columns 1: budget axis, d24 only. (host, [(budget, acts, loss_run), ...]) ---------
BUDGET_LOSS = [
    ("ESM-2-8M", [("100M acts", 1e8, "uniref50_100m_4096_b24"),
                  ("500M acts", 5e8, "uniref50_500m_4096_d24"),
                  ("1B acts", 1e9, "esm8m_1b_stream_d24")]),
    ("ESM-2-650M", [("100M acts", 1e8, "esm650m_100m_4096_d24"),
                    ("1B acts", 1e9, "esm650m_1b_stream_d24")]),
]
# One entry per SHARED reference pool: every run in it was graded on the same store, so
# their FDs are directly comparable. The first point is the anchor (ratio 1.0).
BUDGET_FD = [
    ("ESM-2-8M", "100M store", [("100M acts", 1e8, "uniref50_100m_4096_b24"),
                                ("1B acts", 1e9, "esm8m_1b_stream_d24_fd100m")]),
    ("ESM-2-8M", "500M store", [("500M acts", 5e8, "uniref50_500m_4096_d24"),
                                ("1B acts", 1e9, "esm8m_1b_stream_d24")]),
    ("ESM-2-650M", "650M store", [("100M acts", 1e8, "esm650m_100m_4096_d24"),
                                  ("1B acts", 1e9, "esm650m_1b_stream_d24")]),
]
# --- column 2: depth axis. Each series is ONE store, so (d) needs no cross-pool caveat.
DEPTH = [
    ("ESM-2-8M", "100M acts", [(3, "uniref50_100m_4096_b3"), (6, "uniref50_100m_4096_b6"),
                               (12, "uniref50_100m_4096_b12"), (24, "uniref50_100m_4096_b24"),
                               (42, "uniref50_100m_4096_b42"), (48, "uniref50_100m_4096_b48")]),
    ("ESM-2-8M", "500M acts", [(3, "uniref50_500m_4096_d3"), (6, "uniref50_500m_4096"),
                               (12, "uniref50_500m_4096_d12"), (24, "uniref50_500m_4096_d24")]),
    ("ESM-2-650M", "100M acts", [(3, "esm650m_100m_4096_d3"), (6, "esm650m_100m_4096_d6"),
                                 (12, "esm650m_100m_4096_d12"), (24, "esm650m_100m_4096_d24")]),
]
DEPTH_ANCHOR = 24


def _loss(run: str):
    p = RUNS / run / "metrics" / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("final_loss")


def _fd(run: str):
    """FD at FD_STEPS sampler steps, plus the floor that identifies the reference pool."""
    p = RUNS / run / "metrics" / "fd_vs_steps.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    hit = [s for s in d["sweep"] if s["steps"] == FD_STEPS]
    if not hit:
        return None
    return {"fd": hit[0]["fd"], "floor": d["lower_bound"]}


def _pct(a: float, b: float) -> str:
    return f"{100 * (b / a - 1):+.1f}%"


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    drawn_depths: set[int] = set()   # ticks come from the cells that actually exist,
    # so a pending cell (48) does not add a tick that collides with 42's label.

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    (ax_bl, ax_dl), (ax_bf, ax_df) = axes

    # ---------------------------------------------------------------- (a) loss vs budget
    for host, pts in BUDGET_LOSS:
        got = [(x, _loss(r)) for _, x, r in pts]
        got = [(x, v) for x, v in got if v is not None]
        c = style.color(HOST_SLOT[host])
        ax_bl.plot([x for x, _ in got], [v for _, v in got], "-",
                   color=c, lw=2, marker=HOST_MARKER[host], ms=8, label=host, zorder=3)
        x, v = got[-1]
        ax_bl.annotate(f"{v:.4f}", (x, v), textcoords="offset points", xytext=(0, -16),
                       ha="center", fontsize=9, color=style.MUTED)
        x0, v0 = got[0]
        ax_bl.annotate(f"{v0:.4f}", (x0, v0), textcoords="offset points", xytext=(2, 9),
                       fontsize=9, color=style.MUTED)
        ax_bl.annotate(_pct(v0, v), (x0 * 1.9, (v0 + v) / 2), fontsize=10, color=c,
                       fontweight="bold", ha="center", va="bottom")
    ax_bl.set_ylabel("final training loss")
    ax_bl.set_title("(a)  loss vs activation budget   ·   24 blocks", loc="left")

    # ----------------------------------------------------------------- (b) loss vs depth
    for host, budget, pts in DEPTH:
        got = [(d, _loss(r)) for d, r in pts]
        missing = [d for (d, _), (_, v) in zip(pts, got) if v is None]
        got = [(d, v) for d, v in got if v is not None]
        if missing:
            print(f"[skip] loss {host} {budget}: depths {missing} have no summary.json",
                  file=sys.stderr)
        drawn_depths.update(d for d, _ in got)
        c = style.color(HOST_SLOT[host])
        ax_dl.plot([d for d, _ in got], [v for _, v in got], color=c, lw=2,
                   ls=DASH[budget], marker=HOST_MARKER[host], ms=7,
                   label=f"{host} · {budget}", zorder=3)
        d, v = got[-1]
        ax_dl.annotate(f"{v:.4f}", (d, v), textcoords="offset points", xytext=(8, -3),
                       fontsize=9, color=style.MUTED)
    ax_dl.set_title("(b)  loss vs depth", loc="left")

    # ------------------------------------------------------------------ (c) FD vs budget
    for host, pool, pts in BUDGET_FD:
        got = [(x, _fd(r)) for _, x, r in pts]
        got = [(x, m) for x, m in got if m is not None]
        if len(got) < 2:
            print(f"[skip] FD {host} {pool}: fewer than two graded cells", file=sys.stderr)
            continue
        anchor = got[0][1]["fd"]
        xs = [x for x, _ in got]
        ys = [m["fd"] / anchor for _, m in got]
        c = style.color(HOST_SLOT[host])
        ax_bf.plot(xs, ys, color=c, lw=2, ls=POOL_DASH[pool], marker=HOST_MARKER[host],
                   ms=8, zorder=3, label=f"{host} · graded on the {pool}")
        # Both end labels sit at the right edge, so they are offset INWARD (ha=right)
        # rather than centred, which clipped "-16.4%" against the axis frame.
        ax_bf.annotate(f"{_pct(anchor, got[-1][1]['fd'])}", (xs[-1], ys[-1]),
                       textcoords="offset points", xytext=(-8, 7 if ys[-1] > 1 else -14),
                       ha="right", fontsize=10, color=c, fontweight="bold")
    ax_bf.axhline(1.0, color=style.MUTED, lw=1, ls=":", zorder=1)
    ax_bf.set_ylabel(f"FD @ {FD_STEPS} steps,  relative to the\nlowest budget on the same pool")
    ax_bf.set_title("(c)  FD vs activation budget   ·   24 blocks", loc="left")

    # ------------------------------------------------------------------- (d) FD vs depth
    for host, budget, pts in DEPTH:
        got = [(d, _fd(r)) for d, r in pts]
        missing = [d for (d, _), (_, m) in zip(pts, got) if m is None]
        got = [(d, m) for d, m in got if m is not None]
        if missing:
            print(f"[skip] FD {host} {budget}: depths {missing} not graded yet",
                  file=sys.stderr)
        anchor = dict(got).get(DEPTH_ANCHOR)
        if anchor is None:
            print(f"[skip] FD {host} {budget}: no {DEPTH_ANCHOR}-block anchor",
                  file=sys.stderr)
            continue
        floors = {round(m["floor"], 4) for _, m in got}
        assert len(floors) == 1, f"{host} {budget} mixes reference pools: {floors}"
        c = style.color(HOST_SLOT[host])
        ax_df.plot([d for d, _ in got], [m["fd"] / anchor["fd"] for _, m in got], color=c,
                   lw=2, ls=DASH[budget], marker=HOST_MARKER[host], ms=7, zorder=3,
                   label=f"{host} · {budget}")
        d, m = got[-1]
        if d > DEPTH_ANCHOR:
            ax_df.annotate(f"{_pct(anchor['fd'], m['fd'])}", (d, m["fd"] / anchor["fd"]),
                           textcoords="offset points", xytext=(8, -3), fontsize=10,
                           color=c, fontweight="bold")
    ax_df.axhline(1.0, color=style.MUTED, lw=1, ls=":", zorder=1)
    ax_df.set_ylabel(f"FD @ {FD_STEPS} steps,  relative to the\n{DEPTH_ANCHOR}-block cell "
                     "on the same pool")
    ax_df.set_title("(d)  FD vs depth", loc="left")

    # ------------------------------------------------------------------------- cosmetics
    for ax in (ax_bl, ax_bf):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1e8, 5e8, 1e9]))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: {1e8: "100M", 5e8: "500M", 1e9: "1B"}.get(v, "")))
        ax.set_xlabel("training activations")
    for ax in (ax_dl, ax_df):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sorted(drawn_depths)))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        # Stagger a depth label that would land on its neighbour: on this log axis 42 and
        # 48 sit 4.8% of the axis apart and rendered as one unreadable "4248". Dropping a
        # tick would hide a trained cell, so the label moves to a second row instead.
        import math
        lg = [math.log10(d) for d in sorted(drawn_depths)]
        span = lg[-1] - lg[0] if len(lg) > 1 else 1.0
        for i, lab in enumerate(ax.get_xticklabels()):
            if i and (lg[i] - lg[i - 1]) / span < 0.09:
                lab.set_y(-0.045)
        ax.set_xlabel("GLP blocks")
    for ax in axes.ravel():
        ax.margins(x=0.09, y=0.12)   # keep the end labels inside the frame
        # handlelength: at the default (2.0) a dashed handle is barely one dash wide and
        # same-hue series read as identical entries.
        ax.legend(loc="best", fontsize=8.5, frameon=False, handlelength=3.4)

    fig.tight_layout()
    out = style.save_fig(fig, "docs/figures/loss_fd_data_depth.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
