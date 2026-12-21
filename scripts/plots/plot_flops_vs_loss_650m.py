#!/usr/bin/env python
"""Compute-scaling figure for the ESM-2-650M host: the 100M depth grid (3/6/12/24 blocks)
plus the 24-block 1B streamed run. Same drawing as scripts/plots/plot_flops_vs_loss.py (8M).

While the 1B run is still training, its point is plotted at the activations it has
actually SEEN (last logged step x batch size), not the configured 1B, and its loss is the
last-2000-step mean of a not-yet-annealed LR -- so it is biased high and moves left->right
as training proceeds. Once the run reaches its final step it falls back to the config D.

  python scripts/plots/plot_flops_vs_loss_650m.py [out.png]   (default docs/figures/flops_vs_loss_650m.png)
"""
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.experiments.compare import _load_run, draw_flops_vs_loss

RUNS = ["runs/esm650m_100m_4096_d3", "runs/esm650m_100m_4096_d6",
        "runs/esm650m_100m_4096_d12", "runs/esm650m_100m_4096_d24",
        "runs/esm650m_1b_stream_d24"]
BATCH = 4096


def _seen_if_unfinished(r) -> bool:
    """Replace D by the activations seen so far if the run has not reached its last step.

    A run that wrote `final_loss` into summary.json is DONE, whatever the step arithmetic
    says: train_glp.py writes that key only at the end. The step test alone called the
    finished 650M/1B run partial over its last 41 steps of 244,141 (0.017% of D), which
    stamped "in progress" on the figure and plotted D=999,837,696 instead of 1e9.
    """
    if (r.dir / "metrics" / "summary.json").exists():
        s = json.loads((r.dir / "metrics" / "summary.json").read_text())
        if s.get("final_loss") is not None:
            return False
    rows = (r.dir / "metrics" / "train.jsonl").read_text().splitlines()
    last = json.loads(rows[-1])["step"]
    total = -(-r.n_activations // BATCH)  # ceil(D / B)
    if last + 1 >= total - 2:  # finished runs log through step total-2 (0-indexed, last partial batch)
        return False
    r.n_activations = (last + 1) * BATCH
    print(f"[650m] {r.dir.name} unfinished: step {last}/{total}, plotting D_seen={r.n_activations:,}")
    return True


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/flops_vs_loss_650m.png"
    runs = [_load_run(d) for d in RUNS]
    partial = [r.dir.name for r in runs if _seen_if_unfinished(r)]
    # summary.json (n_params/n_blocks) is only written when training ends; the 1B run has
    # the same model block as the 100M d24 (checked by diffing config.yaml), so borrow it.
    ref = {r.n_blocks: r for r in runs if r.n_params}
    for r in runs:
        if r.n_params is None:
            import yaml
            nb = yaml.safe_load((r.dir / "config.yaml").read_text())["model"]["n_blocks"]
            r.n_blocks, r.n_params = nb, ref[nb].n_params
    for r in runs:
        assert r.flops and r.smoothed_loss is not None, f"{r.dir}: missing FLOPs or loss"
        print(f"[650m] {r.dir.name:28s} N={r.n_params:.3g} D={r.n_activations:.3g} "
              f"C={r.flops:.3g} L={r.smoothed_loss:.4f}")
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    print("[flops_vs_loss_650m]", draw_flops_vs_loss(ax, runs))
    if partial:
        ax.text(0.02, 0.02, "in progress: " + ", ".join(partial) + "\n(D = activations seen so far)",
                transform=ax.transAxes, fontsize=7, color=style.SECONDARY, va="bottom")
    print("saved", style.save_fig(fig, Path(out)))


if __name__ == "__main__":
    main()
