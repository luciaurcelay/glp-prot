#!/usr/bin/env python
"""Paper copy of the compute-scaling figure, without a title (the LaTeX caption carries
it): same drawing as glp_plm.experiments.compare.flops_vs_loss, over the 100M + 500M
depth grids plus the 24-block 1B point.

  python scripts/plots/plot_flops_vs_loss.py   ->  docs/figures/flops_vs_loss.png
"""
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.experiments.compare import _load_run, draw_flops_vs_loss

RUNS = ["runs/uniref50_100m_4096_b3", "runs/uniref50_100m_4096_b6",
        "runs/uniref50_100m_4096_b12", "runs/uniref50_100m_4096_b24",
        "runs/uniref50_100m_4096_b42", "runs/uniref50_100m_4096_b48",
        "runs/uniref50_500m_4096_d3", "runs/uniref50_500m_4096",
        "runs/uniref50_500m_4096_d12", "runs/uniref50_500m_4096_d24",
        "runs/esm8m_1b_stream_d24"]  # 1B, 24-block only (streamed, store_mode: stream)


def _finished(d: str) -> bool:
    """A cell still training (b48 at the time of writing) already HAS a run dir and a
    summary.json -- RunLogger writes a git-commit stub at launch -- so existence is not
    the test; final_loss, which train_glp.py writes only at the end, is."""
    p = (Path(os.environ.get("GLP_RUNS_ROOT", "runs")) / Path(d).name
         / "metrics" / "summary.json")
    if not p.exists():
        return False
    return json.loads(p.read_text()).get("final_loss") is not None


RUNS = [d for d in RUNS if _finished(d)]
# runs/uniref50_500m_4096 predates log_config (no config.yaml) and its train store is
# not resolvable from here; D from the run name, as in runs/comparisons/depth_scaling
# (FLOPs 6.28e16 = 6 x 20.9M x 500M).
D_FALLBACK = {"uniref50_500m_4096": 500_000_000}


def main() -> None:
    runs = [_load_run(d) for d in RUNS]
    for r in runs:
        if r.n_activations is None:
            r.n_activations = D_FALLBACK.get(r.dir.name)
        assert r.flops and r.smoothed_loss is not None, f"{r.dir}: missing FLOPs or loss"
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    print("[flops_vs_loss]", draw_flops_vs_loss(ax, runs))
    print("saved", style.save_fig(fig, "docs/figures/flops_vs_loss.png"))


if __name__ == "__main__":
    main()
