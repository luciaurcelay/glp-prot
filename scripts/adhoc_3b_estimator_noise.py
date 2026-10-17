#!/usr/bin/env python
"""Is step 3B's stopping criterion reading the GLP, or reading its own Monte-Carlo noise?

The criterion in `--stop-criterion glp_patience` compares a sequence's GLP diffusion loss
between rounds. That loss is not a quantity, it is an ESTIMATE: `per_sample_loss` averages
over `--n-repeats` draws of (t, eps), four by default. If the estimator's own spread is of
the same order as the round-to-round change, "the loss failed to improve" means "the dice
came up differently", and the criterion fires on noise while looking exactly like a signal.

The pilot made this concrete: a trajectory reading 0.6315 0.6436 0.6297 0.6434 0.6540
0.6527 wobbles by ~0.01-0.02 per round with no trend, and the loss rose in only 14 of 24
sequences -- which is what a coin flip looks like, not the off-manifold drift the criterion
assumes.

So this measures both sides of the comparison on the SAME activations:
  * estimator SD: re-evaluate one fixed activation set many times, varying only the (t, eps)
    draw, at several --n-repeats values;
  * round-to-round SD: the |delta| between consecutive rounds from the pilot's stop_trace.

If estimator SD >= round-to-round SD, the criterion cannot distinguish a sequence breaking
from a resample, and 3B's null result would be uninterpretable -- indistinguishable from
"the GLP signal is real but we measured it too coarsely". Raising n_repeats is the fix; this
says how far.

Usage (GPU):
  python scripts/adhoc_3b_estimator_noise.py --trace <pilot>/stop_trace.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--run", default=None, help="trained GLP run dir (for ckpt + scaler)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--trace", required=True, help="the pilot's stop_trace.csv")
    ap.add_argument("--n-draws", type=int, default=60,
                    help="independent re-estimates per n_repeats setting")
    ap.add_argument("--repeats-grid", default="4,8,16,32")
    ap.add_argument("--n-seqs", type=int, default=4, help="sequences from the trace to test")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    run = Path(args.run) if args.run else None
    ckpt = args.ckpt or (run / "checkpoints/glp_final.pt" if run else None)
    scal = args.scaler or (run / "checkpoints/rep_statistics.pt" if run else None)
    scaler = Scaler.load(scal).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # ---- the comparison's right-hand side: how much does the loss move per round? ----
    rows = list(csv.DictReader(open(args.trace)))
    by = defaultdict(list)
    for r in rows:
        if r.get("glp_loss"):
            by[r["stop_key"]].append((int(r["round"]), float(r["glp_loss"])))
    deltas, seqs = [], []
    for k, v in by.items():
        v = [l for _, l in sorted(v)]
        deltas += [abs(b - a) for a, b in zip(v, v[1:])]
        seqs.append((k, v))
    deltas = np.array(deltas)
    print(f"[round-to-round] n={len(deltas)} consecutive pairs over {len(by)} sequences")
    print(f"[round-to-round] mean |delta| = {deltas.mean():.5f}, "
          f"median {np.median(deltas):.5f}, SD {deltas.std(ddof=1):.5f}")

    # ---- the left-hand side: the estimator's own spread on FIXED activations ----
    # Real held-out-like sequences: take the pilot's own, via the extractor, so the
    # activations are the same distribution the criterion saw.
    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)
    # the trace has no sequences; use the generated CSV beside it
    gen_csv = next(Path(args.trace).parent.glob("expB_*.csv"))
    gen = list(csv.DictReader(gen_csv.open(newline="")))
    picked = [r["sequence"] for r in gen[:args.n_seqs] if r.get("sequence")]
    print(f"\n[estimator] {len(picked)} sequences, {args.n_draws} independent re-estimates each")
    print(f"{'n_repeats':>10} {'est. SD':>10} {'est. SD / mean|round delta|':>30}")
    grid = [int(x) for x in args.repeats_grid.split(",")]
    out = {}
    for nrep in grid:
        sds = []
        for si, seq in enumerate(picked):
            acts = torch.from_numpy(extractor.extract_single(seq)).float()
            vals = []
            for d in range(args.n_draws):
                g = torch.Generator(device=device).manual_seed(10_000 * si + d)
                vals.append(float(fm.per_sample_loss(
                    model, scaler, acts, n_repeats=nrep, device=device, generator=g).mean()))
            sds.append(float(np.std(vals, ddof=1)))
        sd = float(np.mean(sds))
        out[nrep] = sd
        print(f"{nrep:>10} {sd:>10.5f} {sd / deltas.mean():>30.2f}")

    print("\n=== verdict")
    base = out[grid[0]]
    ratio = base / deltas.mean()
    if ratio >= 0.5:
        print(f"At n_repeats={grid[0]} the estimator's SD is {ratio:.2f}x the mean "
              f"round-to-round change: the criterion is largely reading its own sampling "
              f"noise. 3B must raise --n-repeats before it can be interpreted.")
        need = [n for n, s in out.items() if s / deltas.mean() < 0.25]
        if need:
            print(f"Smallest tested n_repeats with estimator SD < 0.25x signal: {min(need)}")
        else:
            print("No tested n_repeats gets there; the per-round signal may simply be "
                  "absent, which is itself the answer to 3B.")
    else:
        print(f"At n_repeats={grid[0]} the estimator's SD is {ratio:.2f}x the mean "
              f"round-to-round change, so the criterion is mostly reading the sequence, "
              f"not the dice.")


if __name__ == "__main__":
    main()
