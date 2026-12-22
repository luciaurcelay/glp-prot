#!/usr/bin/env python
"""Delta LM Loss, GLP vs SAE -- Luo et al. Table 2, ported to ESM-2.

Luo et al. replace an LLM's residual activations with a reconstruction and report the
increase in the LM's loss. GLP has no encoder, so its "reconstruction" is SDEdit: noise
the real activation to t_start=0.5 and integrate back to 0 in 20 steps (their §3,
"we use t_start = 0.5 and num_steps = 20"). The SAE arm is the released InterPLM SAE's
own encode->decode, at the same layer.

Per arm we report, over the same held-out Swiss-Prot proteins:
  delta     = CE_arm - CE_identity              (Luo et al.'s number)
  pct_lr    = 1 - delta / (CE_zero - CE_identity)  (InterPLM's %Loss-Recovered)
with a paired bootstrap CI per sequence, and the GLP-minus-SAE paired difference.

Two scoring conventions, both run (see `compute_delta_lm_loss`):
  mask_frac=0    InterPLM's fidelity convention: unmasked input, CE over all residues.
  mask_frac=0.15 ESM's training loss: 15% of residues masked, CE on those only.

Residue rows only are replaced (Luo: "all tokens except special tokens"), including the
zero-ablation anchor -- so `zero` is "zero every residue", not InterPLM's "zero the whole
tensor", and %LR here is not numerically InterPLM's published one. The GLP noise is one
seeded draw per batch.

Usage:
  python scripts/delta_lm_loss.py --config configs/esm650m_1b_stream_d24.yaml \
     --eval-dir $GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed \
     --out docs/delta_lm/650m1b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion import sampler  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.eval.loss_recovered import compute_delta_lm_loss  # noqa: E402
from glp_plm.model import GLPDenoiser  # noqa: E402
from run_gate_g2 import load_eval_sequences  # noqa: E402


def boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, size=len(x)).mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(ce: dict) -> dict:
    ce = {k: np.asarray(v, dtype=np.float64) for k, v in ce.items()}
    ok = np.all([np.isfinite(v) for v in ce.values()], axis=0)
    ce = {k: v[ok] for k, v in ce.items()}
    ident, zero = ce["identity"], ce["zero"]
    denom = zero.mean() - ident.mean()
    out = {"n_scored_sequences": int(ok.sum()),
           "ce_mean": {k: float(v.mean()) for k, v in ce.items()}, "arms": {}}
    for k, v in ce.items():
        if k == "identity":
            continue
        d = v - ident
        out["arms"][k] = {"delta": float(d.mean()), "delta_ci95": boot_ci(d),
                          "pct_lr": float(100 * (1 - d.mean() / denom))}
    if "glp" in ce and "sae" in ce:
        diff = ce["glp"] - ce["sae"]
        from scipy.stats import wilcoxon
        out["glp_minus_sae"] = {"delta": float(diff.mean()), "ci95": boot_ci(diff),
                                "glp_better_frac": float((diff < 0).mean()),
                                "wilcoxon_p": float(wilcoxon(diff).pvalue)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", required=True, help=".../swissprot/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--n-sequences", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--t-start", type=float, default=0.5)
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--mask-fracs", default="0,0.15")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt")
    ap.add_argument("--scaler")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(cfg.output_dir) / "checkpoints"
    if os.environ.get("GLP_RUNS_ROOT"):
        ckpt_dir = Path(os.environ["GLP_RUNS_ROOT"]) / Path(cfg.output_dir).name / "checkpoints"
    scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
    mean, std = scaler.mean.to(device).float(), scaler.std.to(device).float()
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt", map_location=device))
    gen = torch.Generator(device=device).manual_seed(args.seed)

    def glp_recon(x: torch.Tensor) -> torch.Tensor:
        z = (x - mean) / std
        z = sampler.sample_on_manifold(lambda a, t: glp(a, t), z, num_steps=args.num_steps,
                                       t_start=args.t_start, generator=gen)
        return z * std + mean

    from interplm.sae.inference import load_sae_from_hf
    plm = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
    sae = load_sae_from_hf(plm, cfg.data.layer).to(device).eval()

    @torch.no_grad()
    def sae_recon(x: torch.Tensor) -> torch.Tensor:
        xn, norms = sae._normalize_input_and_get_norms(x)
        return sae._unnormalize_output(sae.decode(sae.encode(xn)), norms)

    seqs = load_eval_sequences(Path(args.eval_dir), args.split, args.n_sequences, args.seed)
    result = {"config": args.config, "model_name": cfg.data.model_name, "layer": cfg.data.layer,
              "split": args.split, "t_start": args.t_start, "num_steps": args.num_steps,
              "seed": args.seed, "conventions": {}}
    for mf in [float(x) for x in args.mask_fracs.split(",")]:
        r = compute_delta_lm_loss({"glp": glp_recon, "sae": sae_recon}, seqs,
                                  cfg.data.model_name, cfg.data.layer, device,
                                  batch_size=args.batch_size, mask_frac=mf, seed=args.seed)
        s = summarize(r["ce"])
        s["rel_error"] = r["rel_error"]   # ||recon - x|| / ||x||, by masked / unmasked
        result["conventions"][f"mask_{mf:g}"] = s
        (out / f"per_sequence_ce_mask{mf:g}.json").write_text(json.dumps(r["ce"]))
        print(f"== mask_frac={mf:g}  n={s['n_scored_sequences']}  CE identity "
              f"{s['ce_mean']['identity']:.4f}  zero {s['ce_mean']['zero']:.4f}")
        for k, a in s["arms"].items():
            print(f"   {k:5s} delta {a['delta']:+.4f} {a['delta_ci95']}  %LR {a['pct_lr']:.1f}")
        print(f"   rel error ||recon-x||/||x||: {r['rel_error']}")
        if "glp_minus_sae" in s:
            g = s["glp_minus_sae"]
            print(f"   glp-sae {g['delta']:+.4f} {g['ci95']}  glp better on "
                  f"{g['glp_better_frac']:.0%}  p={g['wilcoxon_p']:.2g}", flush=True)
    (out / "delta_lm_loss.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {out / 'delta_lm_loss.json'}")


if __name__ == "__main__":
    main()
