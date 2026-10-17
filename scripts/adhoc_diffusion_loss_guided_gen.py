#!/usr/bin/env python
"""Does the manifold-guided steering experiments' output actually sit closer to GLP's
learned manifold once decoded and RE-EMBEDDED, or does the effect wash out the way the
canonical diffmean+SDEdit correction's does (paper_draft/main.tex abstract: "it does
return a steered activation to GLP's learned manifold --- but only in isolation:
re-embedding the sequences steering actually produces, the correction no longer helps")?

Re-embeds every finished sequence from both adhoc guided-generation result files
(runs/adhoc_scripts/guided_generation_{gravy,diffmean}_results.json) through ESM-2-8M at
the same layer GLP was trained on, then scores each with GLP's own flow-matching loss
(scripts/run_steering.py's `diffusion_loss`, n_repeats averaged, then mean-pooled over
residues) -- the same "on-manifold-ness" metric and re-embedding convention used
throughout run_steering.py (e.g. its t_start pilot, line ~1915).

Lower loss = GLP finds the re-embedded activation more plausible under its own model.
"""
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from run_steering import diffusion_loss
from glp_plm.config import load_config
from glp_plm.data.activation_extractor import ActivationExtractor
from glp_plm.diffusion.scaler import Scaler
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device

CKPT = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/glp_final.pt"
SCALER = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/rep_statistics.pt"
CONFIG = "configs/configs_lucia/esm8m_500m_4096_d24.yaml"
N_REPEATS = 4

RESULT_FILES = [
    "runs/adhoc_scripts/guided_generation_gravy_results.json",
    "runs/adhoc_scripts/guided_generation_diffmean_results.json",
    "runs/adhoc_scripts/guided_generation_scaled_n40_results.json",
    "runs/adhoc_scripts/guided_generation_scaled_charge_n40_results.json",
    "runs/adhoc_scripts/guided_generation_scaled_instability_n40_results.json",
]


def main():
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    cfg = load_config(CONFIG)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(CKPT, map_location=device))
    scaler = Scaler.load(SCALER).to(device)
    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)

    import statistics as st
    all_out = {}
    for rf in RESULT_FILES:
        path = Path(rf)
        if not path.exists():
            print(f"[skip] {rf} not found")
            continue
        rows = json.load(open(path))
        print(f"\n=== {rf} ({len(rows)} sequences) ===")
        by_arm = {}
        for r in rows:
            g = torch.Generator(device=device).manual_seed(hash((r["arm"], r["id"])) % 2**31)
            acts = torch.from_numpy(extractor.extract_single(r["seq"])).float()
            dloss = float(diffusion_loss(model, scaler, acts, n_repeats=N_REPEATS,
                                         device=device, generator=g).mean())
            r["diffusion_loss"] = dloss
            by_arm.setdefault(r["arm"], []).append(dloss)
            print(f"[{r['arm']}] id={r['id']:>2} diffusion_loss={dloss:.4f}  "
                 f"(gravy delta {r['delta']:+.3f}, degenerate={r['degenerate']})")
        print(f"--- {rf} summary ---")
        for arm, losses in by_arm.items():
            print(f"{arm}: n={len(losses)}  mean_diffusion_loss={st.mean(losses):.4f}  "
                 f"stdev={st.pstdev(losses):.4f}")
        all_out[rf] = rows

    out_path = Path("runs/adhoc_scripts/guided_generation_diffusion_loss.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(all_out, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
