#!/usr/bin/env python
"""Two minimal, standalone smoke-test experiments requested mid-session (not part of the
paper, not the validated pipeline — proof-of-concept only):

(A) Manifold-guided steering: does per-step classifier-style guidance on the GRAVY
    meta-neuron (block 3, unit 980 -- feature_index 4820 of the 24-block/500M checkpoint,
    test Spearman rho=0.815, the exact unit behind docs/main.tex's app-continuous table)
    raise that neuron's activation more than plain unguided generation, while the sample
    stays close to the real activation distribution's own scale (a cheap on-manifold
    proxy, not a full FD)?

(B) Meta-neuron activation-pattern clustering: do the winning GLP meta-neurons for
    DIFFERENT Swiss-Prot concepts (from the same checkpoint's probing.json) correlate with
    each other across real held-out proteins in a way that groups by concept family (e.g.
    the numbered Zinc-finger instances, the Domain_* concepts) -- tested directly on
    activation patterns, not on autointerp captions (skips the validation-gated LLM step
    entirely).

Uses the canonical 24-block/500M-activation, ESM-2-8M-host checkpoint throughout
(configs/configs_lucia/esm8m_500m_4096_d24.yaml), the same one behind Table 1 / the
app-continuous appendix table.
"""
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.eval.meta_neurons import meta_neuron_bank
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed

CKPT = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/glp_final.pt"
SCALER = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/rep_statistics.pt"
PROBING_JSON = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24_steering/metrics/probing.json"
EVAL_DIR = "/gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_100m/swissprot/processed"
CONFIG = "configs/configs_lucia/esm8m_500m_4096_d24.yaml"

GRAVY_D_MLP = 1280
GRAVY_FEATURE_INDEX = 4820
GRAVY_BLOCK = GRAVY_FEATURE_INDEX // GRAVY_D_MLP   # 3
GRAVY_UNIT = GRAVY_FEATURE_INDEX % GRAVY_D_MLP      # 980


def _sample_proteins_local(spans, max_n, seed):
    if len(spans) <= max_n:
        return spans.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(spans), max_n, replace=False))
    return spans.iloc[idx].reset_index(drop=True)


def load_model(device):
    from glp_plm.diffusion.scaler import Scaler
    cfg = load_config(CONFIG)
    set_seed(cfg.seed)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(CKPT, map_location=device))
    scaler = Scaler.load(SCALER)
    return cfg, model, scaler


# ---------------------------------------------------------------- (A) guidance ----
def target_activation(model, z_t, t):
    """Grad-enabled read of ONE meta-neuron (block, unit) at the current (z_t, t)."""
    flat, shape = model._flatten(z_t)
    t_emb = model.time_embed(model._prep_t(t, flat.shape[0]))
    x = model.in_proj(flat)
    for i, block in enumerate(model.blocks):
        x, mn = block(x, t_emb, return_meta_neuron=True)
        if i == GRAVY_BLOCK:
            return mn[:, GRAVY_UNIT]
    raise RuntimeError("block index out of range")


def guided_sample(model, z_start, num_steps, guidance_scale, generator=None):
    z = z_start.clone()
    ts = torch.linspace(1.0, 0.0, num_steps + 1, device=z.device)
    for i in range(num_steps):
        t_cur, t_next = ts[i], ts[i + 1]
        with torch.no_grad():
            v = model(z, t_cur)
        z = z + (t_next - t_cur) * v
        if guidance_scale != 0.0:
            z = z.detach().requires_grad_(True)
            act = target_activation(model, z, t_cur)
            grad = torch.autograd.grad(act.sum(), z)[0]
            with torch.no_grad():
                gnorm = grad.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
                znorm = z.flatten(1).norm(dim=1, keepdim=True)
                step_size = (t_cur - t_next).abs()
                z = (z + guidance_scale * step_size * znorm / z[0].numel() ** 0.5
                     * grad / gnorm).detach()
        else:
            z = z.detach()
    return z


def experiment_a(model, device):
    print("\n" + "=" * 70)
    print("(A) MANIFOLD-GUIDED STEERING — GRAVY meta-neuron "
          f"(block {GRAVY_BLOCK}, unit {GRAVY_UNIT}, feature_index {GRAVY_FEATURE_INDEX})")
    print("=" * 70)
    d_in = model.in_proj.in_features
    n_samples = 16
    num_steps = 20
    gen = torch.Generator(device=device).manual_seed(0)
    z_start = torch.randn(n_samples, d_in, device=device, generator=gen)

    results = {}
    for scale in [0.0, 5.0, 20.0, 60.0]:
        z0 = guided_sample(model, z_start, num_steps, scale, generator=gen)
        with torch.no_grad():
            act = target_activation(model, z0, torch.zeros(n_samples, device=device))
            # cheap on-manifold proxy: model's own near-t=0 velocity norm (should be
            # small for a plausible / near-fixed-point sample; large if guidance pushed
            # the sample somewhere the model itself finds surprising)
            v_end = model(z0, torch.full((n_samples,), 0.02, device=device))
            resid = v_end.flatten(1).norm(dim=1).mean().item()
            znorm = z0.flatten(1).norm(dim=1).mean().item()
        results[scale] = dict(mean_target_activation=act.mean().item(),
                              std_target_activation=act.std().item(),
                              mean_residual_velocity_norm=resid,
                              mean_sample_norm=znorm)
        print(f"guidance_scale={scale:>5.1f}  target_act={act.mean().item():+.4f} "
              f"(sd {act.std().item():.4f})  residual_v_norm={resid:.4f}  "
              f"||z||={znorm:.4f}")
    return results


# --------------------------------------------------------- (B) clustering ----
def experiment_b(model, device):
    print("\n" + "=" * 70)
    print("(B) META-NEURON ACTIVATION-PATTERN CLUSTERING")
    print("=" * 70)
    probing = json.load(open(PROBING_JSON))
    glp_rows = [r for r in probing["results"] if r["method"] == "glp"]
    # one row per concept (pick its best-u result if duplicated)
    best = {}
    for r in glp_rows:
        c = r["concept"]
        if c not in best or r["test_auc"] > best[c]["test_auc"]:
            best[c] = r
    concepts = sorted(best, key=lambda c: -best[c]["test_auc"])
    concepts = concepts[:40]  # keep it minimal
    feature_idx = [best[c]["feature_index"] for c in concepts]
    print(f"{len(concepts)} concepts, feature indices: {feature_idx[:10]}...")

    cfg = load_config(CONFIG)
    eval_dir = Path(EVAL_DIR)
    A, _, _ = sl.load_split(eval_dir, "test", cfg.data.layer, n_shards=None)
    A = A.half()
    spans_full = sl.protein_spans(eval_dir, "test", None)
    spans = _sample_proteins_local(spans_full, 400, seed=0)
    from glp_plm.diffusion.scaler import Scaler
    scaler = Scaler.load(SCALER)

    def residue_fn(cat):
        z = scaler.standardize(cat.float())
        return meta_neuron_bank(model, z, 0.5, device=device)

    pooled = []
    batch = 16
    for i in range(0, len(spans), batch):
        chunk = spans.iloc[i:i + batch]
        pieces = [A[int(r.start):int(r.end)] for r in chunk.itertuples()]
        lens = [p.shape[0] for p in pieces]
        cat = torch.cat(pieces, dim=0)
        feats = residue_fn(cat)  # (sum(lens), n_blocks*d_mlp)
        off = 0
        for L in lens:
            pooled.append(feats[off:off + L].mean(dim=0).numpy())
            off += L
    bank = np.stack(pooled)  # (n_protein, n_blocks*d_mlp)
    sub = bank[:, feature_idx]  # (n_protein, n_concepts)

    rho = np.zeros((len(concepts), len(concepts)))
    for i in range(len(concepts)):
        for j in range(len(concepts)):
            rho[i, j] = spearmanr(sub[:, i], sub[:, j]).correlation

    print("\nTop 15 most-correlated DIFFERENT-concept pairs (|rho|, excluding self):")
    pairs = []
    for i in range(len(concepts)):
        for j in range(i + 1, len(concepts)):
            pairs.append((abs(rho[i, j]), concepts[i], concepts[j], rho[i, j]))
    pairs.sort(reverse=True)
    for absval, ci, cj, signed in pairs[:15]:
        print(f"  rho={signed:+.3f}  {ci}  <->  {cj}")

    dist = 1 - np.abs(rho)
    np.fill_diagonal(dist, 0)
    condensed = dist[np.triu_indices(len(concepts), k=1)]
    Z = linkage(condensed, method="average")
    clusters = fcluster(Z, t=0.7, criterion="distance")
    print(f"\nClusters at distance threshold 0.7 (n={len(set(clusters))} clusters):")
    from collections import defaultdict
    groups = defaultdict(list)
    for c, concept in zip(clusters, concepts):
        groups[c].append(concept)
    for cid, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(members) > 1:
            print(f"  cluster {cid} ({len(members)}): {members}")
    singletons = sum(1 for m in groups.values() if len(m) == 1)
    print(f"  ({singletons} singleton concepts, not shown)")
    return dict(concepts=concepts, feature_idx=feature_idx, rho=rho.tolist())


def main():
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    cfg, model, scaler = load_model(device)
    res_a = experiment_a(model, device)
    res_b = experiment_b(model, device)
    out_path = Path("runs/adhoc_scripts/manifold_guidance_clustering_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"guidance": res_a, "clustering": res_b}, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
