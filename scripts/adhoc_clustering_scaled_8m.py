#!/usr/bin/env python
"""Scaled-up clustering smoke test, 8M host: does the family-like clustering seen for
GLP meta-neurons (scripts/adhoc_manifold_guidance_and_clustering.py, 40 concepts) show
up MORE than it would for ESM's own native units, or for InterPLM's SAE -- i.e. is
dense-unit clustering something GLP's generative representation reveals, or would any
representation of these proteins show it? Three representations, same protein pool,
same all-104-concept winning-unit set, same method (Spearman correlation + average-
linkage clustering):

  - GLP meta-neurons (feature_index from probing.json's glp rows)
  - ESM's own FFN/MLP neurons ("raw_mlp" in the probing pipeline -- the most directly
    comparable "individual unit" baseline)
  - InterPLM's released SAE (winning dictionary feature per concept) -- included even
    though it's a dictionary of linear combinations, not a native unit, because SAE
    winning-feature redundancy is the flip side of the paper's falsification test
    (whether the SAE spreads a concept across several features rather than one)

Canonical 24-block/500M checkpoint + its own probing.json (104 concepts, matches
Table 1's 0.897 GLP / 0.876 raw_mlp / 0.842 SAE row).
"""
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.eval.meta_neurons import meta_neuron_bank
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device

CKPT = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/glp_final.pt"
SCALER = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/rep_statistics.pt"
PROBING_JSON = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24_steering/metrics/probing.json"
EVAL_DIR = "/gpfs/scratch/bsc70/bsc070332/glp-prot-data/uniref50_100m/swissprot/processed"
CONFIG = "configs/configs_lucia/esm8m_500m_4096_d24.yaml"
N_PROTEINS = 800
CLUSTER_DIST_THRESHOLD = 0.7


def _sample_proteins_local(spans, max_n, seed):
    if len(spans) <= max_n:
        return spans.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(spans), max_n, replace=False))
    return spans.iloc[idx].reset_index(drop=True)


def best_units_per_concept(probing, method):
    rows = [r for r in probing["results"] if r["method"] == method]
    best = {}
    for r in rows:
        c = r["concept"]
        if c not in best or r["test_auc"] > best[c]["test_auc"]:
            best[c] = r
    return best


def pool_bank(residue_fn, A, spans, batch=16):
    pooled = []
    for i in range(0, len(spans), batch):
        chunk = spans.iloc[i:i + batch]
        pieces = [A[int(r.start):int(r.end)] for r in chunk.itertuples()]
        lens = [p.shape[0] for p in pieces]
        cat = torch.cat(pieces, dim=0)
        feats = residue_fn(cat)
        off = 0
        for L in lens:
            pooled.append(np.asarray(feats[off:off + L]).mean(axis=0))
            off += L
    return np.stack(pooled)


def cluster_report(label, concepts, bank_sub):
    n = len(concepts)
    rho = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            rho[i, j] = spearmanr(bank_sub[:, i], bank_sub[:, j]).correlation
    dist = 1 - np.abs(rho)
    np.fill_diagonal(dist, 0)
    condensed = dist[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method="average")
    clusters = fcluster(Z, t=CLUSTER_DIST_THRESHOLD, criterion="distance")
    groups = defaultdict(list)
    for c, concept in zip(clusters, concepts):
        groups[c].append(concept)
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    singletons = sum(1 for v in groups.values() if len(v) == 1)
    n_in_multi = sum(len(v) for v in multi.values())
    mean_abs_offdiag = (np.abs(rho).sum() - n) / (n * n - n)
    print(f"\n=== {label} ===")
    print(f"{n} concepts, {len(multi)} multi-member clusters "
         f"({n_in_multi}/{n} concepts join one), {singletons} singletons, "
         f"mean|off-diag rho|={mean_abs_offdiag:.4f}")
    for cid, members in sorted(multi.items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"  cluster {cid} ({len(members)}): {members}")
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((abs(rho[i, j]), concepts[i], concepts[j], rho[i, j]))
    pairs.sort(reverse=True)
    print("  top 10 pairs:")
    for absval, ci, cj, signed in pairs[:10]:
        print(f"    rho={signed:+.3f}  {ci}  <->  {cj}")
    return dict(n_concepts=n, n_multi_clusters=len(multi), n_in_multi=n_in_multi,
               n_singletons=singletons, mean_abs_offdiag_rho=float(mean_abs_offdiag),
               clusters={str(k): v for k, v in groups.items()}, rho=rho.tolist())


def main():
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    probing = json.load(open(PROBING_JSON))
    glp_best = best_units_per_concept(probing, "glp")
    mlp_best = best_units_per_concept(probing, "raw_mlp")
    sae_best = best_units_per_concept(probing, "sae")
    concepts = sorted(set(glp_best) & set(mlp_best) & set(sae_best))
    print(f"{len(concepts)} concepts with a glp, raw_mlp, and sae winner "
         f"(of {len(glp_best)} total)")

    # raw_mlp_test_s1.npy was built for n_shards=1 (its filename's "s1" suffix) --
    # match it here so the two representations' row indexing aligns; using the full
    # multi-shard split against a 1-shard mlp cache is what produced empty/garbage
    # slices (RuntimeWarning: Mean of empty slice) the first time this ran.
    N_SHARDS = 1
    cfg = load_config(CONFIG)
    eval_dir = Path(EVAL_DIR)
    A, _, _ = sl.load_split(eval_dir, "test", cfg.data.layer, n_shards=N_SHARDS)
    A = A.half()
    spans_full = sl.protein_spans(eval_dir, "test", N_SHARDS)
    spans = _sample_proteins_local(spans_full, N_PROTEINS, seed=0)
    print(f"pooling over {len(spans)} held-out test proteins")

    from glp_plm.diffusion.scaler import Scaler
    scaler = Scaler.load(SCALER)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(CKPT, map_location=device))

    def glp_residue_fn(cat):
        z = scaler.standardize(cat.float())
        return meta_neuron_bank(model, z, 0.5, device=device)

    glp_bank = pool_bank(glp_residue_fn, A, spans)
    glp_idx = [glp_best[c]["feature_index"] for c in concepts]
    glp_sub = glp_bank[:, glp_idx]

    from glp_plm.eval.baselines import raw_mlp_cached_bank
    mlp_memmap = raw_mlp_cached_bank(eval_dir, sl.split_shards(eval_dir, "test", N_SHARDS),
                                     cfg.data.layer, cfg.data.model_name, device,
                                     eval_dir / "cache" / "raw_mlp_test_s1.npy")

    mlp_pooled = []
    for r in spans.itertuples():
        piece = np.asarray(mlp_memmap[int(r.start):int(r.end)], dtype=np.float32)
        mlp_pooled.append(piece.mean(axis=0))
    mlp_bank = np.stack(mlp_pooled)
    mlp_idx = [mlp_best[c]["feature_index"] for c in concepts]
    mlp_sub = mlp_bank[:, mlp_idx]

    # SAE: derived from the same raw layer-4 residual stream `A` GLP consumes (no
    # separate ESM forward pass needed, unlike raw_mlp). Subset to just the winning
    # dictionary feature per concept at the encode call itself (not post-hoc like
    # glp/raw_mlp above) -- cheap since we only need ~n_concepts of the 10,240 dims.
    from interplm.sae.inference import load_sae_from_hf
    plm_name = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
    sae = load_sae_from_hf(plm_name, cfg.data.layer)
    sae_idx = [sae_best[c]["feature_index"] for c in concepts]

    def sae_residue_fn(cat):
        dev = next(sae.parameters()).device
        chunk = cat.float().to(dev)
        return sae.encode_feat_subset(chunk, sae_idx, normalize_features=True).detach().cpu().numpy()

    sae_sub = pool_bank(sae_residue_fn, A, spans)

    res_glp = cluster_report("GLP meta-neurons (winning unit per concept)", concepts, glp_sub)
    res_mlp = cluster_report("ESM raw_mlp neurons (winning unit per concept)", concepts, mlp_sub)
    res_sae = cluster_report("SAE (winning feature per concept)", concepts, sae_sub)

    print("\n=== head-to-head ===")
    for name, res in [("GLP", res_glp), ("raw_mlp", res_mlp), ("SAE", res_sae)]:
        print(f"{name:<8}{res['n_multi_clusters']} multi-clusters, "
             f"{res['n_in_multi']}/{res['n_concepts']} concepts clustered, "
             f"mean|rho|={res['mean_abs_offdiag_rho']:.4f}")

    out_path = Path("runs/adhoc_scripts/clustering_scaled_8m_glp_vs_sae_vs_rawmlp.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"glp": res_glp, "raw_mlp": res_mlp, "sae": res_sae, "concepts": concepts},
             open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
