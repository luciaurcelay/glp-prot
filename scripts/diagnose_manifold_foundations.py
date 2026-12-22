#!/usr/bin/env python
"""Diagnostics for the foundations of manifold-region discovery (E0 + E2) — run
BEFORE tuning any clustering, to find out whether the inputs those steps rely on
carry the structure they assume.

Four parts (`--part`):

  graph  (CPU) — E2's conditional co-activation graph over neurons. For a range of
         GraphicalLasso alphas: edge density, degree distribution, connected
         components, normalized-Laplacian eigengap, Louvain modularity vs a
         degree-preserving rewired null, split-half (protein-disjoint) replication
         of the partition, what the current pipeline's giant HDBSCAN cluster is,
         and what each Louvain module tracks (amino-acid identity, protein
         identity, Swiss-Prot concepts). Also the plain activation statistics
         (PCA spectrum, per-neuron AA/protein variance share) that bound what any
         clustering can find.

  loss   (GPU) — E0's density signal (the GLP diffusion loss). Test-retest
         reliability of the current estimator vs a low-noise fixed-t one, what the
         loss tracks (AA, protein, norm, position), density-ridge clustering redone
         per block, ambient vs protein-centered, with a random-half control and
         cluster composition; how much loss variance is left after norm + protein;
         synthetic GLP samples (20 vs 1000 sampler steps) vs real.

  topology (GPU) — persistent homology with the EXCESS loss barrier (max interior
         loss minus max endpoint loss, common random numbers), one residue per
         protein, three point sets; each metric rank-normalized and compared with
         random permutations of its own pairwise ranks.

  blocks (GPU) — which GLP block's meta-neurons carry concept information, on the
         VALID split (so block choice never touches test): best-neuron AUC per
         concept, participation ratio, AA/protein variance share, per block.

Writes JSON under <out-dir>/diagnostics/. Exploratory, not confirmatory.
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

AA20 = list("ACDEFGHIKLMNPQRSTVWY")


def log(*a):
    print(f"[diag {time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------- #
#  shared helpers
# --------------------------------------------------------------------------- #
def load_features(path):
    X = np.load(path)["X"].astype(np.float32)
    meta = pd.read_csv(str(path).replace(".npz", "_meta.csv"))
    return X, meta


def residue_annotations(meta: pd.DataFrame, processed: Path, split: str = "test"):
    """Per-row amino acid, relative position, and binary Swiss-Prot concept labels for
    residue-unit rows (protein_id, residue_index), aligned via protein_spans — the same
    row convention load_split / extract_manifold_regions.py use."""
    from scipy import sparse
    from glp_plm.data import swissprot_labels as sl

    spans = sl.protein_spans(processed, split).set_index("accession")
    sub = spans.loc[meta["protein_id"].to_numpy()]
    ridx = meta["residue_index"].to_numpy()
    global_rows = sub["start"].to_numpy() + ridx
    aa = np.array([s[i] for s, i in zip(sub["sequence"].to_numpy(), ridx)])
    rel_pos = ridx / sub["sequence"].str.len().to_numpy()

    split_meta = json.loads((processed / split / "metadata.json").read_text())
    kept = split_meta["indices_of_concepts_to_keep"]
    names = (processed / split / "aa_concepts_columns.txt").read_text().splitlines()
    mats = [sparse.load_npz(processed / f"shard_{i}" / "aa_concepts.npz").tocsr()
            for i in sl.split_shards(processed, split)]
    Y = sparse.vstack(mats).tocsr()[global_rows][:, kept]
    Y = (Y.toarray() > 0).astype(np.int8)
    return aa, rel_pos, Y, names


def eta2(y, groups):
    """Fraction of variance of y explained by group means (correlation ratio)."""
    y = np.asarray(y, dtype=np.float64)
    codes, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    means = np.bincount(inv, weights=y) / n
    ss_between = float((n * (means - y.mean()) ** 2).sum())
    ss_total = float(((y - y.mean()) ** 2).sum())
    return ss_between / ss_total if ss_total > 0 else 0.0


def eta2_columns(Z, groups):
    """eta2 for every column of Z (standardized) at once."""
    codes, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    G = np.zeros((len(codes), Z.shape[1]))
    np.add.at(G, inv, Z)
    means = G / n[:, None]
    mu = Z.mean(0)
    ss_b = (n[:, None] * (means - mu) ** 2).sum(0)
    ss_t = ((Z - mu) ** 2).sum(0)
    return ss_b / np.maximum(ss_t, 1e-12)


def auc_many(score, Y):
    """Rank-based AUC of one score against every column of binary Y."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = Y.sum(0).astype(np.float64)
    n0 = len(score) - n1
    s = r @ Y
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s - n1 * (n1 + 1) / 2) / (n1 * n0)


def describe_score(score, aa, protein, Y, concept_names, min_pos=50):
    """What a per-residue score tracks: AA / protein variance share, top AAs, top concepts."""
    out = {"eta2_aa": eta2(score, aa), "eta2_protein": eta2(score, protein)}
    aa_means = pd.Series(score).groupby(aa).mean().sort_values()
    out["aa_mean_z_high"] = {k: round(float(v), 3) for k, v in aa_means[::-1].head(4).items()}
    out["aa_mean_z_low"] = {k: round(float(v), 3) for k, v in aa_means.head(3).items()}
    ok = Y.sum(0) >= min_pos
    if ok.any():
        auc = auc_many(score, Y[:, ok])
        names = np.array(concept_names)[ok]
        dev = np.abs(auc - 0.5)
        top = np.argsort(-dev)[:5]
        out["top_concepts"] = [{"concept": str(names[i]), "auc": round(float(auc[i]), 3),
                                "n_pos": int(Y[:, ok][:, i].sum())} for i in top]
    return out


def pca_spectrum(Z, k=200):
    """Eigenvalues of the correlation matrix of standardized Z."""
    C = np.cov(Z, rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    ev = np.clip(ev, 0, None)
    cum = np.cumsum(ev) / ev.sum()
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    return {"participation_ratio": pr,
            "n_pc_50pct": int(np.searchsorted(cum, 0.5) + 1),
            "n_pc_80pct": int(np.searchsorted(cum, 0.8) + 1),
            "n_pc_90pct": int(np.searchsorted(cum, 0.9) + 1),
            "top10_var_frac": [round(float(v / ev.sum()), 4) for v in ev[:10]]}


# --------------------------------------------------------------------------- #
#  part: graph
# --------------------------------------------------------------------------- #
def partial_corr_from_cov(emp_cov, alpha):
    from sklearn.covariance import graphical_lasso
    _, prec = graphical_lasso(emp_cov, alpha=alpha, max_iter=200, tol=1e-4)
    d = np.sqrt(np.clip(np.diag(prec), 1e-12, None))
    pc = -prec / np.outer(d, d)
    np.fill_diagonal(pc, 0.0)
    return pc


def laplacian_spectrum(W, k=40):
    deg = W.sum(1)
    iso = deg <= 0
    d = np.where(iso, 1.0, 1.0 / np.sqrt(np.where(iso, 1.0, deg)))
    L = np.eye(len(W)) - (d[:, None] * W * d[None, :])
    ev = np.sort(np.linalg.eigvalsh(L))[:k]
    gaps = np.diff(ev)
    # ignore the leading zero block (components/isolated nodes) when picking a gap
    n_zero = int((ev < 1e-6).sum())
    start = max(n_zero, 1)
    best = int(np.argmax(gaps[start - 1:]) + start) if len(gaps) >= start else n_zero
    return {"n_zero_eigs": n_zero, "eigenvalues": [round(float(v), 4) for v in ev],
            "largest_gap_after_k": best, "largest_gap": round(float(gaps[best - 1]), 4)
            if best >= 1 else None}


def to_nx(W):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(len(W)))
    iu = np.triu_indices(len(W), 1)
    w = W[iu]
    nz = w > 0
    G.add_weighted_edges_from(zip(iu[0][nz], iu[1][nz], w[nz]))
    return G


def louvain(G, seed=0, resolution=1.0):
    import networkx as nx
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    q = nx.community.modularity(G, comms, weight="weight", resolution=resolution)
    labels = np.full(G.number_of_nodes(), -1)
    for ci, c in enumerate(sorted(comms, key=len, reverse=True)):
        labels[list(c)] = ci
    return labels, float(q)


def rewired_null_q(G, n_rep=3, seed=0):
    """Louvain modularity on degree-preserving rewired graphs (edge weights permuted)."""
    import networkx as nx
    rng = np.random.default_rng(seed)
    qs = []
    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    for r in range(n_rep):
        H = nx.Graph(G)
        nswap = 2 * H.number_of_edges()
        nx.double_edge_swap(H, nswap=nswap, max_tries=nswap * 20, seed=int(seed + r))
        for (u, v), w in zip(H.edges(), rng.permutation(weights)):
            H[u][v]["weight"] = float(w)
        qs.append(louvain(H, seed=r)[1])
    return qs


def graph_stats(W):
    import networkx as nx
    n = len(W)
    A = W > 0
    deg = A.sum(1)
    n_edges = int(A.sum() // 2)
    G = to_nx(W)
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    w = W[np.triu_indices(n, 1)]
    w = w[w > 0]
    return G, {"n_edges": n_edges, "density": n_edges / (n * (n - 1) / 2),
               "degree_median": float(np.median(deg)), "degree_max": int(deg.max()),
               "n_isolated": int((deg == 0).sum()), "n_components": len(comps),
               "giant_component": comps[0] if comps else 0,
               "component_sizes_top5": comps[:5],
               "abs_pc_quantiles": [round(float(q), 4) for q in
                                    np.quantile(w, [0.5, 0.9, 0.99])] if len(w) else []}


def run_graph(args, out_dir):
    from sklearn.metrics import adjusted_rand_score
    from glp_plm.eval import manifold_regions as mr

    X, meta = load_features(args.features)
    log(f"features {X.shape} from {args.features}")
    aa, rel_pos, Y, cnames = residue_annotations(meta, Path(args.processed))
    protein = meta["protein_id"].to_numpy()
    if args.center_protein:   # remove each protein's mean: graph of within-protein co-activation
        X = X - pd.DataFrame(X).groupby(protein).transform("mean").to_numpy(dtype=np.float32)
    Z = (X - X.mean(0)) / np.maximum(X.std(0), 1e-8)
    res = {"features": args.features, "n_rows": int(X.shape[0]), "n_neurons": int(X.shape[1]),
           "n_proteins": int(len(np.unique(protein))), "center_protein": bool(args.center_protein)}

    # --- activation statistics (bound on what any clustering can find) ---
    std = X.std(0)
    res["activation"] = {
        "n_near_constant_neurons": int((std < 1e-3 * np.median(std)).sum()),
        "pca": pca_spectrum(Z),
        "neuron_eta2_aa_quantiles": [round(float(q), 3) for q in
                                     np.quantile(eta2_columns(Z, aa), [0.1, 0.5, 0.9])],
        "neuron_eta2_protein_quantiles": [round(float(q), 3) for q in
                                          np.quantile(eta2_columns(Z, protein), [0.1, 0.5, 0.9])],
    }
    corr = np.corrcoef(Z, rowvar=False)
    offd = np.abs(corr[np.triu_indices(len(corr), 1)])
    res["activation"]["abs_marginal_corr_quantiles"] = [round(float(q), 3) for q in
                                                        np.quantile(offd, [0.5, 0.9, 0.99])]
    res["marginal_corr_laplacian"] = laplacian_spectrum(np.abs(corr) - np.eye(len(corr)))
    log("activation stats", json.dumps(res["activation"]))

    emp_cov = np.cov(Z, rowvar=False)
    alphas = [float(a) for a in args.alphas.split(",")]
    res["alpha_sweep"] = {}
    louvain_by_alpha = {}
    pc_by_alpha = {}
    for a in alphas:
        t0 = time.time()
        try:
            pc = partial_corr_from_cov(emp_cov, a)
        except Exception as e:  # noqa: BLE001
            log(f"alpha={a} failed: {e}")
            res["alpha_sweep"][str(a)] = {"error": str(e)}
            continue
        W = np.abs(pc)
        G, st = graph_stats(W)
        st["fit_seconds"] = round(time.time() - t0, 1)
        st["laplacian"] = laplacian_spectrum(W)
        if st["n_edges"] > 0:
            labels, q = louvain(G, seed=0)
            labels2, q2 = louvain(G, seed=1)
            sizes = np.bincount(labels[labels >= 0])
            st["louvain"] = {"modularity": q, "n_communities": int(len(sizes)),
                             "sizes_top10": sorted(sizes.tolist(), reverse=True)[:10],
                             "n_communities_ge5": int((sizes >= 5).sum()),
                             "seed_ari": float(adjusted_rand_score(labels, labels2))}
            louvain_by_alpha[a] = labels
            pc_by_alpha[a] = pc
        log(f"alpha={a}: {json.dumps({k: v for k, v in st.items() if k != 'laplacian'})}")
        log(f"   laplacian zeros={st['laplacian']['n_zero_eigs']} gap_after_k="
            f"{st['laplacian']['largest_gap_after_k']} gap={st['laplacian']['largest_gap']}")
        res["alpha_sweep"][str(a)] = st
        (out_dir / f"diag_graph_{args.tag}.json").write_text(json.dumps(res, indent=2))

    ref = args.ref_alpha if args.ref_alpha in louvain_by_alpha else \
        (min(louvain_by_alpha, key=lambda x: abs(x - args.ref_alpha)) if louvain_by_alpha else None)
    if ref is None:
        log("no usable graph; stopping")
        return
    res["ref_alpha"] = ref
    W = np.abs(pc_by_alpha[ref])
    G, _ = graph_stats(W)

    # --- modularity vs degree-preserving null ---
    log(f"rewired null at alpha={ref} ...")
    null_q = rewired_null_q(G, n_rep=args.null_reps)
    res["modularity_vs_null"] = {"real": res["alpha_sweep"][str(ref)]["louvain"]["modularity"],
                                 "rewired": null_q}
    log(f"modularity real={res['modularity_vs_null']['real']:.4f} null={null_q}")

    # --- split-half replication (protein-disjoint halves) ---
    rng = np.random.default_rng(0)
    prots = np.unique(protein)
    half = set(rng.choice(prots, len(prots) // 2, replace=False))
    m1 = np.array([p in half for p in protein])
    halves = []
    for m in (m1, ~m1):
        Zh = Z[m]
        Zh = (Zh - Zh.mean(0)) / np.maximum(Zh.std(0), 1e-8)
        for a_h in (ref, ref * 1.1, ref * 1.25, ref * 1.5):   # half data can be non-SPD at ref
            try:
                pch = partial_corr_from_cov(np.cov(Zh, rowvar=False), a_h)
                break
            except Exception as e:  # noqa: BLE001
                log(f"split-half alpha={a_h:.3f} failed ({e}); raising alpha")
        Gh, sth = graph_stats(np.abs(pch))
        sth["alpha_used"] = a_h
        lab, q = louvain(Gh, seed=0)
        halves.append((pch, lab, q, sth))
    iu = np.triu_indices(len(W), 1)
    res["split_half"] = {
        "edge_weight_corr": float(np.corrcoef(halves[0][0][iu], halves[1][0][iu])[0, 1]),
        "louvain_ari": float(adjusted_rand_score(halves[0][1], halves[1][1])),
        "modularity": [halves[0][2], halves[1][2]],
        "n_edges": [halves[0][3]["n_edges"], halves[1][3]["n_edges"]],
        "alpha_used": [halves[0][3]["alpha_used"], halves[1][3]["alpha_used"]],
    }
    log("split-half", json.dumps(res["split_half"]))

    # --- what the current pipeline (spectral 10D + HDBSCAN mcs=10) produces ---
    emb = mr.graph_embedding(pc_by_alpha[ref], n_components=10)
    hd = mr.run_hdbscan(emb, min_cluster_size=10)
    deg = (W > 0).sum(1)
    strength = W.sum(1)
    big = max(hd.sizes, key=hd.sizes.get) if hd.sizes else None
    cur = {"n_clusters": hd.n_clusters, "sizes": hd.sizes, "noise_fraction": hd.noise_fraction}
    if big is not None:
        inb = hd.labels == big
        cur["giant_cluster"] = {
            "size": int(inb.sum()),
            "degree_median_in_vs_out": [float(np.median(deg[inb])), float(np.median(deg[~inb]))],
            "strength_median_in_vs_out": [float(np.median(strength[inb])),
                                          float(np.median(strength[~inb]))],
            "ari_vs_louvain": float(adjusted_rand_score(hd.labels, louvain_by_alpha[ref])),
            "embedding_spread_in_vs_out": [float(emb[inb].std(0).mean()),
                                           float(emb[~inb].std(0).mean()) if (~inb).any() else None],
        }
    res["current_pipeline_at_ref"] = cur
    log("current pipeline", json.dumps(cur)[:600])

    # --- what each Louvain module tracks ---
    labels = louvain_by_alpha[ref]
    mods = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) < 5:
            continue
        score = Z[:, idx].mean(1)
        d = describe_score(score, aa, protein, Y, cnames)
        d.update({"module": int(c), "size": int(len(idx)),
                  "within_mean_abs_pc": float(W[np.ix_(idx, idx)].sum() / max(len(idx) * (len(idx) - 1), 1))})
        mods.append(d)
    res["modules_at_ref"] = mods
    for d in mods[:15]:
        log(f"module {d['module']} size={d['size']} eta2_aa={d['eta2_aa']:.2f} "
            f"eta2_prot={d['eta2_protein']:.2f} top={d.get('top_concepts', [{}])[0]}")
    (out_dir / f"diag_graph_{args.tag}.json").write_text(json.dumps(res, indent=2))
    log(f"wrote {out_dir / f'diag_graph_{args.tag}.json'}")


# --------------------------------------------------------------------------- #
#  GLP helpers (loss / topology / blocks parts)
# --------------------------------------------------------------------------- #
def load_glp(config, ckpt):
    import torch
    from glp_plm.config import load_config
    from glp_plm.diffusion.scaler import Scaler
    from glp_plm.model import GLPDenoiser

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(config)
    scaler = Scaler.load(Path(ckpt).parent / "rep_statistics.pt").to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model, scaler, device


def loss_fixed_t(model, scaler, device, acts, ts, n_eps, seed, shared_eps=False, bs=16384):
    """(len(ts), n) flow-matching MSE at each FIXED t, averaged over n_eps noise draws.
    shared_eps=True uses one noise vector per draw for every row (common random
    numbers — for comparing points along a path with the noise held fixed)."""
    import torch
    from glp_plm.diffusion import flow_matching as fm

    with torch.no_grad():
        z0_all = scaler.standardize(torch.as_tensor(acts).float().to(device))
        n, d = z0_all.shape
        out = torch.zeros(len(ts), n)
        for ti, t in enumerate(ts):
            g = torch.Generator(device=device).manual_seed(seed * 100_003 + ti)
            for _ in range(n_eps):
                eps_all = (torch.randn(1, d, device=device, generator=g).expand(n, d) if shared_eps
                           else torch.randn(n, d, device=device, generator=g))
                for s in range(0, n, bs):
                    z0, eps = z0_all[s:s + bs], eps_all[s:s + bs]
                    tt = torch.full((z0.shape[0],), float(t), device=device)
                    pred = model(fm.interpolate(z0, eps, tt), tt)
                    out[ti, s:s + bs] += ((pred - fm.velocity_target(z0, eps)) ** 2).mean(-1).cpu()
            out[ti] /= n_eps
    return out.numpy()


def zavg(L, ref_mean, ref_std):
    """Per-t z-score against a real-data reference, averaged over t (the density score)."""
    return ((L - ref_mean[:, None]) / ref_std[:, None]).mean(0)


def residualize(loss, lognorm, protein):
    """Remove a cubic fit on log-norm, then protein means. Returns (after_norm, within)."""
    x = (lognorm - lognorm.mean()) / lognorm.std()
    B = np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)
    coef, *_ = np.linalg.lstsq(B, loss, rcond=None)
    r_norm = loss - B @ coef
    means = pd.Series(r_norm).groupby(protein).transform("mean").to_numpy()
    return r_norm, r_norm - means


def cluster_composition(labels, idx, aa, protein, top=8):
    comp = []
    sizes = pd.Series(labels[labels >= 0]).value_counts()
    for c, sz in sizes.head(top).items():
        m = idx[labels == c]
        aa_c = pd.Series(aa[m]).value_counts(normalize=True)
        comp.append({"size": int(sz), "n_proteins": int(len(np.unique(protein[m]))),
                     "top_protein_frac": round(float(pd.Series(protein[m]).value_counts(normalize=True).iloc[0]), 3),
                     "top_aa": str(aa_c.index[0]), "top_aa_frac": round(float(aa_c.iloc[0]), 3)})
    n_multi = 0
    for c in sizes.index:
        m = idx[labels == c]
        if len(np.unique(protein[m])) >= 10 and \
                pd.Series(protein[m]).value_counts(normalize=True).iloc[0] < 0.5:
            n_multi += 1
    return comp, n_multi


# --------------------------------------------------------------------------- #
#  part: loss (E0 density signal)
# --------------------------------------------------------------------------- #
def run_loss(args, out_dir):
    import torch
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_mutual_info_score
    from glp_plm.diffusion import flow_matching as fm
    from glp_plm.diffusion import sampler as smp
    from glp_plm.eval import manifold_regions as mr

    model, scaler, device = load_glp(args.config, args.ckpt)
    raw, meta = load_features(args.rawh_features)
    aa, rel_pos, Y, cnames = residue_annotations(meta, Path(args.processed))
    protein = meta["protein_id"].to_numpy()
    raw_t = torch.from_numpy(raw)
    res = {"rawh_features": args.rawh_features, "n_rows": len(raw)}
    out_path = out_dir / f"diag_loss_{args.tag}.json"
    log(f"rows={len(raw)} device={device}")

    def current_loss(n_repeats, seed):
        g = torch.Generator(device=device).manual_seed(seed)
        return fm.per_sample_loss(model, scaler, raw_t, n_repeats=n_repeats, device=device,
                                  generator=g).numpy()

    # --- 1. reliability: current estimator vs fixed-t ---
    rel = {}
    for nr in (4, 32):
        a, b = current_loss(nr, 1), current_loss(nr, 2)
        rel[f"current_nrep{nr}"] = {"pearson": float(np.corrcoef(a, b)[0, 1]),
                                    "median_split_agreement": float(
                                        ((a <= np.median(a)) == (b <= np.median(b))).mean())}
    ts = [float(t) for t in args.t_grid.split(",")]
    A = loss_fixed_t(model, scaler, device, raw, ts, args.n_eps, seed=11)
    B = loss_fixed_t(model, scaler, device, raw, ts, args.n_eps, seed=12)
    L_t = (A + B) / 2
    ref_mean, ref_std = L_t.mean(1), L_t.std(1)
    lowA, lowB, loss = zavg(A, ref_mean, ref_std), zavg(B, ref_mean, ref_std), zavg(L_t, ref_mean, ref_std)
    rel["fixed_t"] = {str(t): {"pearson": float(np.corrcoef(A[i], B[i])[0, 1]),
                               "mean_loss": float(A[i].mean())} for i, t in enumerate(ts)}
    rel["fixed_t_zavg"] = {"pearson": float(np.corrcoef(lowA, lowB)[0, 1]),
                           "median_split_agreement": float(
                               ((lowA <= np.median(lowA)) == (lowB <= np.median(lowB))).mean())}
    rel["between_t_spearman"] = pd.DataFrame(L_t.T, columns=[str(t) for t in ts]).corr(
        method="spearman").round(3).to_dict()
    res["reliability"] = rel
    log("reliability", json.dumps({k: v for k, v in rel.items() if k != "between_t_spearman"}))
    np.savez_compressed(out_dir / f"diag_loss_lownoise_{args.tag}.npz", loss_z=loss, per_t=L_t,
                        t_grid=np.array(ts), ref_mean=ref_mean, ref_std=ref_std)

    # --- 2. what the loss tracks, and what is left after norm + protein ---
    std_z = scaler.standardize(raw_t.float().to(device)).cpu().numpy()
    lognorm = np.log(np.linalg.norm(std_z, axis=1))
    r_norm, within = residualize(loss, lognorm, protein)
    rA_norm, withinA = residualize(lowA, lognorm, protein)
    rB_norm, withinB = residualize(lowB, lognorm, protein)
    var = float(loss.var())
    res["loss_tracks"] = {
        **describe_score(loss, aa, protein, Y, cnames, min_pos=200),
        "spearman_vs_std_norm": float(pd.Series(loss).corr(pd.Series(lognorm), method="spearman")),
        "spearman_vs_rel_position": float(pd.Series(loss).corr(pd.Series(rel_pos), method="spearman")),
        "per_t_eta2_protein": {str(t): eta2(L_t[i], protein) for i, t in enumerate(ts)},
    }
    res["variance_decomposition"] = {
        "frac_explained_by_norm": 1 - float(r_norm.var()) / var,
        "frac_explained_by_protein_after_norm": eta2(r_norm, protein) * float(r_norm.var()) / var,
        "frac_within_protein_residual": float(within.var()) / var,
        "reliability_after_norm": float(np.corrcoef(rA_norm, rB_norm)[0, 1]),
        "reliability_within_protein_residual": float(np.corrcoef(withinA, withinB)[0, 1]),
        "within_residual_tracks": describe_score(within, aa, protein, Y, cnames, min_pos=200),
    }
    log("loss tracks", json.dumps(res["loss_tracks"])[:700])
    log("variance decomposition", json.dumps(res["variance_decomposition"])[:900])
    out_path.write_text(json.dumps(res, indent=2))

    # --- 3. density-ridge clustering per block, ambient vs protein-centered ---
    rng = np.random.default_rng(0)
    res["ridges"] = {}
    for fpath in args.ridge_features.split(","):
        Xm, meta_m = load_features(fpath)
        assert (meta[["protein_id", "residue_index"]].to_numpy() ==
                meta_m[["protein_id", "residue_index"]].to_numpy()).all(), "row misalignment"
        btag = Path(fpath).stem.replace("manifold_regions_", "")
        Zm = (Xm - Xm.mean(0)) / np.maximum(Xm.std(0), 1e-8)
        Zw = Zm - pd.DataFrame(Zm).groupby(protein).transform("mean").to_numpy()
        Zw = Zw / np.maximum(Zw.std(0), 1e-8)
        for space, Zs in (("ambient", Zm), ("within_protein", Zw)):
            pca = PCA(n_components=args.pca_dim, random_state=0).fit(Zs)
            P = pca.transform(Zs)
            entry = {"pca_var_explained": float(pca.explained_variance_ratio_.sum()),
                     "pc_eta2_aa_top5": [round(float(v), 3) for v in eta2_columns(P[:, :5], aa)],
                     "pc_eta2_protein_top5": [round(float(v), 3) for v in eta2_columns(P[:, :5], protein)]}
            dens = within if space == "within_protein" else r_norm
            typical = dens <= np.median(dens)
            rand = np.zeros(len(dens), bool)
            rand[rng.choice(len(dens), int(typical.sum()), replace=False)] = True
            n_sub = min(args.ridge_max_rows, int(typical.sum()))
            for mname, mask in (("typical_half", typical), ("random_half", rand)):
                idx = rng.choice(np.where(mask)[0], n_sub, replace=False)
                hd = mr.run_hdbscan(P[idx], min_cluster_size=50, min_samples=10)
                comp, n_multi = cluster_composition(hd.labels, idx, aa, protein)
                keep = hd.labels >= 0
                e = {"n_clusters": hd.n_clusters, "noise_fraction": round(hd.noise_fraction, 3),
                     "largest_frac": round(max(hd.sizes.values()) / n_sub, 3) if hd.sizes else 0,
                     "n_multi_protein_clusters": n_multi, "clusters": comp}
                if hd.n_clusters > 1:
                    e["ami_vs_aa"] = float(adjusted_mutual_info_score(aa[idx][keep], hd.labels[keep]))
                    e["ami_vs_protein"] = float(adjusted_mutual_info_score(protein[idx][keep], hd.labels[keep]))
                entry[mname] = e
                log(f"ridges {btag}/{space}/{mname}: k={e['n_clusters']} noise={e['noise_fraction']} "
                    f"largest={e['largest_frac']} multi_protein={n_multi} ami_aa={e.get('ami_vs_aa')}")
            res["ridges"][f"{btag}/{space}"] = entry
            out_path.write_text(json.dumps(res, indent=2))

    # --- 4. synthetic GLP samples vs real (boundary-of-typicality premise) ---
    from sklearn.neighbors import NearestNeighbors
    ref_idx = rng.choice(len(raw), min(20000, len(raw) // 2), replace=False)
    held = np.setdiff1d(np.arange(len(raw)), ref_idx)
    held = rng.choice(held, min(args.n_synthetic, len(held)), replace=False)
    nn = NearestNeighbors(n_neighbors=1).fit(std_z[ref_idx])
    d_real = nn.kneighbors(std_z[held])[0][:, 0]
    res["synthetic"] = {"real_heldout": {
        "loss_z_quantiles": [round(float(q), 3) for q in np.quantile(loss[held], [0.1, 0.5, 0.9])],
        "nn_dist_median": float(np.median(d_real)),
        "norm_median": float(np.median(np.linalg.norm(std_z[held], axis=1)))}}
    for steps in (20, 1000):
        g = torch.Generator(device=device).manual_seed(5)
        z_start = torch.randn(args.n_synthetic, std_z.shape[1], device=device, generator=g)
        with torch.no_grad():
            zs = smp.sample(model, z_start, num_steps=steps, t_start=1.0)
        raw_s = scaler.destandardize(zs).cpu().numpy()
        Ls = loss_fixed_t(model, scaler, device, raw_s, ts, args.n_eps, seed=13)
        ls = zavg(Ls, ref_mean, ref_std)
        zs_np = zs.cpu().numpy()
        d_syn = nn.kneighbors(zs_np)[0][:, 0]
        res["synthetic"][f"steps{steps}"] = {
            "loss_z_quantiles": [round(float(q), 3) for q in np.quantile(ls, [0.1, 0.5, 0.9])],
            "frac_above_real_p90": float((ls > np.quantile(loss, 0.9)).mean()),
            "nn_dist_median": float(np.median(d_syn)),
            "nn_dist_ratio_vs_real": float(np.median(d_syn) / np.median(d_real)),
            "norm_median": float(np.median(np.linalg.norm(zs_np, axis=1)))}
        log(f"synthetic steps={steps}: {res['synthetic'][f'steps{steps}']}")
    log(f"real held-out: {res['synthetic']['real_heldout']}")
    out_path.write_text(json.dumps(res, indent=2))
    log(f"wrote {out_path}")


# --------------------------------------------------------------------------- #
#  part: topology (E0 persistent homology, corrected)
# --------------------------------------------------------------------------- #
def _h1_persistence(upper_vals, n, iu):
    from glp_plm.eval import manifold_regions as mr
    D = np.zeros((n, n))
    D[iu] = upper_vals
    D = D + D.T
    h1 = mr.persistent_homology_from_distance(D, maxdim=1)["diagrams"][1]
    h1 = np.array(h1) if len(h1) else np.zeros((0, 2))
    return np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.array([])


def run_topology(args, out_dir):
    import torch
    from scipy.spatial.distance import pdist, squareform
    from glp_plm.eval import manifold_regions as mr

    model, scaler, device = load_glp(args.config, args.ckpt)
    raw, meta = load_features(args.rawh_features)
    protein = meta["protein_id"].to_numpy()
    ts = [float(t) for t in args.t_grid.split(",")]
    rng = np.random.default_rng(args.seed)
    ref = raw[rng.choice(len(raw), min(10000, len(raw)), replace=False)]
    L_ref = loss_fixed_t(model, scaler, device, ref, ts, 4, seed=31)
    ref_mean, ref_std = L_ref.mean(1), L_ref.std(1)

    def point_set(kind, seed):
        r = np.random.default_rng(seed)
        prots = r.choice(np.unique(protein), min(args.max_points, len(np.unique(protein))), replace=False)
        idx = [r.choice(np.where(protein == p)[0]) for p in prots]   # one residue per protein
        return raw[idx]

    fr = np.linspace(0, 1, args.n_interp + 2)
    res = {"max_points": args.max_points, "n_interp": args.n_interp, "t_grid": ts,
           "note": ("distances rank-normalized per metric; null = random permutation of the "
                    "same pairwise ranks (same distribution, no geometry)")}
    for kind, seed in (("real", 0), ("real", 1), ("real", 2)):
        pts = point_set(kind, seed)
        n = len(pts)
        iu = np.triu_indices(n, 1)
        paths = (pts[iu[0]][:, None, :] * (1 - fr)[None, :, None] +
                 pts[iu[1]][:, None, :] * fr[None, :, None]).reshape(-1, pts.shape[1])
        log(f"topology {kind}/seed{seed}: {n} points, {len(iu[0])} pairs, {len(paths)} path points")
        Lp = zavg(loss_fixed_t(model, scaler, device, paths, ts, args.n_eps, seed=41, shared_eps=True),
                  ref_mean, ref_std).reshape(len(iu[0]), len(fr))
        ends = np.maximum(Lp[:, 0], Lp[:, -1])
        excess = np.clip(Lp[:, 1:-1].max(1) - ends, 0, None)
        mats = {}
        for name, vals in (("excess_barrier", excess), ("max_barrier_old", Lp.max(1))):
            D = np.zeros((n, n))
            D[iu] = vals
            D = D + D.T
            if name == "max_barrier_old":
                np.fill_diagonal(D, 0)
            mats[name] = D
        std_pts = scaler.standardize(torch.from_numpy(pts).float().to(device)).cpu().numpy()
        mats["euclidean_rawh"] = squareform(pdist(std_pts))
        entry = {"endpoint_loss_median": float(np.median(Lp[:, 0])),
                 "excess_quantiles": [round(float(q), 3) for q in np.quantile(excess, [0.5, 0.9, 0.99])],
                 "frac_pairs_zero_excess": float((excess == 0).mean())}
        for name, D in mats.items():
            # rank-normalize so persistence is comparable across metrics and to the null
            vals = D[iu]
            ranks = (np.argsort(np.argsort(vals)) + 1) / len(vals)
            h1_real = _h1_persistence(ranks, n, iu)
            null_top = []
            prng = np.random.default_rng(100 + seed)
            for _ in range(args.null_perms):
                h = _h1_persistence(prng.permutation(ranks), n, iu)
                null_top.append(float(h[0]) if len(h) else 0.0)
            top = float(h1_real[0]) if len(h1_real) else 0.0
            entry[name] = {"h1_count": int(len(h1_real)),
                           "h1_top5_rank_persistence": [round(float(p), 4) for p in h1_real[:5]],
                           "null_top_quantiles": [round(float(q), 4) for q in np.quantile(null_top, [0.5, 0.95])],
                           "p_top_vs_null": float((np.array(null_top) >= top).mean()),
                           "n_bars_above_null95": int((h1_real > np.quantile(null_top, 0.95)).sum())}
        log(f"  {json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'h0_summary'}) for k, v in entry.items()})[:900]}")
        res[f"{kind}_seed{seed}"] = entry
        (out_dir / f"diag_topology_{args.tag}.json").write_text(json.dumps(res, indent=2))
    log(f"wrote {out_dir / f'diag_topology_{args.tag}.json'}")


# --------------------------------------------------------------------------- #
#  part: blocks (which GLP block carries concept information — on VALID, not test)
# --------------------------------------------------------------------------- #
def run_blocks(args, out_dir):
    import torch
    from scipy.stats import rankdata
    from glp_plm.data import swissprot_labels as sl
    from glp_plm.eval.meta_neurons import meta_neuron_bank

    model, scaler, device = load_glp(args.config, args.ckpt)
    processed = Path(args.processed)
    spans = sl.protein_spans(processed, "valid")
    rng = np.random.default_rng(args.seed)
    spans = spans.iloc[np.sort(rng.choice(len(spans), args.n_proteins, replace=False))]
    shard_ids = sl.split_shards(processed, "valid")
    arrs = [np.load(processed / f"shard_{i}" / "activations_layer4.npy", mmap_mode="r") for i in shard_ids]
    offsets = np.cumsum([0] + [a.shape[0] for a in arrs])
    rows, meta_rows = [], []
    for _, r in spans.iterrows():
        for g in range(r["start"], r["end"]):
            s = np.searchsorted(offsets, g, side="right") - 1
            rows.append(np.asarray(arrs[s][g - offsets[s]]))
        meta_rows += [{"protein_id": r["accession"], "residue_index": k} for k in range(r["end"] - r["start"])]
    raw = np.stack(rows).astype(np.float32)
    meta = pd.DataFrame(meta_rows)
    aa, _, Y, cnames = residue_annotations(meta, processed, "valid")
    protein = meta["protein_id"].to_numpy()
    log(f"valid split: {len(spans)} proteins, {len(raw)} residues")

    z0 = scaler.standardize(torch.from_numpy(raw).to(device))
    bank = None
    for k in range(args.n_noise):
        g = torch.Generator(device=device).manual_seed(1000 + k)
        b = meta_neuron_bank(model, z0, args.u, device=device, generator=g).numpy()
        bank = b if bank is None else bank + b
    bank /= args.n_noise
    d_mlp = model.cfg.d_mlp
    # protein-disjoint halves: pick each concept's best neuron (and its sign) on half A,
    # report its AUC on half B — so "which protein" can't inflate the score
    prots = np.unique(protein)
    half_a = np.isin(protein, rng.choice(prots, len(prots) // 2, replace=False))
    is_aa = np.array([c.startswith("amino_acid") for c in cnames])
    ok = (Y[half_a].sum(0) >= args.min_pos) & (Y[~half_a].sum(0) >= args.min_pos)
    Yk = Y[:, ok].astype(np.float64)
    non_aa = ~is_aa[ok]

    def auc_matrix(X, Yb):
        R = rankdata(X, axis=0)
        n1 = Yb.sum(0)
        n0 = len(Yb) - n1
        return (R.T @ Yb - n1 * (n1 + 1) / 2) / (n1 * n0)       # (neurons, concepts)

    res = {"u": args.u, "n_noise": args.n_noise, "n_proteins": int(len(spans)), "n_rows": int(len(raw)),
           "n_concepts": int(ok.sum()), "n_concepts_non_aa": int(non_aa.sum()),
           "criterion": "best neuron per concept picked on protein half A, AUC reported on half B",
           "blocks": {}}
    for blk in range(model.cfg.n_blocks):
        X = bank[:, blk * d_mlp:(blk + 1) * d_mlp]
        Z = (X - X.mean(0)) / np.maximum(X.std(0), 1e-8)
        auc_a = auc_matrix(X[half_a], Yk[half_a])
        auc_b = auc_matrix(X[~half_a], Yk[~half_a])
        dev = np.abs(auc_a - 0.5)
        best = dev.argmax(0)
        sign = np.sign(auc_a[best, np.arange(auc_a.shape[1])] - 0.5)
        held = 0.5 + sign * (auc_b[best, np.arange(auc_b.shape[1])] - 0.5)
        ev = np.clip(np.linalg.eigvalsh(np.cov(Z, rowvar=False)), 0, None)
        res["blocks"][blk] = {
            "heldout_best_auc_non_aa": float(held[non_aa].mean()),
            "heldout_best_auc_aa": float(held[~non_aa].mean()) if (~non_aa).any() else None,
            "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
            "neuron_eta2_aa_median": float(np.median(eta2_columns(Z, aa))),
            "neuron_eta2_protein_median": float(np.median(eta2_columns(Z, protein))),
        }
        log(f"block {blk}: {res['blocks'][blk]}")
    out = out_dir / f"diag_blocks_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    log(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["graph", "loss", "topology", "blocks"], required=True)
    ap.add_argument("--features", help="(graph) meta-neuron extraction npz (residue unit)")
    ap.add_argument("--rawh-features", help="(loss/topology) rawh extraction npz")
    ap.add_argument("--processed", required=True, help="Swiss-Prot processed dir (for AA/labels)")
    ap.add_argument("--config")
    ap.add_argument("--ckpt")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # graph
    ap.add_argument("--alphas", default="0.1,0.24,0.4,0.6,0.8")
    ap.add_argument("--ref-alpha", type=float, default=0.24)
    ap.add_argument("--null-reps", type=int, default=3)
    ap.add_argument("--center-protein", action="store_true",
                    help="(graph) subtract each protein's mean activation before fitting")
    # loss / topology
    ap.add_argument("--t-grid", default="0.05,0.1,0.2,0.3,0.5,0.7,0.9")
    ap.add_argument("--n-eps", type=int, default=8)
    ap.add_argument("--ridge-features", help="(loss) comma-separated meta-neuron npz files, row-aligned to rawh")
    ap.add_argument("--pca-dim", type=int, default=50)
    ap.add_argument("--ridge-max-rows", type=int, default=15000)
    ap.add_argument("--n-synthetic", type=int, default=2000)
    ap.add_argument("--max-points", type=int, default=150)
    ap.add_argument("--n-interp", type=int, default=7)
    ap.add_argument("--null-perms", type=int, default=50)
    # blocks
    ap.add_argument("--n-proteins", type=int, default=80)
    ap.add_argument("--u", type=float, default=0.9)
    ap.add_argument("--n-noise", type=int, default=2)
    ap.add_argument("--min-pos", type=int, default=30)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    {"graph": run_graph, "loss": run_loss, "topology": run_topology, "blocks": run_blocks}[args.part](args, out_dir)


if __name__ == "__main__":
    main()
