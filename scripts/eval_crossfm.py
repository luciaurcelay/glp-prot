#!/usr/bin/env python
"""Evaluate a trained CrossFM (MMDiT) checkpoint on the held-out eval proteins.

What the checkpoint can be asked is set by how it was trained. The activation branch is a
genuine conditional flow v(z_t, t | tokens). The annotation branch receives CLEAN tokens
and never x_t, against a target g - x0, so copying its input is near-optimal; it was not
trained to infer annotations from an activation. Stage `text` tests that rather than
assuming it. There is no annotation sampler to evaluate.

Stages (each writes metrics/<stage>.* and is skipped on resume if already written):
  loss    Sanity + conditioning value. Activation loss on pool and eval under the training
          t distribution: true tokens vs all-mask vs tokens shuffled across residues, same
          t and eps. The pool's true-token number must reproduce the training log.
  detect  Concept detection. score_c(a) = E_eps[ loss(a | mask) - loss(a | c) ] on a t
          grid (a diffusion classifier), as a per-concept AUC on valid and test. Compared on
          the IDENTICAL residues with a linear probe trained on the pool's labels.
  text    Does the annotation head read the activation? With all-mask input, AUC of its
          output at column c. Also how often it just returns an input token.
  gen     Conditional generation. Euler samples given [c] against real residues of c:
          probe-based concept recovery, and Frechet distance, always with the step count.

The all-mask row is NOT a null condition: it is what 69% of training rows carried, so it
means "no annotation in the vocabulary". `detect` therefore scores c against "nothing
annotated here", which is the question a detector should answer, but it is not CFG.

Model code is loaded by path from the training snapshot (--crossfm-code) so that the exact
class is used, and the state dict is loaded strictly. Needs x_transformers: run it in the
training container, see scripts/launchers/submit_eval_crossfm.sh.
"""
import argparse
import csv
import importlib.util
import json
import os
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy import sparse
from scipy.stats import rankdata, wilcoxon

from glp_plm.data.eval_relabel import load_eval_labels
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval.frechet import frechet_distance

D = 320
VOCAB, CTX = 880, 16
MASK = VOCAB - 1
TIME_SHIFT_ALPHA = 3.0          # sampler.time_shift_alpha in the run's config.yaml
T_GRID = (0.05, 0.1, 0.2, 0.4, 0.7)
T_ANN = 0.5                     # the annotation time, fixed; `loss` measures its effect


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(code_dir: str, ckpt: str, device):
    spec = importlib.util.spec_from_file_location(
        "crossfm_mmdit", Path(code_dir) / "glp_plm" / "model" / "mmdit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # cross_expl block of the run's config.yaml
    model = mod.MMDiTModel(activation_dim=D, vocab_size=VOCAB, context_len=CTX, text_depth=1,
                           image_depth=1, project_hidden=False, dim_modalities=(64, 320),
                           dim_conds=(64, 320), dim_joint_attn=320, depth=3, dim_head=64,
                           heads=8, qk_rmsnorm=True, flash_attn=True, softclamp=False,
                           ff_kwargs={"mult": 2})
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)      # "model" = EMA shadow
    return model.to(device).eval()


#: Which conditioning door the model is fed through; set once in main().
#:   "simplex" — float one-hot (B, S, VOCAB) into `text_simplex_embedder`, the
#:               Dirichlet-FM path the trainer actually used
#:               (`crossfm_trainer.py:363` passes `text_tokens=x_t`, a NOISED simplex
#:               point, never integer ids).
#:   "ids"     — integer ids into `nn.Embedding`, which this checkpoint never trained:
#:               `text_embedder.weight` sits at its init (std 0.9990, EMA-vs-raw
#:               relative 1.4e-05, 50x below every other tensor). Kept only to
#:               reproduce the pre-§67 runs byte for byte.
#: Measured, same (z0, eps, t) on the training store: ids 6.897, simplex 1.185
#: against the training log's loss1 of 1.0320 and 2.097 for predicting zero.
TEXT_DOOR = "simplex"


def text_input(tokens: torch.Tensor) -> torch.Tensor:
    """Integer token ids -> whatever TEXT_DOOR says the model should be fed.

    The model dispatches on `text_tokens.is_floating_point()` (`mmdit.py:863-868`), so
    the dtype IS the door. t_ann is near-irrelevant through the simplex door (loss
    1.184 at 0.5 vs 1.188 at 1.0), so T_ANN is left alone.
    """
    if TEXT_DOOR == "ids":
        return tokens
    return torch.nn.functional.one_hot(tokens.long(), num_classes=VOCAB).float()


@torch.no_grad()
def forward(model, z, t, tokens, t_ann=T_ANN, bs=8192):
    """-> (velocity (N, D), text output (N, CTX, VOCAB) column 0 only is kept by callers)."""
    vs = []
    for i in range(0, z.shape[0], bs):
        zb, tb, kb = z[i:i + bs], t[i:i + bs], text_input(tokens[i:i + bs])
        ann = t_ann[i:i + bs] if torch.is_tensor(t_ann) else torch.full((zb.shape[0],), t_ann, device=zb.device)
        img, _ = model(text_tokens=kb, image=zb, text_mask=None, text_time_cond=ann, image_time_cond=tb)
        vs.append(img.squeeze(1))
    return torch.cat(vs)


@torch.no_grad()
def flow_loss(model, z0, eps, t, tokens, t_ann=T_ANN, bs=8192):
    """Per-row MSE of the activation branch; same (z0, eps, t) across conditions."""
    tb = t.unsqueeze(-1)
    z_t = (1 - tb) * z0 + tb * eps
    return ((forward(model, z_t, t, tokens, t_ann, bs) - (eps - z0)) ** 2).mean(-1)


def tokens_from_csr(L, rows, device):
    out = torch.full((len(rows), CTX), MASK, dtype=torch.long)
    for i, r in enumerate(rows):
        x = L.indices[L.indptr[r]:L.indptr[r + 1]][:CTX]
        if len(x):
            out[i, :len(x)] = torch.from_numpy(x.astype(np.int64))
    return out.to(device)


def single_token(c, n, device):
    out = torch.full((n, CTX), MASK, dtype=torch.long, device=device)
    out[:, 0] = c
    return out


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return [float("nan"), float("nan")]
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


class Data:
    """Standardised eval activations in RAM; the pool preloaded on first use."""

    def __init__(self, a):
        self.a = a
        self.scaler = Scaler.load(Path(a.ckpt).parent / "rep_statistics.pt")
        self.processed = Path(a.eval_processed)
        self.relabel = Path(a.relabel_dir)
        self.split_rows = json.loads((self.relabel / "metadata.json").read_text())["split_rows"]
        with (self.relabel / "proteins.tsv").open() as f:
            self.proteins = list(csv.DictReader(f, delimiter="\t"))
        self.offsets = np.array([int(p["offset"]) for p in self.proteins])
        self.acts, self.labels, self.keep = {}, {}, {}
        self.concepts = None
        self.pool_acts = None
        self.pool_labels = None

    def _std(self, x: np.ndarray) -> torch.Tensor:
        return self.scaler.standardize(torch.from_numpy(x.astype(np.float32)))

    def split(self, s):
        if s not in self.acts:
            start, _ = self.split_rows[s]
            seen, parts = [], []
            for p in self.proteins:
                if p["split"] == s and p["shard"] not in seen:
                    seen.append(p["shard"])
                    parts.append(np.load(self.processed / f"shard_{p['shard']}" / "activations_layer4.npy"))
            arr = np.concatenate(parts)
            L, keep, cs = load_eval_labels(self.relabel, s)
            if arr.shape[0] != L.shape[0]:
                raise ValueError(f"{s}: {arr.shape[0]} activations vs {L.shape[0]} labels")
            self.acts[s], self.labels[s], self.keep[s] = self._std(arr), L, keep
            self.concepts = cs
            log(f"{s}: {arr.shape[0]:,} residues (first row {start:,})")
        return self.acts[s], self.labels[s], self.keep[s]

    def pool(self):
        if self.pool_acts is None:
            d = Path(self.a.pool_dir)
            t0 = time.time()
            self.pool_acts = np.fromfile(d / "esm2_t6_8M" / "layer_4" / "activations.dat",
                                         dtype=np.float16).reshape(-1, D)
            self.pool_labels = sparse.load_npz(d / "concepts" / "selected_min100" / "labels.npz").tocsr()
            if self.pool_acts.shape[0] != self.pool_labels.shape[0]:
                raise ValueError("pool activations and labels differ in rows")
            log(f"pool preloaded: {self.pool_acts.shape} in {time.time() - t0:.0f}s")
        return self.pool_acts, self.pool_labels

    def pool_rows(self, rows) -> torch.Tensor:
        return self._std(self.pool_acts[np.sort(rows)])


def stage_loss(a, m, data, device, out):
    """Conditioning value, generalisation, and the check against the training log."""
    g = np.random.default_rng(a.seed)
    tg = torch.Generator().manual_seed(a.seed)
    res = {}
    pa, pl = data.pool()
    ea, el, ek = data.split("test")
    base = data.split_rows["test"][0]
    for name in ("pool", "test"):
        if name == "pool":
            rows = np.sort(g.choice(pa.shape[0], a.n_loss, replace=False))
            z0, L = data.pool_rows(rows), pl
            pid = None
        else:
            idx = np.flatnonzero(ek)
            rows = np.sort(g.choice(idx, min(a.n_loss, len(idx)), replace=False))
            z0, L = ea[rows], el
            pid = np.searchsorted(data.offsets, rows + base, side="right")
        z0 = z0.to(device)
        n = z0.shape[0]
        # the training distribution: shifted t on the activation path, uniform on the other
        u = torch.rand(n, generator=tg)
        t = (TIME_SHIFT_ALPHA * u / (1 + (TIME_SHIFT_ALPHA - 1) * u)).to(device)
        t_ann = torch.rand(n, generator=tg).to(device)
        eps = torch.randn(n, D, generator=tg).to(device)
        true = tokens_from_csr(L, rows, device)
        losses = dict(
            true=flow_loss(m, z0, eps, t, true, t_ann),
            true_t_ann_fixed=flow_loss(m, z0, eps, t, true, T_ANN),
            mask=flow_loss(m, z0, eps, t, torch.full_like(true, MASK), t_ann),
            shuffled=flow_loss(m, z0, eps, t, true[torch.randperm(n, generator=tg).to(device)], t_ann),
        )
        losses = {k: v.cpu().numpy() for k, v in losses.items()}
        annotated = np.diff(L.indptr)[rows] > 0
        r = dict(n=int(n), annotated_frac=float(annotated.mean()),
                 **{k: float(v.mean()) for k, v in losses.items()})
        r["annotated"] = {k: float(v[annotated].mean()) for k, v in losses.items()}
        r["unannotated"] = {k: float(v[~annotated].mean()) for k, v in losses.items()}
        for other in ("mask", "shuffled"):
            d = losses["true"][annotated] - losses[other][annotated]
            r[f"true_minus_{other}_annotated"] = float(d.mean())
            if pid is not None:     # unit of resampling = protein
                per = [d[pid[annotated] == i].mean() for i in np.unique(pid[annotated])]
                r[f"true_minus_{other}_annotated_ci95"] = boot_ci(per, seed=a.seed)
        tn = t.cpu().numpy()
        r["by_t_annotated_true_minus_mask"] = {
            f"{lo:.1f}-{hi:.1f}": float((losses["true"] - losses["mask"])[annotated & (tn >= lo) & (tn < hi)].mean())
            for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0001))}
        res[name] = r
        log(f"loss {name}: " + json.dumps({k: round(v, 4) for k, v in r.items() if isinstance(v, float)}))
    (out / "loss.json").write_text(json.dumps(res, indent=2))


def concept_list(a, data):
    data.split("test")
    with (data.relabel / "selected_min100" / "concepts.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    keep = [r for r in rows if int(r["valid_residues"]) >= a.min_residues
            and int(r["test_residues"]) >= a.min_residues]
    return keep[:a.max_concepts] if a.max_concepts else keep


def fit_probes(a, data, cs, out):
    """One linear probe per concept, on pool labels only, on standardised activations."""
    from sklearn.linear_model import LogisticRegression
    path = out / "linear_probes.npz"
    if path.exists():
        z = np.load(path)
        return z["coef"], z["intercept"]
    pa, pl = data.pool()
    plc = pl.tocsc()
    g = np.random.default_rng(a.seed)
    coef, inter = np.zeros((len(cs), D), np.float32), np.zeros(len(cs), np.float32)
    t0 = time.time()
    for i, r in enumerate(cs):
        c = int(r["col"])
        pos = plc.indices[plc.indptr[c]:plc.indptr[c + 1]]
        if len(pos) > a.probe_cap:
            pos = g.choice(pos, a.probe_cap, replace=False)
        neg = g.integers(0, pa.shape[0], 2 * a.probe_cap)
        neg = np.setdiff1d(neg, plc.indices[plc.indptr[c]:plc.indptr[c + 1]])
        neg = g.permutation(neg)[:a.probe_cap]
        X = torch.cat([data.pool_rows(pos), data.pool_rows(neg)]).numpy()
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        lr = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(X, y)
        coef[i], inter[i] = lr.coef_[0], lr.intercept_[0]
        if i % 20 == 0:
            log(f"probe {i + 1}/{len(cs)} {r['concept']} ({time.time() - t0:.0f}s)")
    np.savez(path, coef=coef, intercept=inter)
    return coef, inter


def stage_detect(a, m, data, device, out, cs, coef):
    grid = list(T_GRID)
    fields = ["concept", "family", "pool_n_instances", "n_pos_valid", "n_pos_test", "t_selected",
              "auc_test_selected_t", "auc_valid_mean_t", "auc_test_mean_t", "auc_test_linear",
              "auc_valid_linear", "text_auc_test"] + [f"auc_valid_t{t}" for t in grid] + \
             [f"auc_test_t{t}" for t in grid]
    results = {r["concept"]: dict() for r in cs}
    W = torch.from_numpy(coef).to(device)
    for split in ("valid", "test"):
        A, L, keep = data.split(split)
        Lc = L.tocsc()
        g = np.random.default_rng(a.seed + (split == "test"))
        idx = np.flatnonzero(keep)
        neg_all = np.sort(g.choice(idx, a.n_neg, replace=False))
        z_neg = A[neg_all].to(device)
        # eps fixed per (t, k) so the mask baseline on the shared negatives is computed once
        neg_eps, neg_mask = {}, {}
        t0 = time.time()
        mask_tok = torch.full((len(neg_all), CTX), MASK, dtype=torch.long, device=device)
        for ti, t in enumerate(grid):
            for k in range(a.k):
                tg = torch.Generator().manual_seed(a.seed * 1000 + ti * 10 + k)
                neg_eps[ti, k] = torch.randn(len(neg_all), D, generator=tg)
                neg_mask[ti, k] = flow_loss(m, z_neg, neg_eps[ti, k].to(device),
                                            torch.full((len(neg_all),), t, device=device), mask_tok)
        for i, r in enumerate(cs):
            c = int(r["col"])
            all_pos = Lc.indices[Lc.indptr[c]:Lc.indptr[c + 1]]
            all_pos = all_pos[keep[all_pos]]
            pos = np.sort(g.choice(all_pos, min(a.n_pos, len(all_pos)), replace=False))
            neg_ok = torch.from_numpy(~np.isin(neg_all, all_pos))
            z_pos = A[pos].to(device)
            toks = {"pos": single_token(c, len(pos), device), "neg": single_token(c, len(neg_all), device)}
            mask_pos = torch.full_like(toks["pos"], MASK)
            res = results[r["concept"]]
            sum_p, sum_n = np.zeros(len(pos)), np.zeros(int(neg_ok.sum()))
            for ti, t in enumerate(grid):
                sp, sn = np.zeros(len(pos)), np.zeros(int(neg_ok.sum()))
                tp = torch.full((len(pos),), t, device=device)
                tn = torch.full((len(neg_all),), t, device=device)
                for k in range(a.k):
                    tg = torch.Generator().manual_seed(a.seed * 100000 + c * 100 + ti * 10 + k)
                    eps = torch.randn(len(pos), D, generator=tg).to(device)
                    d = flow_loss(m, z_pos, eps, tp, mask_pos) - flow_loss(m, z_pos, eps, tp, toks["pos"])
                    sp += d.cpu().numpy() / a.k
                    d = neg_mask[ti, k] - flow_loss(m, z_neg, neg_eps[ti, k].to(device), tn, toks["neg"])
                    sn += d.cpu().numpy()[neg_ok.numpy()] / a.k
                res[f"auc_{split}_t{t}"] = auc(sp, sn)
                sum_p += sp
                sum_n += sn
            res[f"auc_{split}_mean_t"] = auc(sum_p, sum_n)
            res[f"n_pos_{split}"] = len(pos)
            # linear probe on the identical residues
            lin_p = (z_pos @ W[i]).cpu().numpy()
            lin_n = (z_neg[neg_ok.to(device)] @ W[i]).cpu().numpy()
            res[f"auc_{split}_linear"] = auc(lin_p, lin_n)
            if split == "test":
                # annotation head, all-mask input, near-clean activation, column c: `text`
                res["text_auc_test"] = stage_text_auc(m, z_pos, z_neg[neg_ok.to(device)], c, device)
            if i % 10 == 0:
                log(f"detect {split} {i + 1}/{len(cs)} {r['concept']} ({time.time() - t0:.0f}s) "
                    f"mean_t={res[f'auc_{split}_mean_t']:.3f} linear={res[f'auc_{split}_linear']:.3f}")

    rows = []
    for r in cs:
        x = results[r["concept"]]
        best = max(grid, key=lambda t: x[f"auc_valid_t{t}"])     # chosen on valid, read on test
        rows.append(dict(concept=r["concept"], family=r["family"], pool_n_instances=r["pool_n_instances"],
                         t_selected=best, auc_test_selected_t=x[f"auc_test_t{best}"], **x))
    with (out / "detect.tsv").open("w") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    get = lambda k: np.array([r[k] for r in rows], float)
    s = {k: dict(mean=float(np.nanmean(get(k))), ci95=boot_ci(get(k), seed=a.seed))
         for k in ("auc_test_selected_t", "auc_test_mean_t", "auc_test_linear", "text_auc_test")}
    s["n_concepts"] = len(rows)
    d = get("auc_test_selected_t") - get("auc_test_linear")
    s["crossfm_minus_linear"] = dict(
        mean=float(d.mean()), ci95=boot_ci(d, seed=a.seed), crossfm_wins=int((d > 0).sum()),
        wilcoxon_p=float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d) else None)
    (out / "detect.json").write_text(json.dumps(s, indent=2))
    log("detect: " + json.dumps(s))


@torch.no_grad()
def stage_text_auc(m, z_pos, z_neg, c, device, t=0.05):
    """Output at column c, position 0, from all-mask input. Sign: x0 = c gives v_c near -1."""
    def out(z):
        vals = []
        for i in range(0, z.shape[0], 8192):
            zb = z[i:i + 8192]
            n = zb.shape[0]
            eps = torch.randn_like(zb)
            tt = torch.full((n,), t, device=device)
            zt = (1 - t) * zb + t * eps
            _, txt = m(text_tokens=torch.full((n, CTX), MASK, dtype=torch.long, device=device), image=zt,
                       text_mask=None, text_time_cond=torch.full((n,), T_ANN, device=device),
                       image_time_cond=tt)
            vals.append(-txt[:, 0, c].cpu().numpy())
        return np.concatenate(vals)
    return auc(out(z_pos), out(z_neg))


@torch.no_grad()
def stage_text_copy(a, m, data, device, out):
    """Given real tokens, does position 0 of the head point back at the input token?"""
    A, L, keep = data.split("test")
    g = np.random.default_rng(a.seed)
    annotated = np.flatnonzero((np.diff(L.indptr) > 0) & keep)
    rows = np.sort(g.choice(annotated, min(20000, len(annotated)), replace=False))
    toks = tokens_from_csr(L, rows, device)
    z = A[rows].to(device)
    n = z.shape[0]
    t = torch.full((n,), 0.5, device=device)
    z_t = 0.5 * z + 0.5 * torch.randn_like(z)
    res = {}
    for name, inp in (("true", toks), ("shuffled", toks[torch.randperm(n, device=device)])):
        hits = []
        for i in range(0, n, 8192):
            _, txt = m(text_tokens=text_input(inp[i:i + 8192]), image=z_t[i:i + 8192], text_mask=None,
                       text_time_cond=torch.full((min(8192, n - i),), T_ANN, device=device),
                       image_time_cond=t[i:i + 8192])
            pred = (txt[:, 0, :] - txt[:, 0, :].mean(-1, keepdim=True)).argmin(-1)
            hits.append(pred.cpu())
        pred = torch.cat(hits).to(device)
        res[f"input_{name}"] = dict(returns_its_input=float((pred == inp[:, 0]).float().mean()),
                                    returns_residues_real_label=float((pred == toks[:, 0]).float().mean()))
    (out / "text_copy.json").write_text(json.dumps(res, indent=2))
    log("text copy: " + json.dumps(res))


@torch.no_grad()
def sample(m, c, n, steps, device, seed, bs=8192):
    """Euler from t=1 to t=0 given [c]; c=None means all-mask."""
    tg = torch.Generator().manual_seed(seed)
    z = torch.randn(n, D, generator=tg).to(device)
    toks = single_token(MASK if c is None else c, n, device)
    ts = torch.linspace(1, 0, steps + 1, device=device)
    for s in range(steps):
        v = forward(m, z, ts[s].expand(n), toks, T_ANN, bs)
        z = z + (ts[s + 1] - ts[s]) * v
    return z


def stage_gen(a, m, data, device, out, cs, coef, inter):
    data.split("test")
    A, L, keep = data.split("test")
    Lc = L.tocsc()
    pa, pl = data.pool()
    plc = pl.tocsc()
    g = np.random.default_rng(a.seed)
    W, B = torch.from_numpy(coef).to(device), torch.from_numpy(inter).to(device)
    by_name = {r["concept"]: i for i, r in enumerate(cs)}
    big = sorted((r for r in cs if int(r["test_residues"]) >= a.n_gen),
                 key=lambda r: -int(r["test_residues"]))[:a.max_gen_concepts]
    log(f"gen: {len(big)} concepts with >= {a.n_gen} test residues, {a.steps} Euler steps")
    z_mask = sample(m, None, a.n_gen, a.steps, device, a.seed)
    rows = []
    t0 = time.time()
    for r in big:
        c, i = int(r["col"]), by_name[r["concept"]]
        pos = Lc.indices[Lc.indptr[c]:Lc.indptr[c + 1]]
        pos = pos[keep[pos]]
        real_test = A[g.choice(pos, a.n_gen, replace=False)].to(device)
        pool_pos = plc.indices[plc.indptr[c]:plc.indptr[c + 1]]
        pp = g.choice(pool_pos, min(a.n_gen, len(pool_pos)), replace=False)
        real_pool = data.pool_rows(pp).to(device)
        real_neg = A[g.choice(np.flatnonzero(keep & ~np.isin(np.arange(A.shape[0]), pos)),
                              a.n_gen, replace=False)].to(device)
        z_c = sample(m, c, a.n_gen, a.steps, device, a.seed + c + 1)
        score = lambda x: (x @ W[i] + B[i]).cpu().numpy()
        s = dict(concept=r["concept"], family=r["family"], test_residues=r["test_residues"], steps=a.steps,
                 n=a.n_gen,
                 p_gen_c=float((score(z_c) > 0).mean()), p_gen_mask=float((score(z_mask) > 0).mean()),
                 p_real_test_pos=float((score(real_test) > 0).mean()), p_real_test_neg=float((score(real_neg) > 0).mean()),
                 auc_gen_c_vs_gen_mask=auc(score(z_c), score(z_mask)),
                 auc_real_pos_vs_real_neg=auc(score(real_test), score(real_neg)),
                 auc_gen_c_vs_real_neg=auc(score(z_c), score(real_neg)),
                 fd_gen_vs_pool=frechet_distance(z_c.cpu(), real_pool.cpu()),
                 fd_gen_vs_test=frechet_distance(z_c.cpu(), real_test.cpu()),
                 fd_mask_vs_test=frechet_distance(z_mask.cpu(), real_test.cpu()),
                 fd_pool_vs_test=frechet_distance(real_pool.cpu(), real_test.cpu()))
        rows.append(s)
        log(f"gen {len(rows)}/{len(big)} {r['concept']} ({time.time() - t0:.0f}s) " +
            " ".join(f"{k}={v:.3f}" for k, v in s.items() if isinstance(v, float)))
    if rows:
        with (out / "gen.tsv").open("w") as f:
            w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    # sampler convergence, on the largest few: FD is meaningless without this
    conv = []
    for r in big[:a.conv_concepts]:
        c = int(r["col"])
        pos = Lc.indices[Lc.indptr[c]:Lc.indptr[c + 1]]
        pos = pos[keep[pos]]
        real = A[g.choice(pos, a.n_gen, replace=False)]
        for steps in a.conv_steps:
            z = sample(m, c, a.n_gen, steps, device, a.seed + c + 1)
            conv.append(dict(concept=r["concept"], steps=steps, n=a.n_gen,
                             fd_gen_vs_test=frechet_distance(z.cpu(), real)))
            log(f"conv {conv[-1]}")
    (out / "gen_convergence.json").write_text(json.dumps(conv, indent=2))


def main():
    root = os.environ.get("GLP_DATA_ROOT", f"/gpfs/scratch/bsc70/{os.environ['USER']}/glp-prot-data")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--crossfm-code", required=True, help="training snapshot holding glp_plm/model/mmdit.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-processed", default=f"{root}/uniref50_100m/swissprot/processed")
    ap.add_argument("--relabel-dir", default=f"{root}/swissprot/eval_relabel")
    ap.add_argument("--pool-dir", default=f"{root}/swissprot/pool")
    ap.add_argument("--stages", nargs="+", default=["loss", "detect", "text", "gen"])
    ap.add_argument("--text-door", choices=["simplex", "ids"], default="simplex",
                    help="how the annotation reaches the model. simplex (default, §67): "
                         "float one-hot into text_simplex_embedder, the door the trainer "
                         "used. ids: integer ids into nn.Embedding, which this checkpoint "
                         "never trained -- only to reproduce the pre-§67 runs.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-residues", type=int, default=500, help="in both valid and test")
    ap.add_argument("--max-concepts", type=int, help="pilot: first N by pool instances")
    ap.add_argument("--n-loss", type=int, default=200000)
    ap.add_argument("--n-pos", type=int, default=2000)
    ap.add_argument("--n-neg", type=int, default=10000)
    ap.add_argument("--k", type=int, default=2, help="noise draws per t")
    ap.add_argument("--probe-cap", type=int, default=10000)
    ap.add_argument("--n-gen", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--max-gen-concepts", type=int, default=40)
    ap.add_argument("--conv-concepts", type=int, default=3)
    ap.add_argument("--conv-steps", type=int, nargs="+", default=[50, 200, 1000])
    a = ap.parse_args()

    global TEXT_DOOR
    TEXT_DOOR = a.text_door

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out_dir) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    torch.manual_seed(a.seed)

    t0 = time.time()
    m = load_model(a.crossfm_code, a.ckpt, device)
    log(f"model on {device}: {sum(p.numel() for p in m.parameters()):,} params, strict load OK")
    data = Data(a)
    cs = concept_list(a, data)
    log(f"{len(cs)} concepts at >= {a.min_residues} residues in valid and test")
    (out / "concepts.txt").write_text("\n".join(r["concept"] for r in cs) + "\n")

    if "loss" in a.stages and not (out / "loss.json").exists():
        stage_loss(a, m, data, device, out)
    if "text" in a.stages and not (out / "text_copy.json").exists():
        stage_text_copy(a, m, data, device, out)
    need_probes = ("detect" in a.stages and not (out / "detect.json").exists()) or \
                  ("gen" in a.stages and not (out / "gen_convergence.json").exists())
    if need_probes:
        coef, inter = fit_probes(a, data, cs, out)
    if "detect" in a.stages and not (out / "detect.json").exists():
        stage_detect(a, m, data, device, out, cs, coef)
    if "gen" in a.stages and not (out / "gen_convergence.json").exists():
        stage_gen(a, m, data, device, out, cs, coef, inter)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
