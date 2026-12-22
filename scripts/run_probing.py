#!/usr/bin/env python
"""1-D probing: GLP meta-neurons vs SAE vs raw-layer vs raw-MLP (PLAN §6.5, W3).

Deliverable 2. Trains on the eval store's *valid* split (5-fold CV inside gives the
val AUC used for selection) and reports TEST AUC on the disjoint *test* split.

GLP candidate pool spans the `u` grid, exactly as the released probe pools over
(layer, u) and selects by val AUC — so `u` is never selected on test (D9).
Baselines get the identical candidate budget (top-k) and identical subsampling.

`glp_rand` is the UNTRAINED control: the same architecture at initialization, probed
through the identical pipeline. GLP searches n_blocks*d_mlp*|u_grid| candidates (92,160 at
24 blocks x 1280) against the SAE's 10,240, so a win could in principle come from the
search budget plus validation selection rather than from anything the model learned. Only
the random-init arm can separate those, and it is cheap: run it with
`--methods glp,glp_rand,sae`, which also re-derives the trained numbers in the same job so
the comparison is internal rather than against a stored run.
"""
import argparse
import gc
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.eval import baselines as bl
from glp_plm.eval import probing_1d as pr
from glp_plm.eval import probing_f1 as pf
from glp_plm.eval.meta_neurons import meta_neuron_bank
from glp_plm.experiments import RunLogger, make_report
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed



_ROT_CACHE: dict = {}


def _rotate_bank(Ftr, Fte, method, seed, group_width):
    """Rotate the candidate bank within contiguous column groups (--rotate-basis).

    Each group's span is preserved exactly and its basis is destroyed, so a single-unit
    probe on the rotated bank is asking "does ANY direction in this subspace separate the
    concept?" rather than "does one of the model's own coordinates?". A result that
    survives this is a statement about the subspace, not about meta-neurons.

    The rotation is drawn once per (method, width) and reused for every concept and for
    both splits: a per-concept or per-split draw would let selection chase the draw.
    """
    n_cols = Ftr.shape[1]
    w = min(group_width, n_cols)
    key = (method, n_cols, w, seed)
    if key not in _ROT_CACHE:
        rng = np.random.default_rng(seed + 1_000_003 * (hash(method) % 997))
        mats = []
        for start in range(0, n_cols, w):
            k = min(w, n_cols - start)
            q, r = np.linalg.qr(rng.standard_normal((k, k)))
            mats.append((q * np.sign(np.diag(r))).astype(np.float32))  # Haar-correct
        _ROT_CACHE[key] = mats
        print(f"[probing] --rotate-basis: {method} bank {n_cols} cols -> "
              f"{len(mats)} groups of <={w}, seed {seed}", flush=True)
    mats = _ROT_CACHE[key]
    out_tr, out_te = np.empty_like(Ftr), np.empty_like(Fte)
    for gi, q in enumerate(mats):
        sl = slice(gi * w, gi * w + q.shape[0])
        out_tr[:, sl] = Ftr[:, sl] @ q
        out_te[:, sl] = Fte[:, sl] @ q
    return out_tr, out_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", help="…/swissprot/processed (labeled eval store). Default: "
                                        "config data.eval_dir, else <output_dir>/swissprot/processed")
    ap.add_argument("--ckpt", help="GLP checkpoint (default <output_dir>/checkpoints/glp_final.pt)")
    ap.add_argument("--scaler", help="rep_statistics.pt (default <output_dir>/checkpoints/rep_statistics.pt)")
    ap.add_argument("--concepts", help="frozen_concepts.json; default = all qualifying")
    ap.add_argument("--max-pos", type=int, default=3000, help="cap positives per concept")
    ap.add_argument("--neg-per-pos", type=float, default=1.0)
    ap.add_argument("--min-pos", type=int, default=100, help="skip concepts below this in either split")
    ap.add_argument("--metric", choices=["auc", "f1"], default="auc",
                    help="auc = GLP protocol (PLAN §6.5); f1 = InterPLM domain-adjusted F1 (D5)")
    ap.add_argument("--methods", default=",".join(bl.METHODS),
                    help="any of " + ",".join(bl.METHODS) + ",glp_rand (untrained control)")
    ap.add_argument("--random-init-seed", type=int, default=1234,
                    help="init seed for the glp_rand control; recorded in every row")
    ap.add_argument("--metrics-suffix", default="",
                    help="suffix for probing{,_partial}.json(l) so a control run does not "
                         "overwrite the headline run's metrics in the same run dir")
    ap.add_argument("--max-concepts", type=int, help="cap concepts (smoke tests)")
    ap.add_argument("--probe-noise-seed", type=int, default=None, metavar="SEED",
                    help="CONTROL: give the TRAINED glp arm its own noise generator for "
                         "the (t, eps) draw meta_neuron_bank takes. The bank is a function "
                         "of one random draw, so the probing features are stochastic; "
                         "varying this seed and nothing else isolates how much of the "
                         "margin is the draw. Left unset the arm uses the global RNG "
                         "seeded by cfg.seed, which is what every run so far did -- do not "
                         "set it to reproduce those.")
    ap.add_argument("--rotate-basis", type=int, default=None, metavar="SEED",
                    help="CONTROL: apply a fixed random orthogonal rotation to the "
                         "candidate bank, within contiguous groups of "
                         "--rotate-group-width columns, before unit selection. The "
                         "rotation preserves each group's SPAN and destroys its BASIS, "
                         "so comparing against an unrotated run asks whether the "
                         "neuron/feature basis is privileged or whether any direction in "
                         "the same subspace would do. The same rotation is used for every "
                         "concept and for train and test, or selection would be fitting "
                         "noise.")
    ap.add_argument("--rotate-group-width", type=int, default=1280,
                    help="--rotate-basis only: columns per rotation group. The default "
                         "matches d_mlp, so for GLP a group is exactly one block; the "
                         "SAE's 10,240 features are cut into groups of the same width so "
                         "both arms get the same construction. Rotating within groups is "
                         "a WEAKER perturbation than a full rotation, so AUC surviving it "
                         "is the stronger evidence that the basis does not matter.")
    ap.add_argument("--n-shards-per-split", type=int,
                    help="use only the first N shards of each split (bounds the raw_mlp cache)")
    ap.add_argument("--restart", action="store_true", help="ignore any saved partial results")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--train-manifest", help="train_manifest.json for the leakage check "
                                             "(default: config data.store_dir, else "
                                             "<output_dir>/train_store)/train_manifest.json")
    ap.add_argument("--skip-leakage-check", action="store_true",
                    help="skip the train/eval leakage assertion (PLAN §7 ⚠ FAIRNESS) — "
                         "only for legacy runs predating train_manifest.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.output_dir)
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)
    # Eval store precedence: CLI --eval-dir > config data.eval_dir (reuse a shared,
    # model+layer-keyed store) > per-run <output_dir>/swissprot/processed default.
    if args.eval_dir:
        processed = Path(args.eval_dir)
    elif cfg.data.eval_dir:
        processed = resolve_config_data_dir(cfg.data.eval_dir)
    else:
        processed = resolve_storage_dir(out, "swissprot", "GLP_DATA_ROOT", symlink=False) / "processed"
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    # ---- leakage gate (PLAN §7 ⚠ FAIRNESS) — fail fast, before any expensive work ----
    sl.leakage_gate(cfg, out, processed, args.train_manifest, args.skip_leakage_check)

    # ---- data ----
    ns = args.n_shards_per_split
    binz = args.metric == "auc"          # F1 needs domain-instance indices
    A_tr, Y_tr, names = sl.load_split(processed, "valid", cfg.data.layer, n_shards=ns, binarize=binz)
    A_te, Y_te, _ = sl.load_split(processed, "test", cfg.data.layer, n_shards=ns, binarize=binz)
    # Keep the resident copies in fp16 and standardize only the per-concept subsample.
    # Holding raw+standardized float32 for both splits is ~3.2 GB of steady state,
    # which OOMs alongside everything else on a 16 GB machine.
    A_tr, A_te = A_tr.half(), A_te.half()
    gc.collect()
    print(f"[probing] valid {tuple(A_tr.shape)}  test {tuple(A_te.shape)}  concepts {len(names)}",
          flush=True)

    # Same-protein negative-sampling control (probing_1d.balanced_indices) — a unit
    # shouldn't be able to win a concept by recognizing protein identity/family
    # instead of localizing the motif within a protein that has it.
    protein_id_tr = sl.residue_protein_ids(processed, "valid", ns)
    protein_id_te = sl.residue_protein_ids(processed, "test", ns)
    assert len(protein_id_tr) == A_tr.shape[0] and len(protein_id_te) == A_te.shape[0], \
        "protein_id/activation row mismatch (docs/INTERPLM_MAP.md alignment contract)"

    # The scaler + GLP checkpoint are only needed for the "glp" method; load them lazily
    # so raw_layer/raw_mlp/sae-only runs work before any GLP is trained (e.g. the 650M
    # layer pilot, docs/plan_650m_scaling.md stage 1).
    model = None
    scaler = None
    if "glp" in methods:
        from glp_plm.diffusion.scaler import Scaler
        scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
        model = GLPDenoiser(cfg.model).to(device).eval()
        model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt", map_location=device))
    # The untrained control. Constructed under its own manual_seed so the init is
    # reproducible, and deliberately NOT given the checkpoint. It still uses the trained
    # run's scaler: standardization is a property of the DATA, not of the model, and
    # feeding the control unstandardized inputs would handicap it for the wrong reason.
    rand_model = None
    if "glp_rand" in methods:
        from glp_plm.diffusion.scaler import Scaler
        if scaler is None:
            scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
        gen_state = torch.random.get_rng_state()
        torch.manual_seed(args.random_init_seed)
        rand_model = GLPDenoiser(cfg.model).to(device).eval()
        # Restore the global RNG so adding this arm cannot perturb the noise draws the
        # trained arm makes -- that is what lets `glp` reproduce the headline run exactly.
        torch.random.set_rng_state(gen_state)
        print(f"[probing] glp_rand: untrained GLPDenoiser, init seed {args.random_init_seed}")

    sae = None
    if "sae" in methods:
        from interplm.sae.inference import load_sae_from_hf
        plm = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
        sae = load_sae_from_hf(plm, cfg.data.layer)
    mlp_tr = mlp_te = None
    if "raw_mlp" in methods:
        tag = f"s{ns}" if ns else "all"
        for split, holder in (("valid", "tr"), ("test", "te")):
            shards = sl.split_shards(processed, split, ns)
            bank = bl.raw_mlp_cached_bank(processed, shards, cfg.data.layer, cfg.data.model_name,
                                          device, processed / "cache" / f"raw_mlp_{split}_{tag}.npy")
            if holder == "tr":
                mlp_tr = bank
            else:
                mlp_te = bank
        assert mlp_tr.shape[0] == A_tr.shape[0], "raw_mlp/activation row mismatch (valid)"
        assert mlp_te.shape[0] == A_te.shape[0], "raw_mlp/activation row mismatch (test)"

    # ---- concept list ----
    # --concepts, else <eval-dir>/frozen_concepts.json if present, else all qualifying.
    concepts_json = Path(args.concepts) if args.concepts else processed / "frozen_concepts.json"
    if concepts_json.exists():
        sel = json.loads(concepts_json.read_text())
        concepts = sel["all_qualifying"]
        headline = {h["concept"] for h in sel["headline"]}
    else:
        concepts, headline = list(names), set()
    concepts = [c for c in concepts
                if (Y_tr[c] > 0).sum() >= args.min_pos and (Y_te[c] > 0).sum() >= args.min_pos]
    if args.max_concepts:
        concepts = concepts[:args.max_concepts]
    print(f"[probing] probing {len(concepts)} concepts x {len(methods)} methods")

    # The control draws its probing noise from its own generator, so its draws neither
    # consume nor perturb the global stream the trained arm uses.
    # Generator must live on the same device as the noise it fills (meta_neuron_bank calls
    # torch.randn(..., device=device, generator=generator), which rejects a CPU generator
    # on a CUDA device).
    # Own generator for the trained arm's noise draw, so --probe-noise-seed varies the
    # draw and nothing else (cfg.seed also drives the residue subsample, which would
    # confound the two). None keeps the historical behaviour: the global RNG.
    probe_noise_gen = (torch.Generator(device=device).manual_seed(args.probe_noise_seed)
                       if args.probe_noise_seed is not None else None)
    if probe_noise_gen is not None:
        print(f"[probing] --probe-noise-seed {args.probe_noise_seed}: trained glp arm "
              "uses its own (t, eps) generator")

    rand_gen = (torch.Generator(device=device).manual_seed(args.random_init_seed + 1)
                if rand_model else None)

    u_grid = list(cfg.probing.u_grid)
    # F1 fixes the probing time (conservative for GLP: no selection over u, unlike AUC).
    # u=0.9 is GLP's released default and won 88/104 concepts under AUC.
    u_fixed = max(u_grid)
    DIMS = {"glp": cfg.model.n_blocks * cfg.model.d_mlp,
            "glp_rand": cfg.model.n_blocks * cfg.model.d_mlp, "sae": 10240,
            "raw_layer": cfg.model.activation_dim, "raw_mlp": 1280}

    def bank(method, split, rows, cols):
        """(len(rows), len(cols)) float32 features for arbitrary row indices."""
        A = A_tr if split == "valid" else A_te
        if method in ("glp", "glp_rand"):
            z = scaler.standardize(A[rows].float())
            m = model if method == "glp" else rand_model
            g = None if method == "glp" else rand_gen
            f = meta_neuron_bank(m, z, u_fixed, device=device, generator=g).numpy()
        elif method == "sae":
            f = bl.sae_bank(sae, A[rows].float()).numpy()
        elif method == "raw_layer":
            f = A[rows].float().numpy()
        elif method == "raw_mlp":
            M = mlp_tr if split == "valid" else mlp_te
            f = np.asarray(M[rows], dtype=np.float32)
        else:
            raise ValueError(method)
        return f[:, cols]


    # Resumable: each (concept, method) is appended as it finishes, so a crash or
    # interruption costs one probe, not the whole sweep.
    run = RunLogger(out)
    run.log_config(cfg)
    suffix = ("" if args.metric == "auc" else f"_{args.metric}") + args.metrics_suffix
    partial = run.metrics_dir / f"probing_partial{suffix}.jsonl"
    results = []
    if partial.exists() and not args.restart:
        results = [json.loads(l) for l in partial.read_text().splitlines() if l.strip()]
        print(f"[probing] resuming: {len(results)} (concept, method) probes already done")
    done = {(r["concept"], r["method"]) for r in results}

    for ci, concept in enumerate(concepts, 1):
        todo = [m for m in methods if (concept, m) not in done]
        if not todo:
            continue
        y_tr_full = Y_tr[concept].to_numpy().astype(int)
        y_te_full = Y_te[concept].to_numpy().astype(int)
        i_tr = pr.balanced_indices(y_tr_full, args.max_pos, args.neg_per_pos, seed=cfg.seed,
                                   protein_id=protein_id_tr)
        i_te = pr.balanced_indices(y_te_full, args.max_pos, args.neg_per_pos, seed=cfg.seed + 1,
                                   protein_id=protein_id_te)
        y_tr, y_te = y_tr_full[i_tr], y_te_full[i_te]

        if args.metric == "f1":
            # F1 is prevalence-sensitive -> evaluate on the FULL split, streamed.
            # Candidates are still picked with the same top-k budget on the subsample.
            for method in todo:
                allc = np.arange(DIMS[method])
                sub = bank(method, "valid", i_tr, allc)
                cand = pr.topk_filter(sub, (y_tr > 0).astype(int), cfg.probing.topk)
                del sub; gc.collect()
                res = pf.run_concept_f1(
                    lambda sp, r, c, _m=method: bank(_m, sp, r, c),
                    A_tr.shape[0], A_te.shape[0], y_tr_full, y_te_full,
                    cand, concept, method,
                    u=u_fixed if method in ("glp", "glp_rand") else None)
                res_d = res.to_dict(); res_d["headline"] = concept in headline
                results.append(res_d)
                with open(partial, "a") as f:
                    f.write(json.dumps(res_d) + "\n")
                gc.collect()
                if device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
            best = {r["method"]: round(r["test_f1"], 3) for r in results if r["concept"] == concept}
            print(f"[probing] ({ci}/{len(concepts)}) {concept[:44]:<44} {best}", flush=True)
            continue

        a_tr, a_te = A_tr[i_tr].float(), A_te[i_te].float()   # subsample -> float32
        for method in todo:
            if method in ("glp", "glp_rand"):
                # pool candidates across the u grid; selection happens on val
                m = model if method == "glp" else rand_model
                g = rand_gen if method == "glp_rand" else probe_noise_gen
                z_tr, z_te = scaler.standardize(a_tr), scaler.standardize(a_te)
                btr = torch.cat([meta_neuron_bank(m, z_tr, u, device=device, generator=g)
                                 for u in u_grid], dim=1)
                bte = torch.cat([meta_neuron_bank(m, z_te, u, device=device, generator=g)
                                 for u in u_grid], dim=1)
                Ftr, Fte = btr.numpy(), bte.numpy()
                del btr, bte, z_tr, z_te
            elif method == "sae":
                Ftr = bl.sae_bank(sae, a_tr).numpy()
                Fte = bl.sae_bank(sae, a_te).numpy()
            elif method == "raw_layer":
                Ftr, Fte = a_tr.numpy(), a_te.numpy()
            elif method == "raw_mlp":
                Ftr = np.asarray(mlp_tr[i_tr], dtype=np.float32)
                Fte = np.asarray(mlp_te[i_te], dtype=np.float32)
            else:
                raise ValueError(method)

            if args.rotate_basis is not None:
                Ftr, Fte = _rotate_bank(Ftr, Fte, method, args.rotate_basis,
                                        args.rotate_group_width)

            res = pr.probe_concept(Ftr, y_tr, Fte, y_te, concept, method,
                                   topk=cfg.probing.topk, seed=cfg.probing.seed, n_jobs=args.n_jobs)
            if method in ("glp", "glp_rand"):
                width = Ftr.shape[1] // len(u_grid)
                res.u = u_grid[res.feature_index // width]
                res.feature_index = int(res.feature_index % width)
            res_d = res.to_dict(); res_d["headline"] = concept in headline
            if method == "glp_rand":
                res_d["random_init_seed"] = args.random_init_seed
            results.append(res_d)
            with open(partial, "a") as f:        # checkpoint immediately
                f.write(json.dumps(res_d) + "\n")
            del Ftr, Fte                          # release the bank before the next method
            gc.collect()
        del a_tr, a_te
        gc.collect()
        # PyTorch's MPS allocator caches freed blocks; over 100+ concepts that cache
        # grows until the process is killed. Release it each concept.
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        best = {r["method"]: round(r["test_auc"], 3) for r in results if r["concept"] == concept}
        print(f"[probing] ({ci}/{len(concepts)}) {concept[:44]:<44} {best}", flush=True)

    # ---- aggregate + persist ----
    agg = {}
    for m in methods:
        key = "test_f1" if args.metric == "f1" else "test_auc"
        vals = [r[key] for r in results if r["method"] == m]
        mean, lo, hi = pr.bootstrap_ci(vals)
        agg[m] = {f"mean_{key}": mean, "ci_low": lo, "ci_high": hi, "n_concepts": len(vals)}
        print(f"[probing] {m:<10} mean {key} {mean:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (n={len(vals)})")
    (run.metrics_dir / f"probing{suffix}.json").write_text(json.dumps(
        {"results": results, "aggregate": agg, "u_grid": u_grid, "topk": cfg.probing.topk}, indent=2))
    run.log_summary(**{f"probing_mean_{key}": {m: agg[m][f"mean_{key}"] for m in agg}})
    make_report(out)


if __name__ == "__main__":
    main()
