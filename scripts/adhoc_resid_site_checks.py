#!/usr/bin/env python
"""§74 checks 1, 2, 5, 6: `resid(L | pppl)` as a SITE rule, and the intersection dry run.

`resid(L | pppl)` is the part of the prior's opinion that ESM's own likelihood does not
already contain (§21.5: Spearman(loss, pppl) = -0.589 at the sequence level). It is the
only statistic on this branch where both axes moved at once as a post-hoc selector, and
§48 replicated its junk-removal half out of sample. It has never been run as a Gibbs site
rule, which is what this measures.

**It is a new statistic here, not a re-analysis.** §21.5's residual is SEQUENCE-level --
one loss and one pppl per generation, regressed across a run. A site rule needs it PER
RESIDUE, and a per-residue pseudo-perplexity exists nowhere in the record: production's
`run_steering.pseudo_perplexity` masks each residue one at a time and then averages the
NLLs away. This script keeps the vector it discards, and asserts `exp(mean(nll))` equals
that function's scalar on the same sequence, so the decomposition is provably the same
statistic and not a second definition (the "one definition per thing" rule).

Everything is computed with **shared t**: §72 showed the per-position-t loss ranking is
~1/4 signal at the operating k, and `resid` is built from `L`, so a per-position-t version
would fail for a reason that is not its own. Regression is **per protein** -- pppl scales
differ between proteins, and §72's ICC point plus §73.2's between-protein SD problem both
say a pooled fit would measure "protein A over protein B", which no within-protein rule
uses.

**alpha does not enter.** `L(h_p)`, `pppl_p`, `resid_p` and `s_p = cos(h_p, sigma*v)` are
all read off the REAL protein, before any push: unlike §73's price, none of them is a
function of alpha. So the alpha ∈ {1, 5} grid the spec asks for is empty for these four
checks -- one number per host, and nothing to pool over. (sigma flips s_p's sign, so both
directions are reported.)

Checks:
  1  per-residue L (shared t), pppl, resid, s_p for each held-out protein  -> CSV + npz
  2  §72's replicate analysis on `resid`, with `L` recomputed in the SAME run as the
     benchmark rather than quoted, and top-k on the tail the rule would select (high resid)
  5  rho(L, s_p) and rho(resid, s_p) per protein -- the per-protein DISTRIBUTION, since a
     mean near zero over signs that flip is not independence (§73.4 saw exactly that)
  6  dry run of the intersection selection on the saved vectors: no generation

Prediction stated before running (check 2): pppl is deterministic, so `resid` inherits all
of `L`'s noise and should land NEAR L's shared-t reliability, not above it. If it lands
near the price's instead, residualisation is adding variance and the site-rule route is
closed.

Usage (GPU, minutes):
  python scripts/adhoc_resid_site_checks.py --config ... --ckpt ... --scaler ... \
      --contrast ... --host 8m --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from adhoc_selector_snr import draw_losses  # noqa: E402  (§72's estimator, unchanged)
from adhoc_feasible_set_checks import reliability, top_set, K_GRID  # noqa: E402
import run_steering  # noqa: E402

T_GRID = [1.0, 2.5, 5.0, 10.0]   # the mask fractions the trajectory runs actually used


class _MLMShim:
    """Just the two attributes `run_steering.pseudo_perplexity` touches.

    Built directly instead of through `ESMSteerer` because nnsight is only needed for the
    activation override, and this script never steers -- but the tokenizer, the model and
    the token convention are production's.
    """

    def __init__(self, model_name: str, device: str):
        from transformers import AutoTokenizer, EsmForMaskedLM
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()


@torch.no_grad()
def pppl_per_residue(shim: _MLMShim, seq: str, device: str,
                     batch_size: int = 32) -> np.ndarray:
    """Per-residue masked NLL -- the vector `pseudo_perplexity` averages away.

    Byte-for-byte the same masking and indexing as `run_steering.pseudo_perplexity`
    (cls + seq + eos, position p -> token p+1, log-softmax of the true token); only the
    final `exp(mean(.))` is withheld. `main` asserts the two agree.
    """
    tok = shim.tokenizer
    base_ids = ([tok.cls_token_id] + [tok.convert_tokens_to_ids(a) for a in seq]
                + [tok.eos_token_id])
    base = torch.tensor(base_ids, dtype=torch.long)
    L = len(seq)
    nll = np.empty(L, dtype=np.float64)
    for start in range(0, L, batch_size):
        pos = list(range(start, min(start + batch_size, L)))
        batch = base.unsqueeze(0).repeat(len(pos), 1).clone()
        for row, p in enumerate(pos):
            batch[row, p + 1] = tok.mask_token_id
        attn = torch.ones_like(batch)
        logits = shim.model(input_ids=batch.to(device),
                            attention_mask=attn.to(device)).logits
        for row, p in enumerate(pos):
            nll[p] = -torch.log_softmax(logits[row, p + 1], dim=-1)[base_ids[p + 1]].item()
    return nll


def residualise(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y minus its OLS fit on x, per protein. Linear, so residual-of-mean == mean-of-
    residuals and the draw-averaging in `reliability` stays consistent."""
    x = np.asarray(x, dtype=np.float64)
    if np.allclose(x.std(), 0.0):
        return np.asarray(y, dtype=np.float64) - np.mean(y)
    A = np.stack([x, np.ones_like(x)], axis=1)
    beta, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64).T, rcond=None)
    return np.asarray(y, dtype=np.float64) - (A @ beta).T


def intersect_dry_run(bad_a: np.ndarray, bad_b: np.ndarray, T: int) -> dict:
    """Grow k until the two badness rankings' top-k share T positions. No generation.

    Both inputs must already be BADNESS (higher = worse residue). Relatedness is worst at
    LOW cosine and the loss is worst at HIGH value, so one of them has to be negated by
    the caller or the polarity of the intersection is inverted.
    """
    L = bad_a.size
    order_a, order_b = np.argsort(-bad_a), np.argsort(-bad_b)
    k = T
    while k < L:
        inter = [p for p in order_a[:k] if p in set(order_b[:k].tolist())]
        if len(inter) >= T:
            break
        k += 1
    else:
        inter = [p for p in order_a if p in set(order_b.tolist())]
    sel = set(inter[:T])
    ta, tb = top_set(bad_a, T), top_set(bad_b, T)
    return {"k_final": int(k), "k_final_frac": float(k / L),
            "jaccard_vs_a": len(sel & ta) / len(sel | ta),
            "jaccard_vs_b": len(sel & tb) / len(sel | tb),
            "parent_overlap": len(ta & tb) / T}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--loss-draws", type=int, default=160, help="§72's draw count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    extractor = ActivationExtractor(model_name=cfg.data.model_name, layer=cfg.data.layer,
                                    device=device)
    shim = _MLMShim(cfg.data.model_name, device)

    gd = json.loads(Path(args.contrast).read_text())
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    if v.shape[-1] != cfg.model.activation_dim:
        raise SystemExit(f"contrast vector is d={v.shape[-1]}, host is "
                         f"d={cfg.model.activation_dim} -- wrong contrast file")
    pool = list(gd["heldout"]) + list(gd.get("heldout_high") or [])
    rng = np.random.default_rng(args.seed)       # the same 20 proteins as §72 / §73
    seqs = [pool[i] for i in rng.permutation(len(pool))[:args.n_seqs]]

    print(f"[resid] host={args.host} device={device} n_seqs={len(seqs)} "
          f"loss_draws={args.loss_draws}  (alpha does not enter these four checks)",
          flush=True)

    rows, rel_rows, dry_rows, vectors = [], [], [], {}
    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        h = torch.from_numpy(extractor.extract_single(seq)).float().to(device)
        L = h.shape[0]

        nll = pppl_per_residue(shim, seq, device)
        if n == 0:   # the decomposition is the same statistic, asserted not assumed
            ref = run_steering.pseudo_perplexity(shim, seq, device)
            got = float(np.exp(nll.mean()))
            if abs(got - ref) > 1e-4 * max(1.0, ref):
                raise SystemExit(f"per-residue pppl does not reduce to production's "
                                 f"scalar: {got} vs {ref}")
            print(f"  [parity] exp(mean(nll))={got:.6f} == pseudo_perplexity()={ref:.6f}",
                  flush=True)

        g = torch.Generator(device=device); g.manual_seed(args.seed * 7919 + n)
        L_draws = draw_losses(model, scaler.standardize(h), args.loss_draws, True, g)
        resid_draws = residualise(L_draws, nll)          # per draw; linear, so consistent
        L_clean, resid_clean = L_draws.mean(axis=0), resid_draws.mean(axis=0)

        s_up = F.cosine_similarity(h, v.expand_as(h), dim=-1).double().cpu().numpy()
        vectors[f"seq{n}"] = np.stack([L_clean, nll, resid_clean, s_up])

        # ---- check 2: reliability of resid, with L measured in the same run -----------
        for score, draws in (("L_sharedt", L_draws), ("resid", resid_draws)):
            for R in (1, 4):
                r = reliability(draws, R)
                r.update({"host": args.host, "seq": n, "L": L, "score": score})
                rel_rows.append(r)

        # ---- check 5: the two orderings the intersection would combine ----------------
        row = {"host": args.host, "seq": n, "L": L,
               "rho_L_pppl": float(spearmanr(L_clean, nll).statistic),
               "rho_L_s_up": float(spearmanr(L_clean, s_up).statistic),
               "rho_resid_s_up": float(spearmanr(resid_clean, s_up).statistic),
               "rho_pppl_s_up": float(spearmanr(nll, s_up).statistic),
               "rho_L_resid": float(spearmanr(L_clean, resid_clean).statistic),
               "pppl": float(np.exp(nll.mean())), "L_mean": float(L_clean.mean()),
               "resid_sd": float(resid_clean.std(ddof=1)),
               "L_sd": float(L_clean.std(ddof=1))}
        rows.append(row)

        # ---- check 6: the intersection dry run, both pairs, at each operating T -------
        # badness: high L / high resid = worse; relatedness is worse at LOW cosine, so the
        # cosine is negated. sigma=-1 (steering down) flips s_p, hence both directions.
        for sigma, sname in ((1.0, "up"), (-1.0, "down")):
            bad_s = -(sigma * s_up)
            for pair, bad_a in (("L_x_s", L_clean), ("resid_x_s", resid_clean)):
                for kpct in T_GRID:
                    T = max(1, int(round(kpct / 100.0 * L)))
                    d = intersect_dry_run(bad_a, bad_s, T)
                    d.update({"host": args.host, "seq": n, "L": L, "T": T,
                              "T_pct": kpct, "pair": pair, "direction": sname})
                    dry_rows.append(d)

        print(f"  [{n + 1}/{len(seqs)}] L={L:3d} pppl={row['pppl']:6.2f} "
              f"rho(L,pppl)={row['rho_L_pppl']:+.3f} "
              f"rho(L,s)={row['rho_L_s_up']:+.3f} "
              f"rho(resid,s)={row['rho_resid_s_up']:+.3f}", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"resid_vectors_{args.host}.npz", **vectors)
    for name, data in (("resid_scores", rows), ("resid_reliability", rel_rows),
                       ("resid_intersection", dry_rows)):
        with open(out / f"{name}_{args.host}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader()
            w.writerows(data)

    def dist(key, data=None):
        a = np.array([r[key] for r in (data or rows)])
        return a.mean(), a.std(ddof=1), a.min(), a.max()

    # ---- check 1 ---------------------------------------------------------------------
    print(f"\n==== check 1: the inputs, per protein (n={len(rows)}) ====")
    print(f"{'quantity':>26} {'mean':>8} {'sd':>7} {'min':>8} {'max':>8}")
    for k, lab in [("rho_L_pppl", "rho(L, pppl) per protein"),
                   ("rho_L_resid", "rho(L, resid)"),
                   ("pppl", "pseudo-perplexity"),
                   ("L_mean", "mean loss")]:
        m, s, lo, hi = dist(k)
        print(f"{lab:>26} {m:+8.3f} {s:7.3f} {lo:+8.3f} {hi:+8.3f}")
    print("   §21.5's sequence-level rho(loss, pppl) was -0.589; this is the per-RESIDUE "
          "version,\n   which has never been measured and need not match it.")

    # ---- check 2 ---------------------------------------------------------------------
    print(f"\n==== check 2: is resid reliable as a site rule? (R=1 is production) ====")
    print(f"{'score':>10} {'R':>2} {'within_sd':>9} {'between_sd':>10} {'ICC':>6} "
          f"{'rho':>6} " + " ".join(f"{'nk' + str(k):>7}" for k in K_GRID))
    summary2 = {}
    for score in ("L_sharedt", "resid"):
        for R in (1, 4):
            sel = [r for r in rel_rows if r["score"] == score and r["R"] == R]
            agg = {k: float(np.mean([r[k] for r in sel]))
                   for k in sel[0] if isinstance(sel[0][k], float)}
            summary2[f"{score}/R{R}"] = agg
            print(f"{score:>10} {R:>2} {agg['within_sd']:9.4f} {agg['between_sd']:10.4f} "
                  f"{agg['icc']:6.3f} {agg['spearman_rep_rep']:6.3f} "
                  + " ".join(f"{agg['norm_overlap_k' + str(k)]:7.3f}" for k in K_GRID))
    print("   nk<k> = normalised top-k overlap on the tail the rule selects (HIGH)")
    print("   benchmarks: L shared-t 0.34 (8M) / 0.54 (650M) at k=10 (§72.1); L production "
          "0.231 / 0.202;\n   delta_d production 0.130 / 0.098 (§73.5). L_sharedt here is "
          "the same-run control.")

    # ---- check 5 ---------------------------------------------------------------------
    print(f"\n==== check 5: rho(., s_p) per protein -- distribution, not just the mean ====")
    print(f"{'pair':>22} {'mean':>7} {'sd':>6} {'min':>7} {'max':>7} {'n>0':>5} {'n<0':>5}")
    for k, lab in [("rho_L_s_up", "L vs s_p"), ("rho_resid_s_up", "resid vs s_p"),
                   ("rho_pppl_s_up", "pppl vs s_p")]:
        m, s, lo, hi = dist(k)
        a = np.array([r[k] for r in rows])
        print(f"{lab:>22} {m:+7.3f} {s:6.3f} {lo:+7.3f} {hi:+7.3f} "
              f"{int((a > 0).sum()):>5} {int((a < 0).sum()):>5}")
    print("   sigma=-1 flips the sign of every s_p column (steering down).")

    # ---- check 6 ---------------------------------------------------------------------
    print(f"\n==== check 6: intersection dry run (no generation) ====")
    print(f"{'pair':>12} {'dir':>5} {'T%':>5} {'k_final%':>9} {'J vs score':>11} "
          f"{'J vs s_p':>9} {'parent ov':>10}")
    summary6 = {}
    for pair in ("L_x_s", "resid_x_s"):
        for sname in ("up", "down"):
            for kpct in T_GRID:
                sel = [r for r in dry_rows if r["pair"] == pair
                       and r["direction"] == sname and r["T_pct"] == kpct]
                agg = {k: float(np.mean([r[k] for r in sel]))
                       for k in ("k_final_frac", "jaccard_vs_a", "jaccard_vs_b",
                                 "parent_overlap")}
                summary6[f"{pair}/{sname}/T{kpct}"] = agg
                print(f"{pair:>12} {sname:>5} {kpct:>5.1f} "
                      f"{agg['k_final_frac'] * 100:9.1f} {agg['jaccard_vs_a']:11.3f} "
                      f"{agg['jaccard_vs_b']:9.3f} {agg['parent_overlap']:10.3f}")
    print("   J > ~0.8 against either parent => it IS that parent (§43's chord verdict).")
    print("   k_final ~ T => the scores agree, the intersection adds nothing;")
    print("   k_final ~ L/2 (50%) => they contradict, the selected set is near-arbitrary.")

    (out / f"summary_resid_{args.host}.json").write_text(json.dumps(
        {"host": args.host, "n_seqs": len(seqs), "loss_draws": args.loss_draws,
         "alpha_note": "L, pppl, resid and s_p are all read off the real protein; none is "
                       "a function of alpha, so there is no alpha grid for these checks",
         "check1": {k: dist(k)[0] for k in ("rho_L_pppl", "rho_L_resid", "pppl", "L_mean")},
         "check2": summary2,
         "check5": {k: {"mean": dist(k)[0], "sd": dist(k)[1], "min": dist(k)[2],
                        "max": dist(k)[3],
                        "n_positive": int((np.array([r[k] for r in rows]) > 0).sum())}
                    for k in ("rho_L_s_up", "rho_resid_s_up", "rho_pppl_s_up")},
         "check6": summary6}, indent=2))
    print(f"\n[resid] wrote {out}/summary_resid_{args.host}.json")


if __name__ == "__main__":
    main()
