#!/usr/bin/env python
"""Do the four candidate masking rules actually rank residues differently?

Before any of them costs a generated cell, this asks the cheap question: are they the
same ordering wearing different names? Nothing is generated, nothing is folded -- it
scores real held-out residues four ways and compares the orderings.

The four priorities, all oriented as "edit this one first":

  relatedness   -cos(h_k, v)            Huang et al. Eq. 4. Their rule masks the T LOWEST
                                        cosines, so priority is the negated cosine.
  off_manifold  L(h_k)                  the GLP's energy as it stands (§28's rule).
  glp_dL        L(h_k + a v) - L(h_k)   how much further off-manifold the EDIT would push
                                        this residue -- the property x manifold term that
                                        neither existing rule has.
  gauss_dL      v^T S^-1 h_k            the same quantity under a Gaussian. Under a
                                        Gaussian the difference has a closed form,
                                        2a v^T S^-1 h + a^2 v^T S^-1 v, whose second term
                                        is position-independent -- so the ranking reduces
                                        to this linear score, i.e. relatedness in the
                                        whitened metric. It is the CONTROL: if glp_dL
                                        ranks like gauss_dL, the trained prior is not what
                                        is doing the work (cf. §24/§25's selector parity).

Two statistics, because they answer different questions:
  - Spearman over all residues: are the orderings globally related?
  - top-T set overlap per sequence: the rule only ever uses the extreme tail, so two rules
    can correlate weakly overall and still mask the SAME four residues. This is the one
    that decides whether a new arm would differ in practice; T defaults to Huang's 4.

Caveat recorded in the output: the Gaussian is fitted on the probe residues themselves
(no mahalanobis.pt exists for this run), so it is an optimistic control, not a held-out
one. It can only make the GLP look MORE distinct than it is, which is the safe direction
for a test whose purpose is to kill the idea cheaply.

Runs on CPU in well under the login node's 300s CPU ulimit at the default sizes; it does
not need the queue, which is what makes it worth doing before committing GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from adhoc_geodesic_steering import _HeadForward, glp_energy  # noqa: E402
from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402

RULES = ["relatedness", "off_manifold", "glp_dL", "gauss_dL", "gain_norepair"]


def gain_norepair_scores(head, seq, v, alpha: float, chunk: int = 48) -> np.ndarray:
    """Per-position expected property change of the EDIT, with the repair off.

    This is the cheap stand-in for `--mask-selection gain`, and the difference has to be
    stated because it is a different cell of the same 2x2 (`run_steering.py:856`). Writing
    s_<push><repair> for the expected property at a position under each pipeline:

        gain          = s_ps - s_0s     the push's effect, repair held ON
        gain_norepair = s_p0 - s_00     the push's effect, repair held OFF   <- this

    Both are "what the push buys"; they differ by the interaction term, which is exactly
    the quantity `--mask-selection interaction` ranks. So this is a close proxy UNLESS the
    interaction is large, and it is the honest one to compute here: the repair is SDEdit
    through the GLP, which this script has no steerer wired for. Any conclusion drawn from
    it is a conclusion about the PROPERTY axis of gain, which is what the screen is for.

    The construction follows the real rule: mask position i, read the decoder's marginal
    there, and difference the steered marginal against the alpha=0 one at the SAME
    position (§13 finding 1 -- an undifferenced score credits the push with the
    correction's own compositional drift). One batch of L masked variants per sequence,
    which is the O(L) forward that makes `gain` cost 1.73s/generation against
    off_manifold's <0.2s, and the reason a prescreen would be worth having.
    """
    tok = head.tokens(seq)                                   # (1, L+2)
    L = tok.shape[1] - 2
    batch = tok.repeat(L, 1)
    idx = torch.arange(L, device=tok.device)
    batch[idx, idx + 1] = head.tok.mask_token_id             # variant i masks position i

    # Chunked because the batch is (L, L+2, d) and the logits are (L, L+2, vocab): both
    # quadratic in length, and at L~250 the full batch was an OOM kill on a login node.
    # That cost IS the finding this screen exists to price, so it is chunked rather than
    # subsampled -- subsampling would change the ranking being measured.
    out = []
    for lo in range(0, L, chunk):
        sl = slice(lo, min(lo + chunk, L))
        b, pos = batch[sl], idx[sl]
        with torch.no_grad():
            h = head.hidden(b)
            lo0 = head.logits_from(h, b)
            # The steer is applied to the residue positions only -- cls/eos are dropped
            # everywhere else in this project and must not be perturbed here either.
            hs = h.clone()
            hs[:, 1:L + 1, :] += v * alpha
            lop = head.logits_from(hs, b)
            # read each variant at its own masked position, restricted to AA20
            r = torch.arange(b.shape[0], device=b.device)
            p0 = torch.softmax(lo0[r, pos + 1][:, head.aa_ids], dim=-1)
            pp = torch.softmax(lop[r, pos + 1][:, head.aa_ids], dim=-1)
        out.append(((pp - p0) * head.w).sum(-1).cpu())
        del h, hs, lo0, lop
    return torch.cat(out).numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--t-energy", type=float, default=0.1)
    ap.add_argument("--n-rep", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="steering strength for the dL rules, in units of 1/||v|| "
                         "(the repo's raw alpha), matching --alphas in run_steering.py")
    ap.add_argument("--top-t", type=int, default=4, help="Huang et al.'s T")
    ap.add_argument("--shrink", type=float, default=0.1,
                    help="ridge on the empirical covariance for the Gaussian control")
    ap.add_argument("--gain-chunk", type=int, default=48,
                    help="masked variants scored per forward; the batch is "
                         "quadratic in length, so this bounds peak memory")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = args.device
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt, map_location=device))
    for q in glp.parameters():
        q.requires_grad_(False)

    gd = json.load(open(args.contrast))
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    seqs = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]

    head = _HeadForward(cfg.data.model_name, cfg.data.layer, device, args.property)
    per_seq = []
    for s in seqs:
        with torch.no_grad():
            per_seq.append(head.hidden(head.tokens(s))[0, 1:-1, :])
    REF = torch.cat(per_seq, 0)
    N, d = REF.shape
    print(f"[probe] {len(seqs)} sequences, {N} residues, d={d}, alpha={args.alpha}")

    # Gaussian control, fitted on these residues (see the docstring's caveat).
    X = REF - REF.mean(0, keepdim=True)
    S = (X.T @ X) / max(1, N - 1)
    S += args.shrink * torch.eye(d, device=device) * float(torch.diagonal(S).mean())
    whitened_v = torch.linalg.solve(S, v)

    scores = {}
    with torch.no_grad():
        e0 = glp_energy(glp, scaler.standardize(REF), args.t_energy, args.n_rep)
        e1 = glp_energy(glp, scaler.standardize(REF + v * args.alpha),
                        args.t_energy, args.n_rep)
        cos = torch.nn.functional.cosine_similarity(REF, v.expand_as(REF), dim=-1)
    scores["relatedness"] = (-cos).cpu().numpy()
    scores["off_manifold"] = e0.cpu().numpy()
    scores["glp_dL"] = (e1 - e0).cpu().numpy()
    scores["gauss_dL"] = (REF @ whitened_v).cpu().numpy()
    scores["gain_norepair"] = np.concatenate(
        [gain_norepair_scores(head, s, v, args.alpha, args.gain_chunk) for s in seqs])

    print("\n=== Spearman over all residues (1.0 = the same ordering)")
    print(f"{'':>14}" + "".join(f"{r:>14}" for r in RULES))
    for a in RULES:
        print(f"{a:>14}" + "".join(f"{spearman(scores[a], scores[b]):>14.3f}" for b in RULES))

    # top-T overlap, per sequence: the tail is all any rule ever uses.
    lens = [h.shape[0] for h in per_seq]
    bounds = np.cumsum([0] + lens)
    print(f"\n=== mean top-{args.top_t} overlap per sequence (1.0 = masks the same residues)")
    print(f"{'':>14}" + "".join(f"{r:>14}" for r in RULES))
    for a in RULES:
        row = ""
        for b in RULES:
            ov = []
            for i in range(len(lens)):
                sl = slice(bounds[i], bounds[i + 1])
                ta = set(np.argsort(-scores[a][sl])[:args.top_t])
                tb = set(np.argsort(-scores[b][sl])[:args.top_t])
                ov.append(len(ta & tb) / args.top_t)
            row += f"{np.mean(ov):>14.3f}"
        print(f"{a:>14}" + row)
    exp = args.top_t / np.mean(lens)
    print(f"\n[null] two unrelated rules would overlap ~T/L = {exp:.3f} on these lengths "
          f"(mean L = {np.mean(lens):.0f})")


if __name__ == "__main__":
    main()
