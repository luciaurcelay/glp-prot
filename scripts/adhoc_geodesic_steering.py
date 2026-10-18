#!/usr/bin/env python
"""Geodesic steering, two formulations, against the chord we actually use.

Diff-of-means steering is `h + alpha*v` renormalised: a CHORD, i.e. it assumes activation
space is flat (Wurgaft et al., arXiv:2605.05115, their metric G_I). This script implements
the two curved alternatives and measures both against it at MATCHED EFFECT, because a
method that moves the property further is not better if it only moved further.

  --mode geodesic   "same direction, corrected as you go". The direction still comes from
                    diff-of-means; what changes is that instead of one jump we take N small
                    steps of (+eps*v_hat, then -eta*grad E), so the path bends toward high
                    density as it goes. This is the discrete exponential map and it needs
                    no destination -- only a direction and a distance, exactly like the
                    chord. It is the drop-in replacement.

  --mode levelset   "go to the nearest point that has the property". The destination is a
                    LEVEL SET, not a centroid: {h : gravy(h) = target} is a surface, so
                    every starting protein lands somewhere different and keeps its
                    identity, which a centroid would destroy. We solve
                            argmin_h'  E(h') + lambda*hinge(|gravy(h') - target| - tol)^2
                    which, since p(h | gravy=X) is proportional to p(h)*1[gravy(h)=X], is
                    the MODE OF THE CONDITIONAL -- a "probabilistic centroid" rather than
                    an average, and with --tol a region rather than a surface. What it
                    still is not is a SAMPLE: it returns one destination per start, where
                    the prior could return many (see the note at the end of this file).
                    from h. Crucially the property is read through ESM-2's own head,
                    independently of v -- using v.h as the readout would make this collapse
                    back into --mode geodesic and prove nothing.

The property readout is the expected hydropathy under the model's amino-acid distribution,
sum_a p(a)*KD(a), which is differentiable and needs no decoding, so none of this is subject
to the masked-Gibbs fixed point that bounds every other steering result in this project.

`_HeadForward` re-implements ESM-2's layers-after-the-hook so gradients flow; it VALIDATES
itself against the model's own logits first and aborts if they disagree, because every
number here would otherwise be measuring a broken re-implementation.

Usage (GPU):
  python scripts/adhoc_geodesic_steering.py --mode geodesic --contrast <...>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402

AA20 = list("ACDEFGHIKLMNPQRSTVWY")


def property_readout(key, device):
    """(weights, is_exact, label) for the behaviour-space readout of each property.

    Tables come from glp_plm.eval.steering_properties, which is the single place that
    defines what each property IS -- a second copy here is exactly the drift CLAUDE.md
    warns about.

    GRAVY and charge are per-residue means, so E[property] = sum_a p(a)*w(a) is EXACT
    under the model's own marginals. The instability index is a sum over DIPEPTIDES and
    does not decompose that way; a masked LM gives per-position marginals, not the joint
    over adjacent pairs, so the best available readout is mean-field,
    sum_{a,b} p_i(a) p_{i+1}(b) D[a][b], which assumes adjacent positions are
    independent. They are not. That arm is an approximation and is labelled as one
    everywhere it is reported.
    """
    import glp_plm.eval.steering_properties as sp
    if key == "gravy":
        t = sp._kd_table()
        return torch.tensor([t[a] for a in AA20], device=device), True, "E[GRAVY]"
    if key == "charge":
        t = sp._charge_table()
        return torch.tensor([t[a] for a in AA20], device=device), True, "E[charge/res]"
    if key == "instability":
        from Bio.SeqUtils import ProtParamData
        D = ProtParamData.DIWV
        M = torch.tensor([[D[a][b] for b in AA20] for a in AA20], device=device)
        return M, False, "E[instability]~"
    raise ValueError(key)


class _HeadForward:
    """Differentiable continuation of ESM-2 from hidden_states[layer] to AA logits."""

    def __init__(self, model_name, layer, device, prop_key):
        from transformers import AutoTokenizer, EsmForMaskedLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.m = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.layer, self.device = layer, device
        self.aa_ids = torch.tensor([self.tok.convert_tokens_to_ids(a) for a in AA20],
                                   device=device)
        self.w, self.exact, self.label = property_readout(prop_key, device)
        self.w = self.w.float()

    def tokens(self, seq):
        ids = ([self.tok.cls_token_id]
               + [self.tok.convert_tokens_to_ids(a) for a in seq]
               + [self.tok.eos_token_id])
        return torch.tensor([ids], device=self.device)

    def hidden(self, tok_ids):
        with torch.no_grad():
            out = self.m.esm(tok_ids, attention_mask=torch.ones_like(tok_ids),
                             output_hidden_states=True)
        return out.hidden_states[self.layer]                      # (1, L+2, d)

    def logits_from(self, h, tok_ids):
        """Continue the encoder from hidden_states[layer]; differentiable wrt h.

        Three things this transformers version requires and an earlier revision of this
        function got wrong (it crashed inside validate(), which is where it was meant to):
        rotary cos/sin must be built once and handed to every layer, an EsmLayer returns
        the tensor and not a tuple, and attention_mask is None because we run one
        unpadded sequence at a time -- a wrong mask would silently change the logits
        rather than raise.
        """
        x = h
        pos_ids = torch.arange(tok_ids.shape[1], device=h.device).unsqueeze(0)
        rot = getattr(self.m.esm, "rotary_embeddings", None)
        pe = rot(x, pos_ids) if rot is not None else None
        for blk in self.m.esm.encoder.layer[self.layer:]:
            x = blk(x, attention_mask=None, position_embeddings=pe)
        if self.m.esm.encoder.emb_layer_norm_after is not None:
            x = self.m.esm.encoder.emb_layer_norm_after(x)
        return self.m.lm_head(x)

    def validate(self, seq):
        t = self.tokens(seq)
        h = self.hidden(t)
        with torch.no_grad():
            ref = self.m(t, attention_mask=torch.ones_like(t)).logits
            got = self.logits_from(h, t)
        err = (ref - got).abs().max().item() / ref.abs().max().item()
        print(f"[head] re-implementation vs model logits: relative error {err:.2e}")
        if err > 1e-4:
            print("[head] FAILED -- aborting; every number below would be meaningless.")
            sys.exit(1)
        print("[head] OK\n")

    def argmax_true_prop(self, h, tok_ids, prop_key):
        """ADVERSARIAL CHECK. Read the argmax sequence and score it with the real scorer.

        `prop` is an expectation under the model's marginals, optimised through a
        differentiable network -- which is also how an adversarial example is made. If
        the expectation rises while the property of the sequence the model would actually
        write does not, the gain is in the readout and not in the protein.
        """
        import glp_plm.eval.steering_properties as sp
        with torch.no_grad():
            lg = self.logits_from(h, tok_ids)[0, 1:-1, :][:, self.aa_ids]
        seq = "".join(AA20[i] for i in lg.argmax(-1).tolist())
        return float(sp.get_property(prop_key).score(seq)), seq

    def prop(self, h, tok_ids):
        """Expected property under p(aa) over real residues. Differentiable.

        Linear properties: sum_a p(a)*w(a), exact. Instability: mean-field over adjacent
        pairs, (10/L) * sum_i p_i^T D p_{i+1}, an approximation (see property_readout).
        """
        lg = self.logits_from(h, tok_ids)[0, 1:-1, :]             # drop cls/eos
        p = torch.softmax(lg[:, self.aa_ids], dim=-1)             # (L, 20)
        if self.exact:
            return (p * self.w).sum(-1).mean()
        pair = torch.einsum("ia,ab,ib->i", p[:-1], self.w, p[1:])
        return 10.0 * pair.sum() / p.shape[0]


def glp_energy(model, z, t_fix, n_rep):
    t = torch.full((z.shape[0],), t_fix, device=z.device)
    tot = 0.0
    for _ in range(n_rep):
        eps = torch.randn_like(z)
        tb = t.unsqueeze(-1)
        tot = tot + ((model((1 - tb) * z + tb * eps, t) - (eps - z)) ** 2).mean(-1)
    return tot / n_rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--mode", default="geodesic", choices=["geodesic", "levelset"])
    ap.add_argument("--property", default="gravy",
                    choices=["gravy", "charge", "instability"],
                    help="instability's behaviour-space readout is MEAN-FIELD over "
                         "adjacent pairs, not exact; see property_readout.")
    ap.add_argument("--n-seqs", type=int, default=40,
                    help="held-out starts; 40 is the full set the canonical runs use")
    ap.add_argument("--alpha", type=float, default=0.257,
                    help="chord strength in units of ||h||, the canonical operating point")
    ap.add_argument("--n-steps", type=int, default=40, help="[geodesic] predictor steps")
    ap.add_argument("--eta", type=float, default=0.05, help="[geodesic] corrector strength")
    ap.add_argument("--lam", type=float, default=10.0, help="[levelset] constraint weight")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="[levelset] tolerance band around the target, in GRAVY units. "
                         "The constraint is a hinge, not a quadratic: inside the band it "
                         "costs nothing, so the optimiser stops spending budget on hitting "
                         "the value exactly and spends it on being typical instead. This "
                         "is the 'centroid with a neighbourhood' reading -- a point is "
                         "asked to land in the high-property REGION, not on a surface. "
                         "0 recovers the exact-level-set behaviour.")
    ap.add_argument("--ls-steps", type=int, default=200)
    ap.add_argument("--ls-lr", type=float, default=0.01)
    ap.add_argument("--t-energy", type=float, default=0.1)
    ap.add_argument("--n-repeats", type=int, default=8)
    ap.add_argument("--out", default=None, help="save the per-sequence array as .npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt, map_location=device))
    for p in glp.parameters():
        p.requires_grad_(False)

    gd = json.load(open(args.contrast))
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    vhat = v / v.norm()
    seqs = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]   # low-GRAVY starts

    head = _HeadForward(cfg.data.model_name, cfg.data.layer, device, args.property)
    head.validate(seqs[0])

    E = lambda z: glp_energy(glp, z, args.t_energy, args.n_repeats)   # noqa: E731
    rows = []
    for si, seq in enumerate(seqs):
        tok = head.tokens(seq)
        H = head.hidden(tok)                                       # (1, L+2, d)
        h0 = H[0, 1:-1, :].clone()                                 # real residues
        g0 = float(head.prop(H, tok))
        alpha_raw = args.alpha * h0.norm(dim=-1).mean() / v.norm()

        def put(hh):
            Hn = H.clone()
            Hn[0, 1:-1, :] = hh
            return Hn

        # ---- arm A: the chord we actually use (line:steer in the paper's Algorithm 1) --
        hc = h0 + alpha_raw * v
        hc = hc * (h0.norm(dim=-1, keepdim=True) / hc.norm(dim=-1, keepdim=True))

        # ---- arm B: the curved alternative ------------------------------------------
        if args.mode == "geodesic":
            # same direction, re-corrected toward high density at every small step
            step = alpha_raw / args.n_steps
            hg = h0.clone()
            for _ in range(args.n_steps):
                hg = hg + step * v                                  # predictor
                z = scaler.standardize(hg).detach().requires_grad_(True)
                g = torch.autograd.grad(E(z).sum(), z)[0]           # corrector
                hg = scaler.destandardize(z - args.eta * g).detach()
            hg = hg * (h0.norm(dim=-1, keepdim=True) / hg.norm(dim=-1, keepdim=True))
        else:
            # level set: reach the chord's OWN achieved gravy, as typically as possible
            with torch.no_grad():
                target = float(head.prop(put(hc), tok))
            hg = h0.clone().requires_grad_(True)
            opt = torch.optim.Adam([hg], lr=args.ls_lr)
            for _ in range(args.ls_steps):
                opt.zero_grad()
                z = scaler.standardize(hg)
                dev = (head.prop(put(hg), tok) - target).abs()
                slack = torch.clamp(dev - args.tol, min=0.0)   # hinge: free inside the band
                loss = E(z).mean() + args.lam * slack ** 2
                loss.backward()
                opt.step()
            hg = hg.detach()

        with torch.no_grad():
            def report(hh):
                z = scaler.standardize(hh)
                true_p, _ = head.argmax_true_prop(put(hh), tok, args.property)
                return (float(glp_energy(glp, z, args.t_energy, 16).mean()),
                        float(head.prop(put(hh), tok)),
                        float(((hh - h0) @ vhat).mean()),
                        float((hh - h0).norm() / h0.norm()),
                        true_p)
            rows.append((report(h0), report(hc), report(hg)))
        print(f"  [{si+1}/{len(seqs)}] start {head.label} {g0:+.3f}", flush=True)

    A = np.array(rows)                                             # (n, 3, 4)
    names = ["start (real)", "chord  h+av", f"curved ({args.mode})"]
    print(f"\n[prop] {args.property}  readout {head.label}"
          f"{'' if head.exact else '   (MEAN-FIELD APPROXIMATION)'}")
    print(f"\n{'arm':>22} {'GLP energy':>11} {head.label:>14} {'proj on v':>10} "
          f"{'moved':>7} {'TRUE(argmax)':>13}")
    for i, n in enumerate(names):
        print(f"{n:>22} {A[:,i,0].mean():>11.4f} {A[:,i,1].mean():>14.3f} "
              f"{A[:,i,2].mean():>10.3f} {A[:,i,3].mean():>7.3f} "
              f"{A[:,i,4].mean():>13.3f}")
    d_g = A[:, 1, 1] - A[:, 0, 1]
    d_c = A[:, 2, 1] - A[:, 0, 1]
    print(f"\n[effect]  chord dprop {d_g.mean():+.4f}   curved {d_c.mean():+.4f}"
          f"   (ratio {d_c.mean()/d_g.mean() if d_g.mean() else float('nan'):.2f})")
    print(f"[cost]    chord energy {A[:,1,0].mean()-A[:,0,0].mean():+.4f} over the real "
          f"start; curved {A[:,2,0].mean()-A[:,0,0].mean():+.4f}")
    # Ratio OF MEANS, never mean of ratios: the per-sequence denominator is a small
    # property change and a handful of near-zero ones made the old column meaningless
    # (it printed 47.3 vs 7.17 on gravy where the underlying means differ by ~7%).
    cost_g, cost_c = A[:,1,0]-A[:,0,0], A[:,2,0]-A[:,0,0]
    print(f"[MATCHED] cost/effect (ratio of means): chord "
          f"{cost_g.mean()/d_g.mean():.3f}   curved {cost_c.mean()/d_c.mean():.3f}")

    from scipy.stats import wilcoxon
    t_g, t_c = A[:, 1, 4] - A[:, 0, 4], A[:, 2, 4] - A[:, 0, 4]
    def paired(name, chord, curved, higher_is_better=True):
        """Report mean AND median: on this data they disagree, and the median is the
        honest one. The argmax readout is discrete, so for many starts neither arm flips
        a residue and the difference is exactly 0; a positive mean with a zero median
        means a minority of starts carries the whole effect."""
        d = curved - chord
        alt = "greater" if higher_is_better else "less"
        try:
            pv = wilcoxon(curved, chord, alternative=alt).pvalue
        except ValueError:
            pv = float("nan")
        print(f"   {name:<34} curved-chord mean {d.mean():+.4f}  median "
              f"{np.median(d):+.4f}  (n={len(d)}, wins {int((d>0).sum())}/{len(d)}, "
              f"1-sided p={pv:.2g})")
    print("\n[PAIRED, curved vs chord, same starting protein]")
    paired("TRUE property of argmax sequence", t_g, t_c)
    paired("GLP energy (lower is better)", cost_g, cost_c, higher_is_better=False)
    paired("expected property (SELF-SCORED by levelset)", d_g, d_c)
    print("   Read the TRUE row first and read its MEDIAN: it is the only column the")
    print("   level set does not optimise. GLP energy is scored by the model the level")
    print("   set minimises, and the expected property IS its objective.")
    t_g = A[:, 1, 4] - A[:, 0, 4]
    t_c = A[:, 2, 4] - A[:, 0, 4]
    print(f"[ADVERSARIAL CHECK] change in the TRUE property of the argmax sequence: "
          f"chord {t_g.mean():+.4f}  curved {t_c.mean():+.4f}")
    print("   If the expected effect above rises while this does not, the optimiser moved")
    print("   the readout and not the protein, and the arm is an adversarial example.")
    print("\n[note] the effect here is the EXPECTED property under p(aa) from one forward")
    print("       pass -- no sampling, no Gibbs loop, so it is not comparable to the")
    print("       decoded-sequence numbers elsewhere in this project.")


    if args.out:
        np.savez(args.out, data=A, property=args.property, mode=args.mode,
                 cols="glp_energy,expected_prop,proj_on_v,moved,true_argmax_prop")
        print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()


# NOT IMPLEMENTED HERE, and the natural next step: --mode levelset returns the single most
# typical point with the property. A prior can do strictly more -- SAMPLE the conditional
# p(h) * exp(-lambda*(gravy(h) - X)^2), returning many distinct valid destinations for one
# start. That is classifier-guided sampling (step 4B of docs/PLAN_steps_3_4.md), and the
# argument for it does not depend on 4A having worked: a covariance can rank and a
# diff-of-means can translate, but neither can produce a DIVERSE set of on-manifold
# activations with a prescribed property. That is the one capability only the prior has.
