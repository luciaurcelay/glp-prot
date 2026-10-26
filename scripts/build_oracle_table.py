"""Per-residue oracle table: the four quantities every site-selection rule is a proxy for.

Why this exists. Exp B's selection rules all rank residues by a PROXY and are then judged
by an end-to-end generation + folding run (hundreds of GPU-hours per family). Two of the
proxies have now been measured against the thing they stand in for, and both are weak:
`cos` (relatedness) correlates with the realised property gain at rho=-0.361 and `dens`
(off_manifold) not at all (-0.038, CI crosses zero) -- so the rules are being compared on
an axis none of them actually ranks. This script computes, per residue, the two proxies
AND the two outcomes they proxy for, so the whole family can be screened offline:

    cos_i    cosine(h_i, v)                  -- the published rule's score (relatedness)
    dens_i   GLP per-position flow loss      -- the prior's rule's score (off_manifold)
    gain_i   E_steered[KD] - E_alpha0[KD]    -- what the steering BUYS at i, in KD units
    cost_i   expected pseudo-log-lik drop    -- what rewriting i COSTS, in nats

`gain_i` is the quantity §7b wanted and nothing in the repo ranks: it comes in closed form
out of `_steered_marginal_matrix`, the (L,20) matrix of per-position conditional log-probs
under the SAME steer+correct pipeline `masked_gibbs_generate` uses. Two batched forwards
give the whole matrix, so a protein's full oracle row costs 4 forwards instead of the L
single-site generations the naive version would need.

**`gain_i` is differenced against that position's own alpha=0 distribution**, not against
the current residue, for the reason finding 1 fixes for every other number in Exp B: the
SDEdit correction moves composition on its own (+1.15 GRAVY, Leu +5.9pp at alpha=0), so an
undifferenced gain would credit the steering with the correction's fixed bias. The
undifferenced version is written out too (`gain_vs_cur`) because the two answer different
questions -- "what does alpha buy" vs "how far is this residue from where the pipeline
wants it" -- and the second is what a rule that also had to fight the drift would want.

What the table decides, and why it is worth a job before any generation:

1. Is `gain_i` orthogonal to `cost_i`? If so a high-gain/low-cost quadrant exists, a rule
   can target it, and property gain and foldability are not a fixed trade-off at the
   residue level. If they are coupled, no selection rule can win both axes and the lever
   has to be the operator (guided steering) or the decoder, not the ranking.
2. How occupied is that quadrant? The two existing proxies are anti-correlated (-0.446,
   top-4 overlap at chance), which is what makes `rank_prop + lambda*rank_dens` select the
   bland middle instead of either extreme -- its level sets run PARALLEL to the data's
   principal axis at lambda=1. A conjunctive (two-threshold) rule reaches a corner no
   lambda can, but only if residues live there.
3. Offline screening: for each candidate rule, take its top-k and sum the REALISED gain
   and cost of exactly those positions. That orders the family without generating anything.

Scope: GRAVY only. Kyte-Doolittle is a per-residue mean, so E[KD] under the decoder's
marginal is exact; net charge per residue is nearly so (`charge_at_pH`'s terminal terms do
not decompose) and the instability index is a sum over DIPEPTIDES and has no per-residue
form at all, so neither is a one-line extension and both are deliberately out.

Usage (needs a GPU -- the login node's CPU watchdog kills this after ~3 sequences):
    python scripts/build_oracle_table.py --config <cfg> --contrast <gravy_contrast.json> \
        --n-proteins 40 --alpha 5 --out oracle_gravy_a5.tsv
"""
import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import torch.nn.functional as F

from glp_plm.config import load_config
from glp_plm.diffusion import flow_matching as fm
from glp_plm.diffusion.scaler import Scaler
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, resolve_storage_dir, set_seed

from run_steering import AA20, ESMSteerer, _steered_marginal_matrix, diffmean_clamp, glp_correct


def kd_vector() -> torch.Tensor:
    """Kyte-Doolittle hydropathy in AA20 order, from the same table `gravy_score` uses.

    Biopython's `ProteinAnalysis.gravy()` is the mean of these over the sequence, so the
    expected GRAVY change from resampling one position of a length-L protein is
    `(E[KD] - KD(current)) / L`. The 1/L is a positive constant within a protein and so
    cannot change any within-protein ranking; it is applied anyway, because the screening
    step sums gains ACROSS proteins of different lengths and there the factor matters.
    """
    from Bio.SeqUtils.ProtParam import ProtParamData

    return torch.tensor([ProtParamData.kd[a] for a in AA20], dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--contrast", required=True,
                    help="gravy_contrast.json -- supplies the diff-of-means vector AND the "
                         "held-out starts, so the table is built on proteins no steering "
                         "run trained its vector on")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--n-proteins", type=int, default=40)
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--t-start", type=float, default=0.7,
                    help="SDEdit start time; 0.7 is Exp B's value (0.5-0.6 is the "
                         "pathological band, see CLAUDE.md)")
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--n-repeats", type=int, default=4,
                    help="(t, eps) draws averaged for the per-position GLP loss")
    ap.add_argument("--direction", choices=["up", "down"], default="up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.device)
    set_seed(args.seed)
    out = Path(cfg.output_dir)
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)

    scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt").to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt", map_location=device))

    gd = json.loads(Path(args.contrast).read_text())
    file_prop = gd.get("property", "gravy")
    if file_prop != "gravy":
        raise SystemExit(f"{args.contrast} is a {file_prop!r} contrast; this script is GRAVY-only "
                         "(see the module docstring on why charge/instability are not one-liners)")
    sign = 1.0 if args.direction == "up" else -1.0
    v = torch.tensor(gd["vector"], dtype=torch.float32) * sign
    # 'down' steers from the HIGH-property held-out set, mirroring Exp B's bidirectional
    # design -- the up-only version could not tell a fixed bias from mean reversion.
    starts = (gd["heldout"] if args.direction == "up" else gd.get("heldout_high") or [])
    if not starts:
        raise SystemExit(f"{args.contrast} has no held-out set for direction {args.direction!r}")
    starts = starts[: args.n_proteins]

    steerer = ESMSteerer(cfg.data.model_name, cfg.data.layer, device)
    kd = kd_vector().to(device)

    # One generator per stochastic consumer, each seeded once, so the two marginal matrices
    # see INDEPENDENT SDEdit noise (same as two generations would) while the run as a whole
    # stays reproducible. Sharing one generator would correlate the steered and alpha=0
    # draws and shrink the differenced gain's variance for a reason that is not the signal.
    # All three draw on the compute device, matching run_steering.py:2464-2470 -- both
    # `glp_correct` (via `sample_on_manifold`) and `per_sample_loss` sample noise shaped
    # like tensors that already live there, and a generator on the other device is a hard
    # error, not a silent reseed. (run_steering's CPU generator is for the token draw,
    # which happens on CPU logits -- there is no token draw in this script.)
    g_steer = torch.Generator(device=device).manual_seed(args.seed)
    g_null = torch.Generator(device=device).manual_seed(args.seed + 1)
    g_dens = torch.Generator(device=device).manual_seed(args.seed + 2)

    def correct(gen):
        return lambda a: glp_correct(model, scaler, a, t_start=args.t_start,
                                     num_steps=args.num_steps, device=device, generator=gen)

    # `init_id` is the contrast file's own held-out id (`build_init`, :2442), not a local
    # counter, so these rows join directly onto any run CSV generated from the same
    # contrast; `direction` is separate because the two held-out sets number from 0 each.
    cols = ["init_id", "direction", "pos", "aa", "length", "cos", "dens", "conf",
            "gain", "gain_vs_cur", "cost", "e_kd_steered", "e_kd_null"]
    fh = open(args.out, "w", newline="")
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()

    for n, ho in enumerate(starts):
        seq, init_id = ho["sequence"], ho["id"]
        L = len(seq)
        ids = ([steerer.tokenizer.cls_token_id]
               + [steerer.tokenizer.convert_tokens_to_ids(a) for a in seq]
               + [steerer.tokenizer.eos_token_id])
        tokens = torch.tensor([ids], dtype=torch.long, device=device)

        # --- the two proxies, on the CLEAN unmasked activations -----------------------
        # Exactly what the selectors see (run_steering.py:735 / :805): one forward, no
        # mask, no override. Scoring the clean state is the convention every existing rule
        # uses, so the table's proxy columns are the rules' own scores and not a variant.
        with torch.no_grad():
            _, hidden = steerer.forward(tokens, torch.ones_like(tokens), override=None)
        reps = hidden[0, 1:L + 1, :].float()
        cos = F.cosine_similarity(reps, v.to(device).expand_as(reps), dim=-1)
        dens = fm.per_sample_loss(model, scaler, reps, n_repeats=args.n_repeats,
                                  device=device, generator=g_dens).to(device).float()

        # --- the two outcomes, from the steered marginal ------------------------------
        a_steer = _steered_marginal_matrix(
            steerer, tokens, lambda x: diffmean_clamp(v, x, args.alpha), correct(g_steer), device)
        # alpha=0 with the correction still running: `diffmean_clamp(v, x, 0)` is exactly
        # the identity (renorm is a no-op at alpha=0), so this arm differs from the steered
        # one ONLY by the push -- which is what makes the difference below attributable.
        a_null = _steered_marginal_matrix(
            steerer, tokens, lambda x: diffmean_clamp(v, x, 0.0), correct(g_null), device)

        p_steer, p_null = a_steer.exp(), a_null.exp()
        e_kd_steer = (p_steer * kd).sum(-1)
        e_kd_null = (p_null * kd).sum(-1)
        cur = torch.tensor([AA20.index(a) if a in AA20 else -1 for a in seq], device=device)
        kd_cur = torch.where(cur >= 0, kd[cur.clamp_min(0)], torch.zeros_like(e_kd_null))

        gain = (e_kd_steer - e_kd_null) / L
        gain_vs_cur = (e_kd_steer - kd_cur) / L
        # Cost of rewriting i, in nats: how much pseudo-log-likelihood the position gives up
        # when its residue is drawn from the decoder instead of kept. Non-negative by
        # construction (the current residue's log-prob minus the distribution's mean cannot
        # be negative only if the residue is the argmax -- it CAN be negative here, and a
        # negative cost is meaningful: the model prefers almost anything to what is there).
        lp_cur = torch.where(cur >= 0, a_null.gather(1, cur.clamp_min(0).unsqueeze(1)).squeeze(1),
                             torch.zeros_like(e_kd_null))
        cost = lp_cur - (p_null * a_null).sum(-1)
        conf = torch.where(cur >= 0, p_null.gather(1, cur.clamp_min(0).unsqueeze(1)).squeeze(1),
                           torch.zeros_like(e_kd_null))

        for i in range(L):
            w.writerow({"init_id": init_id, "direction": args.direction,
                        "pos": i, "aa": seq[i], "length": L,
                        "cos": f"{cos[i]:.6f}", "dens": f"{dens[i]:.6f}",
                        "conf": f"{conf[i]:.6f}", "gain": f"{gain[i]:.8f}",
                        "gain_vs_cur": f"{gain_vs_cur[i]:.8f}", "cost": f"{cost[i]:.6f}",
                        "e_kd_steered": f"{e_kd_steer[i]:.6f}", "e_kd_null": f"{e_kd_null[i]:.6f}"})
        fh.flush()
        print(f"[oracle] {n + 1}/{len(starts)} L={L} "
              f"mean gain={gain.mean():+.3e} mean cost={cost.mean():+.3f}", flush=True)

    fh.close()
    print(f"[oracle] wrote {args.out}")


if __name__ == "__main__":
    main()
