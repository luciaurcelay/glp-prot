#!/usr/bin/env python
"""On-manifold steering (PLAN §11, W4) — glprot_steering_spec.md v2.

Two experiments testing whether GLP correction rescues off-manifold steering. Each
follows its own source methodology faithfully; they are deliberately **not**
mechanically identical:

  Exp A (`--experiment A`, default out-dir `steering_sae_zinc`): SAE-feature clamp on
    a zinc-finger feature, following `plm-sae` (arXiv:2502.09135) §3.4 — random-AA
    init, full-position resample every round, 100 rounds, keep the round that
    maximizes the clamped feature's own activation (`z_k`) EXCEPT the no-clamp
    anchor arm, which keeps the last round (selection caveat, spec Part 2A).
    Concept score: binary C2H2-pattern hit, aggregated to a hit rate per alpha.
    Needs ESMFold (pLDDT, secondary naturalness metric). The pattern is PROSITE PS00028
    (`C2H2_RE_PROSITE`, below) as of 2026-08-19 — benchmarked against real Swiss-Prot
    ground truth as the best-recovering option among the spec's own regex, a looser
    variant, and a real Pfam zf-C2H2 HMMER scan (see that constant's docstring and
    `docs/steering_history.md` §14 for the full comparison).

  Exp B (`--experiment B`, default out-dir `steering_diffmean_hydro`): DiffMean /
    contrast-vector steering on hydrophobicity (GRAVY), following Huang et al.
    (arXiv:2509.07983) §4.1.1 — real held-out low-GRAVY sequence init, 10%-mask
    partial refinement, 20-50 rounds, always keep the last round. Concept score:
    continuous ΔGRAVY (final - init). No folding. Needs
    `scripts/build_property_contrast.py` to have been run first (auto-built here if
    missing — see `--contrast`). `--property` picks which of hydrophobicity/charge/
    instability is steered.

Both share: Part 0 (off-manifold diagnostic — does steering raise GLP diffusion loss,
worse at higher alpha?), Part 1 (`glp_correct`, the SDEdit activation-space cleanup),
and Part 3 analysis (Pareto plot, three-regime breakdown, rescue sanity check). See
`docs/PLAN.md` §6.6 and the pasted spec for the full protocol.

`plm-sae` (github.com/edithvillegas/plm-sae, the codebase §3.4 names) was checked
directly (not assumed absent): its `interpretability/` scripts only correlate SAE
activations with Swiss-Prot annotation spans (no sequence generation, no
masking/refinement loop, no C2H2 or any other pattern detector — structural or
otherwise). The PAPER (arXiv:2502.09135 §4.2, not in the released code) verifies
zinc-finger hits with an external tool -- Sathyaseelan, Patro & Rathinavelan (2023,
Pattern Recognition 135:109134), a sequence-pattern-+-HMM-profile predictor, not a
hand-written regex and not a folded-structure geometric check. We don't have that tool
(MN5 is offline); `C2H2_RE` below is our own regex approximation of the C-x-C...H-x-H
spacing villegas describes in prose, not a reproduction of their actual detector --
treat any "villegas" comparison in this codebase as that approximation, and the Pfam
zf-C2H2 HMMER scan mentioned below as the closest already-benchmarked stand-in for
their HMM-profile-based method. Folding here supplies pLDDT (naturalness), not concept
detection. It also ships its own SAE (`evillegasgarcia/sae_esm2_6_l3`, same hook layer,
different architecture/training run) — not used here; this experiment clamps
InterPLM's SAE, per the spec's own Setup section.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.data.activation_extractor import ActivationExtractor
from glp_plm.diffusion import flow_matching as fm
from glp_plm.diffusion.sampler import sample_on_manifold, sample_on_manifold_guided
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval import baselines as bl
from glp_plm.eval.mahalanobis import MahalanobisModel
from glp_plm.eval import probing_1d as pr
from glp_plm.eval import probing_f1 as pf
from glp_plm.eval.probing_1d import balanced_indices
from glp_plm.eval.steering_properties import (PROPERTIES, SCORE_ALL_KEYS, get_property,
                                              score_all)
from glp_plm.experiments import RunLogger
from glp_plm.experiments import style
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed

import re

AA20 = "ACDEFGHIKLMNPQRSTVWY"
# Spec's C2H2 zinc-finger pattern: Cys-X(2-4)-Cys-X(12)-His-X(3-5)-His.
C2H2_RE = re.compile(r"C.{2,4}C.{12}H.{3,5}H")
# Looser variant (wider spacer tolerances) to check whether the strict spec pattern is
# undercounting real zinc-finger-like structure the strict regex just misses by a residue
# or two, vs. the motif genuinely not being there. `⚠ CALIBRATION` (2026-08-19): benchmarked
# against real ground truth below -- this one is NOT a safe stand-in for C2H2_RE, keep for
# continuity only, never quote its hit rate as evidence on its own.
C2H2_RE_LOOSE = re.compile(r"C.{1,6}C.{9,15}H.{1,7}H")
# PROSITE PS00028 -- the real, independently curated C2H2 zinc-finger signature
# (ExPASy/PROSITE database; https://prosite.expasy.org/PS00028), not something derived
# from this project. Adds a conserved hydrophobic/aromatic residue C2H2_RE doesn't check.
# `⚠ CALIBRATION` (2026-08-19): benchmarked on real Swiss-Prot whole-protein sequences
# (positive = has >=1 `Zinc finger_C2H2-type` domain instance, negative = no zinc-finger
# annotation of any kind, scanning the FULL sequence not the known span -- same protocol
# `c2h2_concept_score` uses on generated sequences):
#   detector                         val F1  test F1  val recall  val precision
#   PROSITE_RE (this one)             0.766   0.851      78.3%        75.0%
#   C2H2_RE (strict, above)           0.712   0.750      91.3%        58.3%
#   real Pfam zf-C2H2 HMM (PF00096.33, via pyhmmer hmmsearch -- the literal profile
#     model behind the "Pfam family match" HALF of Villegas-Garcia & Ansuini's actual
#     verification step (arXiv:2502.09135 §4.2: Sathyaseelan et al. 2023's tool, which
#     checks known zinc-finger motifs AND Pfam family matches -- we only reproduce the
#     Pfam half; see the module docstring above)
#                                      0.683   0.524      60.9%        77.8%
#   C2H2_RE_LOOSE (above)             0.145   0.135      91.3%         7.9%
# PROSITE_RE wins on both splits, including against the literal HMM-based method --
# a single 23-residue finger embedded in a full-length protein often doesn't clear
# HMMER's default significance threshold in isolation, so the profile-HMM route is
# NOT strictly the more lenient/faithful option it might seem. This is the primary
# concept detector from here on; C2H2_RE is kept only for continuity with earlier
# results in docs/steering_history.md.
C2H2_RE_PROSITE = re.compile(r"C.{2,4}C.{3}[LIVMFYWC].{8}H.{3,5}H")


# --------------------------------------------------------------------------- #
#  Steering primitives (SAE clamp / diff-of-means) — both raw-activation-in/out
# --------------------------------------------------------------------------- #
def sae_clamp(sae, x: torch.Tensor, feat_idxs, alpha: float) -> torch.Tensor:
    """Encode `x`, clamp feature(s) `feat_idxs` (int or list of ints — clamping more
    than one simultaneously is how arXiv:2502.09135 gets from 1.7% to 13% zinc-finger
    hits, see `select_zinc_finger_features`) to `alpha * activation_rescale_factor`
    each, decode back to raw activation space. `x` is raw (un-standardized).

    Adds back the SAE's own reconstruction error (`x_norm - decode(encode(x_norm))`)
    on top of the clamped decode, i.e. `x* = fdec(f*) + (x - fdec(f))` — the
    recon+error convention `docs/INTERPLM_MAP.md`'s steering row points at, and the
    one arXiv:2502.09135 (§3.4 eq. 7-8) uses. Without it, everything the SAE
    dictionary fails to reconstruct (not just the target feature) gets zeroed out of
    the activation on every steered position — extra off-manifold distortion beyond
    what the clamp itself needs."""
    idxs = [feat_idxs] if isinstance(feat_idxs, int) else list(feat_idxs)
    x_norm, orig_norms = sae._normalize_input_and_get_norms(x)
    feats = sae.encode(x_norm).clone()
    error = x_norm - sae.decode(feats)
    for idx in idxs:
        feats[..., idx] = alpha * sae.activation_rescale_factor[idx]
    x_hat = sae.decode(feats) + error
    return sae._unnormalize_output(x_hat, orig_norms)


def sae_scale_shift(sae, x: torch.Tensor, feat_idxs, a: float, b: float) -> torch.Tensor:
    """z*_k = a*z_k + b (Villegas Garcia & Ansuini, arXiv:2502.09135 Eq. 7-8): scale-and-
    shift the feature's OWN naturally-arising activation, as opposed to `sae_clamp`'s hard
    set to an absolute target value regardless of what the model actually produced. Same
    recon-error add-back convention (Eq. 8) as `sae_clamp`.

    `a=1, b=0` is the algebraic identity (`feats` unmodified -> `x_hat = decode(feats) +
    (x_norm - decode(feats)) = x_norm` exactly, same cancellation `diffmean_clamp`'s
    alpha=0 relies on) — the natural no-intervention anchor for this formula, unlike
    `sae_clamp` where alpha=0 would ablate the feature (see `make_steer_fn`)."""
    idxs = [feat_idxs] if isinstance(feat_idxs, int) else list(feat_idxs)
    x_norm, orig_norms = sae._normalize_input_and_get_norms(x)
    feats = sae.encode(x_norm).clone()
    error = x_norm - sae.decode(feats)
    for idx in idxs:
        feats[..., idx] = a * feats[..., idx] + b
    x_hat = sae.decode(feats) + error
    return sae._unnormalize_output(x_hat, orig_norms)


def diffmean_clamp(v: torch.Tensor, x: torch.Tensor, alpha: float) -> torch.Tensor:
    """h_tilde = h + alpha*v, renormalized to ||h|| (arXiv:2509.07983 Eq. 1: 'the edited
    activations are rescaled to have the same norm as h before being passed to the next
    layer'). `x`, `v`, and the output are all raw (un-standardized) activation space,
    same convention as `sae_clamp`. Unlike `sae_clamp`, alpha=0.0 is naturally the
    null-baseline (x_new == x exactly, renorm is a no-op) — no special-casing needed."""
    orig_norm = x.norm(dim=-1, keepdim=True)
    x_new = x + alpha * v.to(x.device)
    new_norm = x_new.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return x_new * (orig_norm / new_norm)


def glp_flow_energy(model, z: torch.Tensor, t_fix: float = 0.1, n_rep: int = 8) -> torch.Tensor:
    """Monte-Carlo flow-matching loss at a fixed time, used as the energy E(h) whose
    gradient the geodesic arm descends. Same estimator as
    `scripts/adhoc_geodesic_steering.py`, so the two measurements are comparable."""
    t = torch.full((z.shape[0],), t_fix, device=z.device)
    tot = 0.0
    for _ in range(n_rep):
        eps = torch.randn_like(z)
        tb = t.unsqueeze(-1)
        tot = tot + ((model((1 - tb) * z + tb * eps, t) - (eps - z)) ** 2).mean(-1)
    return tot / n_rep


def diffmean_geodesic(v: torch.Tensor, x: torch.Tensor, alpha: float, *, model,
                      scaler: Scaler, n_steps: int = 10, eta: float = 0.05,
                      t_energy: float = 0.1, n_rep: int = 8) -> torch.Tensor:
    """Geodesic counterpart of `diffmean_clamp`: reach the same destination along a path
    that stays in high density, instead of jumping there in a straight line.

    `n_steps` predictor steps of `alpha/n_steps * v`, each followed by one corrector step
    down grad E in STANDARDIZED space (the space the GLP is trained in), then the same
    norm restoration `diffmean_clamp` applies, so the two arms are matched on ||h||.

    alpha=0 is an exact identity only if n_steps=0; with alpha=0 the predictor contributes
    nothing but the corrector still moves h toward higher density, which is deliberate:
    that is the geodesic arm's own alpha=0 drift, and it must be differenced out the same
    way the correction's is (Appendix, steering_attributable).
    """
    orig_norm = x.norm(dim=-1, keepdim=True)
    step = alpha / max(n_steps, 1)
    h = x
    for _ in range(n_steps):
        h = h + step * v.to(h.device)
        z = scaler.standardize(h).detach().requires_grad_(True)
        with torch.enable_grad():
            g = torch.autograd.grad(glp_flow_energy(model, z, t_energy, n_rep).sum(), z)[0]
        h = scaler.destandardize(z - eta * g).detach()
    new_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return h * (orig_norm / new_norm)


def select_zinc_finger_features(sae, processed: Path, layer: int, concept: str,
                                top_n: int = 1, n_shards: Optional[int] = None,
                                max_pos: int = 3000, neg_per_pos: float = 1.0,
                                shortlist_k: int = 64, seed: int = 0):
    """Top-`top_n` SAE features for `concept`, ranked by InterPLM's own validated
    criterion — domain-adjusted F1, selected on valid / confirmed on test
    (`glp_plm/eval/probing_f1.py`, a faithful port of
    `interplm/analysis/concepts/calculate_f1.py`, `docs/INTERPLM_MAP.md:16`) — not
    plain AUC. AUC is rank-only and can't tell a feature that's precise to the C2H2
    motif apart from one merely correlated with the *annotated span* (e.g. the
    Lys/Arg/Glu-rich linker most C2H2 arrays are strung together with): measured on
    an earlier steering pass, the AUC-only pick (feature 7033, val AUC 0.952) peaked
    on Arg/Glu/Lys in 79% of 90 generations and on His in 0% — a linker-composition
    proxy, not a genuine Cys-X(2-4)-Cys-X(12)-His-X(3-5)-His detector; clamping it
    can't produce a motif it was never detecting. F1 (precision-at-a-real-threshold,
    recall per domain instance) is the criterion that would have caught this.

    AUC is still used for a cheap `shortlist_k`-candidate shortlist on a balanced
    subsample (`pr.topk_filter`, same filter/budget run_probing.py's own F1 path
    uses) before the exact, prevalence-correct F1 pass, which needs the full split
    and would be too slow to run over all 10240 features from a cold start.

    arXiv:2502.09135 §4.1 measures a single clamped latent finding the C2H2 motif in
    only 3/180 generations (1.7%) vs. 24/180 (13%) when clamping its two most
    prominent zinc-finger latents together — `top_n=2` is there to close that gap,
    not just a knob.

    `⚠ BUGFIX` (2026-08-19): must load with `binarize=False` -- `pf.run_concept_f1`
    needs the raw domain-instance-index integers to compute `recall_per_domain` for
    a domain-level concept (`is_aa_level_concept("Zinc finger_C2H2-type") == False`).
    This function used to omit it, silently taking `sl.load_split`'s default
    `binarize=True`, which collapses every domain instance to the same value (1) --
    `n_domains` then degenerates to 1 regardless of how many the split actually has
    (9 in valid for this concept, confirmed), so recall becomes a trivial "did this
    feature fire on ANY positive residue at all" instead of "what fraction of the 9
    real occurrences did it detect." That rewards narrow, lucky, single-instance
    features over ones that actually generalize -- exactly the failure mode already
    caught independently in feature 7033 (a linker-composition proxy, not a motif
    detector, see above) and 6311 (AUC 0.52 on this concept's own balanced subsample,
    i.e. near chance). `compare_zinc_finger_methods.py` (InterPLM-exact, Villegas-
    Garcia) and `run_probing.py` (`binz = args.metric == "auc"`) already got this
    right; only this function's own picks (6158, 4421) were selected under the
    degenerate recall. Re-run feature selection after this fix before trusting any
    F1 number this function reports for a domain-level concept."""
    acts_val, labels_val, names = sl.load_split(processed, "valid", layer, n_shards=n_shards,
                                                binarize=False)
    assert concept in names, f"{concept!r} not in eval store concepts (have e.g. {names[:5]}...)"
    acts_test, labels_test, _ = sl.load_split(processed, "test", layer, n_shards=n_shards,
                                              binarize=False)
    y_val_full = labels_val[concept].to_numpy().astype(int)
    y_test_full = labels_test[concept].to_numpy().astype(int)

    # Shortlist on a balanced subsample (mirrors run_probing.py's f1 path exactly:
    # the valid split is ~5M residues, and a dense (N, 10240) float32 SAE-feature
    # bank over all of them is ~207GB — an OOM kill at ~236GB RSS the hard way).
    sub_rows = balanced_indices((y_val_full > 0).astype(int), max_pos, neg_per_pos, seed=seed)
    sub_feats = bl.sae_bank(sae, acts_val[sub_rows].float()).numpy()
    shortlist = pr.topk_filter(sub_feats, (y_val_full[sub_rows] > 0).astype(int), shortlist_k)
    del sub_feats

    def bank(split: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        acts = acts_val if split == "valid" else acts_test
        return bl.sae_bank(sae, acts[rows].float()).numpy()[:, cols]

    # Repeated single-best F1 selection (InterPLM's own protocol, called top_n times,
    # dropping the previous winner each round) rather than reimplementing its grid —
    # `run_concept_f1` already does select-on-valid/confirm-on-test end to end.
    feat_idxs, val_f1s, test_f1s = [], [], []
    remaining = shortlist
    for _ in range(top_n):
        res = pf.run_concept_f1(bank, acts_val.shape[0], acts_test.shape[0],
                                y_val_full, y_test_full, remaining, concept, "sae")
        feat_idxs.append(res.feature_index)
        val_f1s.append(res.val_f1)
        test_f1s.append(res.test_f1)
        remaining = remaining[remaining != res.feature_index]
    return feat_idxs, val_f1s, test_f1s


# --------------------------------------------------------------------------- #
#  GLP: per-sample diffusion loss (Part 0) and SDEdit correction (Part 1)
# --------------------------------------------------------------------------- #
# `diffusion_loss` moved to glp_plm.diffusion.flow_matching.per_sample_loss (reused by
# manifold-region Step 3b's path-plausibility check); kept as a local alias so every
# existing call site here is unchanged.
diffusion_loss = fm.per_sample_loss


@torch.no_grad()
def glp_correct(model, scaler: Scaler, acts_raw: torch.Tensor, t_start: float = 0.5,
                num_steps: int = 20, device: str = "cpu",
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """SDEdit cleanup: standardize -> sample_on_manifold -> destandardize. `acts_raw`
    is raw (un-standardized), same convention as `sae_clamp`'s input/output."""
    z0 = scaler.standardize(acts_raw.float().to(device))
    z_clean = sample_on_manifold(model, z0, num_steps=num_steps, t_start=t_start, generator=generator)
    return scaler.destandardize(z_clean).cpu()


def glp_guide(model, scaler: Scaler, acts_raw: torch.Tensor, v: torch.Tensor,
              guidance_scale: float, t_start: float = 0.7, num_steps: int = 20,
              device: str = "cpu", generator: Optional[torch.Generator] = None
              ) -> torch.Tensor:
    """On-manifold steering with NO separate correction: the GLP does both jobs at once.

    `--steer-mode guided`'s operator. Where the default mode clamps the activation off the
    manifold and then runs `glp_correct` to repair it, this runs ONE guided reverse
    integration in which the push along `v` is applied at every Euler step. There is no
    edit for a correction to undo, so the arm has no `glp_correct` call in it at all and
    the clamp is the identity.

    `guidance_scale` carries the sign: negative steers the property down. It replaces
    alpha, and is NOT in alpha's units — alpha is a multiple of 1/||v||, this is a
    fraction of the state's norm per unit time (see `sample_on_manifold_guided`), which is
    why it is directly comparable across properties where raw alpha is not.
    """
    z0 = scaler.standardize(acts_raw.detach().float().to(device))
    vd = v.to(device).float()

    def target_fn(z, t):
        # the contrast vector lives in RAW activation units, so de-standardize before
        # projecting — otherwise the target is the projection onto a rescaled direction,
        # silently reweighting dimensions by their activation variance
        return (scaler.destandardize(z) * vd).sum(dim=-1)

    z = sample_on_manifold_guided(model, z0, target_fn, num_steps=num_steps,
                                  t_start=t_start, guidance_scale=guidance_scale,
                                  generator=generator)
    return scaler.destandardize(z).detach().cpu()


def make_sequence_scorer(kind: str, *, model=None, scaler=None, maha=None, extractor=None,
                         device: str = "cpu", n_repeats: int = 1,
                         generator: Optional[torch.Generator] = None):
    """`kind -> f(seq) -> float`, HIGHER IS BETTER, so every caller can plainly argmax.

    The scorers that rank a finished sequence by how typical its own activations are:

    - `glp`: negated per-sample diffusion loss of the re-embedded sequence. The expensive
      reference.
    - `mahalanobis`: negated mean Mahalanobis distance of the same activations. The cheap
      one (Zhang et al. App. F price the GLP at ~90x this).
    - `random`: an actual random draw. This is not a joke option, it is the control that
      makes best-of-N interpretable: taking the best of N candidates improves the result
      partly just by having drawn N times, and without this arm a `glp` best-of-N gain
      cannot be separated from that. Any best-of-N result reported without it is
      uninterpretable.
    - `last`: constant, i.e. keep whatever came last — the no-selection baseline.

    Both activation-based scorers RE-EMBED the finished discrete sequence rather than
    reading the internal steered activation, so what they score is what the decoder
    actually produced. `diffusion_loss` is used here only for ranking candidates against
    each other at fixed alpha; its absolute value stays banned as a quality metric
    (CLAUDE.md, docs/steering_history.md §19.3 — both arms score below the
    real-activation baseline).
    """
    if kind == "last":
        return lambda seq: 0.0
    if kind == "random":
        return lambda seq: float(torch.rand((), generator=generator))
    if kind == "glp":
        if model is None or scaler is None or extractor is None:
            raise ValueError("the glp scorer needs model, scaler and extractor")

        def glp_score(seq: str) -> float:
            acts = torch.from_numpy(extractor.extract_single(seq)).float()
            return -float(diffusion_loss(model, scaler, acts, n_repeats=n_repeats,
                                         device=device, generator=generator).mean())
        return glp_score
    if kind == "mahalanobis":
        if maha is None or extractor is None:
            raise ValueError("the mahalanobis scorer needs --mahalanobis and an extractor")

        def maha_score(seq: str) -> float:
            acts = torch.from_numpy(extractor.extract_single(seq)).float()
            return -float(maha.distance(acts).mean())
        return maha_score
    raise ValueError(f"unknown scorer {kind!r}")


def select_best_candidate(generate_once: Callable[[], str], n_candidates: int,
                          scorer: Callable[[str], float]
                          ) -> Tuple[str, List[Tuple[str, float]]]:
    """Generate `n_candidates` sequences and return the highest-scoring one, plus all of
    them with their scores so the spread is recordable rather than thrown away.

    Keeping the losers' scores is what lets a later analysis check whether selection
    actually had anything to choose between — a best-of-N whose candidates all score the
    same is a no-op dressed up as a method, and it looks identical to a working one if
    only the winner is written down.
    """
    cands = []
    for _ in range(max(1, n_candidates)):
        seq = generate_once()
        cands.append((seq, scorer(seq)))
    best = max(cands, key=lambda t: t[1])[0]
    return best, cands


# --------------------------------------------------------------------------- #
#  Part 0 — off-manifold diagnostic (shared by both experiments)
# --------------------------------------------------------------------------- #
def run_off_manifold_diagnostic(model, scaler, clamp_fn: Callable[[torch.Tensor, float], torch.Tensor],
                                alphas, baseline_acts, out_dir: Path, run: RunLogger, device: str,
                                n_repeats: int, seed: int, experiment: str,
                                correct_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None):
    """`clamp_fn(acts_raw, alpha) -> acts_raw` is steering-method-agnostic (SAE-clamp or
    diff-of-means) — Part 0 only needs the raw-activation-in/raw-activation-out contract.
    `experiment` ("A"/"B") is recorded as a CSV column per the spec's output schema, even
    though the two experiments already write to separate out-dirs."""
    g = torch.Generator(device=device).manual_seed(seed)
    loss_baseline = diffusion_loss(model, scaler, baseline_acts, n_repeats=n_repeats,
                                   device=device, generator=g)

    rows = [{"experiment": experiment, "alpha": "baseline", "corrected": False,
             "sample_idx": i, "diffusion_loss": float(v)} for i, v in enumerate(loss_baseline)]
    means = {"baseline": float(loss_baseline.mean())}
    means_corr: Dict[Any, float] = {}
    for alpha in alphas:
        steered = clamp_fn(baseline_acts.to(device), alpha)
        loss_a = diffusion_loss(model, scaler, steered, n_repeats=n_repeats,
                                device=device, generator=g)
        rows += [{"experiment": experiment, "alpha": alpha, "corrected": False,
                  "sample_idx": i, "diffusion_loss": float(v)} for i, v in enumerate(loss_a)]
        means[alpha] = float(loss_a.mean())
        line = (f"[diagnostic-{experiment}] alpha={alpha:<6} mean diffusion loss = "
                f"{means[alpha]:.5f}  (baseline {means['baseline']:.5f})")
        if correct_fn is not None:
            # One SDEdit pass on the clamped activations, NO generation loop. Isolates the
            # correction operator from the masked-Gibbs iteration: if the loss comes back to
            # ~baseline here but sequences still collapse at this alpha during generation,
            # the collapse is the Gibbs loop compounding, not SDEdit failing on a single
            # clamped activation (and vice versa).
            loss_c = diffusion_loss(model, scaler, correct_fn(steered), n_repeats=n_repeats,
                                    device=device, generator=g)
            rows += [{"experiment": experiment, "alpha": alpha, "corrected": True,
                      "sample_idx": i, "diffusion_loss": float(v)} for i, v in enumerate(loss_c)]
            means_corr[alpha] = float(loss_c.mean())
            line += f" -> corrected {means_corr[alpha]:.5f}"
            # Fraction of the clamp's excess loss one correction pass removes. Only meaningful
            # once the clamp actually moved the loss: at small alpha the excess is ~0 (or
            # negative — clamping can sit marginally *below* baseline), and dividing by it
            # produces garbage like "-1294% recovered". Report the residual-vs-baseline there
            # instead, which stays interpretable. Values >100% are real and mean the correction
            # pushed the activation to a *higher*-density region than the unsteered original.
            excess = means[alpha] - means["baseline"]
            if excess > 0.02 * means["baseline"]:
                line += (f" (recovers {(means[alpha] - means_corr[alpha]) / excess:+.1%} "
                         "of the excess)")
            else:
                line += (f" (clamp barely moved the loss: excess {excess:+.5f}; corrected sits "
                         f"{means_corr[alpha] - means['baseline']:+.5f} vs baseline)")
        print(line, flush=True)

    csv_path = out_dir / "off_manifold_diagnostic.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "alpha", "corrected", "sample_idx",
                                          "diffusion_loss"])
        w.writeheader()
        w.writerows(rows)

    monotonic = all(means[alphas[i]] <= means[alphas[i + 1]] + 1e-9 for i in range(len(alphas) - 1))
    if not monotonic:
        print(f"[diagnostic-{experiment}] WARNING: loss did not rise monotonically with alpha — "
              "reconsider the off-manifold framing before proceeding (spec Part 0 step 5).")
    run.log_summary(**{f"diagnostic_{experiment}_means": means,
                       f"diagnostic_{experiment}_monotonic": monotonic})
    if means_corr:
        run.log_summary(**{
            f"diagnostic_{experiment}_means_corrected": means_corr,
            # only where the clamp moved the loss enough for the ratio to mean anything
            f"diagnostic_{experiment}_excess_recovered": {
                str(a): ((means[a] - means_corr[a]) / (means[a] - means["baseline"]))
                for a in means_corr
                if means[a] - means["baseline"] > 0.02 * means["baseline"]},
        })

    style.apply_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.5))
    xs = [str(a) for a in alphas]
    sems = [float(np.std([r["diffusion_loss"] for r in rows if r["alpha"] == a]) / np.sqrt(
        max(sum(1 for r in rows if r["alpha"] == a), 1))) for a in alphas]
    ax.errorbar(xs, [means[a] for a in alphas], yerr=[1.96 * s for s in sems],
               marker="o", color=style.steering_arm_color(False), label="steered")
    if means_corr:
        sems_c = [float(np.std([r["diffusion_loss"] for r in rows
                                if r["alpha"] == a and r["corrected"]]) / np.sqrt(
            max(sum(1 for r in rows if r["alpha"] == a and r["corrected"]), 1))) for a in alphas]
        ax.errorbar(xs, [means_corr[a] for a in alphas], yerr=[1.96 * s for s in sems_c],
                   marker="o", color=style.steering_arm_color(True),
                   label="steered + one correction pass (no generation)")
    ax.axhline(means["baseline"], color=style.BASELINE, linestyle="--", label="baseline (unsteered)")
    ax.set_xlabel("steering strength alpha")
    ax.set_ylabel("GLP diffusion loss (mean ± 95% CI)")
    ax.set_title("GLP diffusion loss vs. steering strength")
    ax.legend()
    fig_path = style.save_fig(fig, run.figures_dir / "off_manifold_diagnostic.png")
    print(f"[diagnostic-{experiment}] wrote {csv_path} + {fig_path} (monotonic={monotonic})")


def _stub_ipython_if_broken() -> None:
    """MN5's PYTHON/3.11.5 module ships a `_sqlite3` extension built against
    `sqlite3_deserialize`, which RHEL9's system libsqlite3 (`sqlite-libs-3.34.1`,
    built without SQLITE_ENABLE_DESERIALIZE) doesn't export — so plain `import
    sqlite3` fails there. `nnsight` only imports IPython for `get_ipython()`, to
    detect an interactive/notebook session (always False in a batch job); the
    real IPython package pulls in its `history` submodule, which needs sqlite3.
    Stub just that one function instead of depending on a cluster library fix —
    a no-op everywhere the real import already works fine (e.g. local dev).

    matplotlib's figure-canvas init also probes `IPython.version_info` (to
    decide whether it needs to patch an interactive-backend GUI loop, N/A in
    a batch job) — give the stub a `version_info` past its `>= (8, 24)` gate
    so it takes the same no-op branch as "IPython not installed"."""
    import sys

    if "IPython" in sys.modules:
        return
    try:
        import IPython  # noqa: F401
    except Exception:
        import types
        stub = types.ModuleType("IPython")
        stub.get_ipython = lambda: None
        stub.version_info = (8, 24, 0, "")
        sys.modules["IPython"] = stub


# --------------------------------------------------------------------------- #
#  Part 1/2 — shared masked-Gibbs generation loop with per-round steering
# --------------------------------------------------------------------------- #
class ESMSteerer:
    """ESM2 forward pass with selective hidden-state override at the hook layer.

    Wraps InterPLM's own nnsight-based steering entrypoint
    (interplm.sae.intervention.get_esm_output_with_intervention) rather than a
    hand-rolled forward hook — it already handles the layer-i/i+1 input/output
    namespace clash correctly (see that module's docstring)."""

    def __init__(self, model_name: str, layer: int, device: str):
        _stub_ipython_if_broken()
        from nnsight import NNsight
        from transformers import AutoTokenizer, EsmForMaskedLM

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()
        # nnsight 0.7's Envoy.__init__ (NNsight's base class) takes no `device` kwarg
        # (InterPLM's fidelity.py reference targets nnsight>=0.5.7's older API, which
        # did) — the model is already placed on `device` above, nothing else needed.
        self.nn_model = NNsight(self.model)
        self.layer = layer
        self.device = device
        self.valid_aa_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(a) for a in AA20], dtype=torch.long
        )

    def forward(self, token_ids: torch.Tensor, attn_mask: torch.Tensor,
               override: Optional[torch.Tensor] = None):
        from interplm.sae.intervention import get_esm_output_with_intervention

        return get_esm_output_with_intervention(
            self.model, self.nn_model, token_ids, attn_mask, self.layer, override
        )


def random_aa_init_tokens(tok, length: int, generator: torch.Generator) -> torch.Tensor:
    """Uniform-random canonical-AA init (spec Part 2A step 1: "full-length sequence of
    randomly sampled amino acids, not [MASK]") -> (1, length+2) with cls/eos."""
    aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA20], dtype=torch.long)
    idx = torch.randint(0, len(AA20), (length,), generator=generator)
    tokens = torch.full((1, length + 2), tok.pad_token_id, dtype=torch.long)
    tokens[0, 0], tokens[0, -1] = tok.cls_token_id, tok.eos_token_id
    tokens[0, 1:length + 1] = aa_ids[idx]
    return tokens


def seq_to_init_tokens(tok, seq: str) -> torch.Tensor:
    """Tokenize a real sequence (spec Part 2B step 1: a held-out low-GRAVY starting
    point) -> (1, len(seq)+2) with cls/eos."""
    ids = [tok.cls_token_id] + [tok.convert_tokens_to_ids(a) for a in seq] + [tok.eos_token_id]
    return torch.tensor([ids], dtype=torch.long)


def _sample_positions(logits_slice: torch.Tensor, valid_ids: torch.Tensor,
                      mode: str, temperature: float,
                      generator: Optional[torch.Generator]) -> torch.Tensor:
    """logits_slice: (k, vocab) on CPU. Restricted to the 20 canonical AA tokens."""
    masked = torch.full_like(logits_slice, float("-inf"))
    masked[:, valid_ids] = logits_slice[:, valid_ids]
    if mode == "argmax":
        return masked.argmax(dim=-1)
    probs = torch.softmax(masked / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def masked_gibbs_generate(steerer: ESMSteerer, init_tokens: torch.Tensor,
                          steer_fn: Callable[[torch.Tensor], torch.Tensor],
                          correct_fn: Callable[[torch.Tensor], torch.Tensor],
                          mask_fraction: float, n_rounds: int, stabilize_tol: float,
                          sample_mode: str, temperature: float,
                          generator: torch.Generator, device: str,
                          selection: str = "random", n_mutations: Optional[int] = None,
                          no_revisit: bool = False,
                          score_vec: Optional[torch.Tensor] = None,
                          density_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                          price_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                          diag_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
                          select_fn: Optional[Callable[[int, str], float]] = None,
                          log_fn: Optional[Callable[[int, str], None]] = None,
                          stop_fn: Optional[Callable[[int, torch.Tensor], bool]] = None,
                          site_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
                          sel_lambda: float = 1.0,
                          rank_fn: Optional[Callable[[int, float, float], None]] = None,
                          gain_aa: Optional[torch.Tensor] = None,
                          sel_nu: float = 0.0,
                          sel_prescreen: Optional[float] = None,
                          degen_fn: Optional[Callable[[int], None]] = None,
                          kfin_fn: Optional[Callable[[int, int], None]] = None,
                          corr_selection: str = "all",
                          n_correct: Optional[int] = None,
                          steer_scope: str = "masked",
                          corr_rank_fn: Optional[Callable[[int, float], None]] = None
                          ) -> str:
    """Shared masked-Gibbs refinement loop (spec Part 2A/2B): starting from
    `init_tokens` (already containing cls/eos, shape (1, L+2)), run `n_rounds` of
    (mask a `mask_fraction`-random subset of the L interior positions -> forward ->
    steer+correct those positions' layer-4 activations (UPDATE-TOKENS) -> forward
    again with the override -> resample). `mask_fraction=1.0` makes every round a
    full-sequence resample (Exp A, plm-sae §3.4); a smaller fraction makes it an
    incremental partial refinement (Exp B, Huang et al. §4.1.1). There is no
    unsteered warm-up round: every one of `n_rounds` is steered — `init_tokens`
    itself supplies the starting sequence directly (random-AA for A, a real held-out
    sequence for B).

    `diag_fn(round_idx, clamped, corrected)`, if given, is called each round with the
    steered activations before SDEdit and the same positions after — lets a caller
    measure whether the correction is doing anything at the point it's applied.

    `select_fn(round_idx, seq) -> float`, if given, is called after every round
    (round_idx=-1 for `init_tokens` itself) with the sequence decoded so far, scoring
    it from the sequence's own natural (unclamped) properties. The round with the
    highest score is returned instead of unconditionally the last one — Exp A's
    `z_k`-argmax selection (arXiv:2502.09135 §3.4); pass `select_fn=None` for Exp B
    (always last round, and for Exp A's no-clamp anchor arm — spec's selection
    caveat: applying the argmax criterion to an *unsteered* run just cherry-picks the
    best-looking round out of `n_rounds`, inflating the anchor).

    `log_fn(round_idx, seq)`, if given, is called every round purely for
    diagnostic/pilot logging (e.g. per-round GRAVY trajectory for Exp B's round-count
    pilot) — unlike `select_fn` it has no effect on which round is returned.

    `stop_fn(round_idx, clean_acts) -> bool` (step 3B) is called at the end of every
    round with the CURRENT sequence's clean layer-4 activations, shape (L, d); returning
    True breaks the loop, so the sequence receives `round_idx + 1` rounds. The whole
    stopping POLICY lives in the caller's closure — this loop only asks and obeys, which
    is what keeps the adaptive arm and its preset-round control running byte-identical
    code everywhere except the one decision. Costs one extra clean forward per round,
    paid only by arms that actually monitor.

    `site_fn(round_idx, positions)`, if given, is called each round with the 0-based
    interior positions this round masked, purely for bookkeeping. It exists because the
    ranking selectors have a failure mode uniform masking cannot have: the score is
    recomputed every round from the CURRENT sequence, so a position whose score stays
    lowest is re-picked every round, and 30 rounds of k edits can touch as few as k
    distinct residues. Whether a selector spends its budget broadly or re-writes one
    patch is not visible in the efficacy or foldability numbers, so it has to be counted
    separately (see `sites_*` in the Exp B CSV).

    `no_revisit=True` draws each round's positions from the ones NOT YET resampled
    instead of from all L, so `1/mask_fraction` rounds cover every position exactly
    once and none twice — the schedule Huang et al. and Zhang et al. (arXiv:2608.18597
    App. A) use. This is not a tuning knob, it changes what the loop IS: drawing from
    all L every round makes re-predicting an already-rewritten position (conditioned on
    a context that is itself partly synthetic) a Gibbs step, i.e. a Markov chain that
    mixes away from its initial condition — which is what the measured start-independent
    fixed point (post = 0.171 + 0.200*start, r=-0.98 between a start set's foldability
    and what it loses) actually is. Drawing without replacement makes the loop a bounded
    one-pass edit instead, so the starting protein cannot be mixed away. The loop stops
    early once every position has been resampled, so n_rounds above 1/mask_fraction is
    inert under this flag."""
    tok = steerer.tokenizer
    tokens = init_tokens.clone().to(device)
    L = tokens.shape[1] - 2
    attn = torch.ones_like(tokens)

    def decode() -> str:
        ids = tokens[0, 1:L + 1].tolist()
        return "".join(tok.convert_ids_to_tokens(i) for i in ids)

    best_seq, best_score = None, float("-inf")
    if select_fn is not None:
        best_seq = decode()
        best_score = select_fn(-1, best_seq)

    # Every selection rule takes the same edit budget k: --n-mutations when given (Huang et
    # al.'s fixed T, which is a COUNT and not a fraction, so it cannot be expressed as a
    # mask fraction across sequences of different length), else round(mask_fraction * L).
    # `random` honours it too, because the control for "their rule at their T" has to be
    # "uniform masking at the same T" -- otherwise the comparison confounds WHICH positions
    # move with HOW MANY. No run predating this passed --n-mutations, so none changes.
    k = n_mutations if n_mutations else max(1, round(mask_fraction * L))
    k = min(max(1, k), L)
    # Positions still eligible this round. Under --mask-without-replacement this shrinks
    # as positions get used up (the pool Huang et al. draw from); otherwise it stays all
    # L and every `cand` index below is the identity, so the RNG draw is byte-identical to
    # what this loop did before the flag existed and existing runs still reproduce.
    pending = torch.arange(L)
    for round_idx in range(n_rounds):
        if no_revisit and pending.numel() == 0:
            break
        cand = pending
        kk = min(k, cand.numel())
        if selection == "relatedness" and score_vec is not None:
            # Huang et al. Algorithm 1 lines 4-6: score every token by cosine similarity of its
            # representation to the steering vector (their Eq. 4) and mutate the T LOWEST —
            # the residues most opposed to the target property.
            #
            # This is not a refinement, it is the difference between targeted mutagenesis and
            # rewriting the protein. Uniform random masking touches every position eventually
            # (~3x per position over 30 rounds at 10%), so it destroys residues that are
            # already right — measured, that costs the fold: the starting proteins fold at
            # pTM 0.501 and five rounds of random masking already drops them to 0.256, with no
            # steering and no correction involved. Relatedness ranking never touches a position
            # that already agrees with the property.
            with torch.no_grad():
                _, h_clean = steerer.forward(tokens, attn, override=None)
            reps = h_clean[0, 1:L + 1, :].float()
            sims = F.cosine_similarity(reps, score_vec.to(reps.device).float().expand_as(reps),
                                       dim=-1)
            order = torch.argsort(sims[cand.to(sims.device)])[:kk].cpu()
        elif selection == "confidence":
            # Confidence-frozen remasking (MaskGIT / LLaDA / Dream mask-predict rule, applied
            # here to refinement): freeze the residues the MLM already endorses and remask only
            # the k it finds most surprising. Confidence at a position is the model's probability
            # of the CURRENT residue given its context, p(x_i | x_context), computed on the
            # unmasked sequence — a low value means "given the neighbours, this residue looks
            # wrong", exactly the residues worth resampling; a high value means the residue is
            # well-determined and rewriting it only risks the fold. Same edit budget k as random,
            # so this is a controlled swap of WHICH positions move, not how many. Unlike
            # relatedness this needs no steering vector, so it is defined at alpha=0 too — which
            # is the arm where the random loop's foldability collapse was measured (pTM
            # 0.501 -> 0.256 in five rounds with no steering). Deterministic bottom-k for v1;
            # running-max persistence and stochastic (Gumbel) selection are the noted v2 knobs.
            with torch.no_grad():
                logits_clean, _ = steerer.forward(tokens, attn, override=None)
            lg = logits_clean[0, 1:L + 1, :].float()
            valid = steerer.valid_aa_ids.to(lg.device)
            masked_lg = torch.full_like(lg, float("-inf"))
            masked_lg[:, valid] = lg[:, valid]
            probs = torch.softmax(masked_lg, dim=-1)
            cur = tokens[0, 1:L + 1].to(probs.device)
            conf = probs.gather(1, cur.unsqueeze(1)).squeeze(1)
            order = torch.argsort(conf[cand.to(conf.device)])[:kk].cpu()
        elif selection in ("off_manifold", "typical") and density_fn is not None:
            # Step 3A: let the PRIOR choose where to edit. `density_fn` returns the GLP's
            # per-position flow-matching loss on the current (unmasked) activations, so a
            # HIGH value means "this residue's activation is atypical for real proteins".
            #
            # The two directions are opposite hypotheses about what an edit budget is for,
            # and only the experiment can say which (if either) beats a random mask at the
            # same k:
            #   off_manifold -- rewrite what the prior finds least protein-like, i.e. spend
            #                   the budget repairing the sequence's own worst residues;
            #   typical      -- rewrite what it finds most ordinary, on the view that a
            #                   well-determined residue is the cheapest one to change.
            # Both are ranked on the SAME k as random, so this swaps WHICH positions move,
            # never how many -- the matched-budget requirement the plan fixes in advance.
            with torch.no_grad():
                _, h_clean = steerer.forward(tokens, attn, override=None)
            dens = density_fn(h_clean[0, 1:L + 1, :]).to(cand.device).float()
            # descending for off_manifold (highest loss first), ascending for typical
            keys = -dens if selection == "off_manifold" else dens
            order = torch.argsort(keys[cand])[:kk].cpu()
        elif (selection == "intersection" and score_vec is not None
              and density_fn is not None):
            # §83: the positions BOTH parents call bad — a CONJUNCTION on the selected
            # set, not a sum on the scores. `composite` (sel_lambda) and `gain`+nu are the
            # sum shapes and both were discarded against the chord between their parents
            # (§39.1, §40); GPS-2 was the filter shape (§43). This is the set-intersection
            # shape, and the reason it is worth a cell at low T rather than at the
            # fifteen-rule grid's T=10% is §74 check 6: the expansion loop below stops at
            # k_final = 9.6% of L (8M) / 17.4% (650M) at T=1%, against 33.6% / 24.7% at
            # T=10%, so at a small budget the kept positions sit in genuinely narrow joint
            # tails instead of in positions both parents merely call mediocre.
            #
            # NOT the same rule as `interaction` despite the near-collision in the name:
            # that one is a contrast of the push x repair square (GAIN_RULES), scored per
            # position from the decoder's marginals. This one takes two existing rankings
            # and intersects their top-k sets.
            #
            # BADNESS POLARITY, which is where this rule is easy to get silently wrong:
            # the two parents are worst at OPPOSITE ends of their own scores —
            # relatedness is worst at LOW cosine to the steering vector, the prior's loss
            # is worst at HIGH value. Converting both to "higher = worse" before any
            # top-k is what makes the intersection the set of jointly-bad positions; take
            # the top-k of the raw scores and one of the two contributes its BEST
            # residues, which is a rule nobody designed.
            with torch.no_grad():
                _, h_clean = steerer.forward(tokens, attn, override=None)
            reps = h_clean[0, 1:L + 1, :].float()
            sims = F.cosine_similarity(reps, score_vec.to(reps.device).float().expand_as(reps),
                                       dim=-1)
            dens = density_fn(h_clean[0, 1:L + 1, :]).to(cand.device).float()
            bad_rel = (-sims).to(cand.device).float()[cand]
            bad_den = dens[cand]
            n_c = cand.numel()
            # Ranks within the candidate pool, 0 = worst residue on that axis.
            rank_rel = torch.empty(n_c, dtype=torch.long)
            rank_rel[torch.argsort(-bad_rel, stable=True).cpu()] = torch.arange(n_c)
            rank_den = torch.empty(n_c, dtype=torch.long)
            rank_den[torch.argsort(-bad_den, stable=True).cpu()] = torch.arange(n_c)
            # The expansion loop, in closed form. A position is in
            # top_k(A) & top_k(B) exactly when max(rank_A, rank_B) < k, so growing k until
            # the intersection holds T members and taking its members IS taking the T
            # smallest max-ranks, and k_final is the T-th smallest max-rank plus one. Done
            # this way rather than as a literal `while` loop for two reasons: it cannot
            # run off the end (the loop's `k < L` guard can exit with fewer than T members
            # and the spec does not say what to do then — here there are always at least T
            # because max-rank is a total preorder on the whole pool), and the ORDER the
            # members come out in is the order they entered, which is the only tie-break
            # the loop itself defines. Slicing the intersection in one parent's order, as
            # "(top_k(A) & top_k(B))[:T]" literally reads, would make the rule asymmetric
            # in its two parents at exactly the T=2 where that choice decides everything.
            entry = torch.maximum(rank_rel, rank_den)
            order = torch.argsort(entry, stable=True)[:kk]
            # Free diagnostic, and it is what says whether the rule had anything to do:
            # k_final ~ T means the two parents agree on this protein and the intersection
            # adds nothing to either; k_final ~ L/2 means they contradict and the selected
            # pair is near-arbitrary. §74 check 5 measured rho(L, s_p) = +0.317 at 650M,
            # positive in 17 of 20 proteins, so the parents are NOT independent axes at
            # this host — an argument against this rule, recorded before it ran.
            if kfin_fn is not None:
                kfin_fn(round_idx, int(entry[order].max().item()) + 1)
        elif selection in PRICE_RULES and price_fn is not None:
            # GPS-L (§55): rank by what the EDIT COSTS in typicality, which is a different
            # quantity from where the activation already sits. `price_fn` returns the
            # per-position paired delta
            #     dL_i = L(steer(h_i)) - L(h_i)
            # under the run's OWN steer_fn, so the operator is `diffmean_clamp` including
            # the renormalisation and this round's own alpha and sign -- not `h + alpha*v`.
            # That distinction is the reason this rule is worth a cell at all: §38.5
            # screened the quantity on the raw un-renormalised operator with independent
            # noise per term, and §55 measures both of those choices to matter.
            #
            #   edit_price    -- mask where the edit is CHEAPEST in typicality, the
            #                    "where the property and the prior agree" hypothesis;
            #   edit_price_hi -- its mirror, the expensive end, which exists because a
            #                    one-sided rule cannot distinguish "the cheap end helps"
            #                    from "this axis orders residues at all" (§28's mirror).
            with torch.no_grad():
                _, h_clean = steerer.forward(tokens, attn, override=None)
            dl = price_fn(h_clean[0, 1:L + 1, :]).to(cand.device).float()
            keys = dl if selection == "edit_price" else -dl
            # STRUCTURAL DEGENERACY, same shape as the gain rules' below and hitting the
            # same arms: at alpha=0 steer_fn IS the identity, so both terms of the paired
            # delta are the same forward on the same (t, eps) and every key is EXACTLY 0.
            # Common random numbers are what make it exactly rather than approximately
            # zero, which would otherwise leave the rule ranking pure MC noise. argsort on
            # a constant returns 0,1,2,..., so without this the alpha=0 control arm would
            # mask the N-terminal T residues every round and be a position artefact. Same
            # numeric test, same uniform fallback, same bookkeeping.
            if float(keys[cand].std()) < 1e-9:
                if degen_fn is not None:
                    degen_fn(round_idx)
                order = torch.randperm(cand.numel(), generator=generator)[:kk]
            else:
                order = torch.argsort(keys[cand])[:kk].cpu()
        elif selection in ("gain", "repair", "interaction") and gain_aa is not None:
            # Rank by what the edit BUYS, which is the quantity every other rule is a
            # proxy for and none of them ranks. `_steered_marginal_matrix` gives the
            # decoder's conditional distribution at every position under this round's own
            # steer+correct, so the expected property change at i is closed form:
            #   gain_i = E_steered[score(aa)] - E_alpha0[score(aa)]
            # Differenced against the SAME position's alpha=0 distribution, not against
            # the residue that is there, for the reason finding 1 fixes everywhere else --
            # the correction shifts composition on its own (+1.15 GRAVY, Leu +5.9pp at
            # alpha=0), so an undifferenced gain credits the steering with the correction's
            # fixed bias. Measured on 11,221 held-out residues the two rankings agree only
            # at rho=+0.275, and it is the DIFFERENCED one that the offline screen found
            # buys 4.1x the property of every existing rule at matched T.
            #
            # `sel_nu` blends in the prior's typicality on within-pool z-scores, so nu
            # reads as "SD of property given up per SD of typicality bought" -- a common
            # unit the composite's dimensionless rank weight never had. nu=0 is pure gain.
            # High `dens` enters with a PLUS because that is the editable end (off_manifold
            # masks the highest loss) and the only damage proxy with an end-to-end
            # foldability win behind it (+4.27 pLDDT, §38.3). The pseudo-likelihood cost is
            # deliberately NOT the second term: it is nearly a monotone function of
            # p(current) (rho=+0.921), i.e. almost exactly the `confidence` score, and
            # `confidence` is the one rule measured to collapse into junk (§17.2).
            #
            # Costs 4 batched forwards per round against the other rules' 1, and runs the
            # SDEdit correction over all L positions rather than the k being edited. That
            # is the price of scoring the edit instead of the residue.
            #
            # THE THREE MODES ARE THREE CELLS OF ONE 2x2. Each position has an expected
            # property under four pipelines -- push on/off crossed with repair on/off --
            # and the rules differ only in which contrast of that square they rank by:
            #
            #              repair ON   repair OFF
            #   push ON      s_ps         s_p0
            #   push OFF     s_0s         s_00
            #
            #   gain        = s_ps - s_0s   effect of the PUSH, repair held on
            #   repair      = s_ps - s_p0   effect of the REPAIR, push held on
            #   interaction = (s_ps - s_p0) - (s_0s - s_00)
            #
            # Why all three rather than just `gain`: `gain` runs SDEdit in BOTH of its
            # terms, so the prior is needed to compute it but differences out of the
            # ranking -- it orders positions by how well the push works, with the prior
            # held fixed. That makes it the rule that maximises the property and NOT the
            # rule that demonstrates the prior is doing the work. `repair` is the same
            # quantity whose whole-sequence version is this project's central result (the
            # naive-vs-corrected gap, +0.19 -> +0.53 at alpha=5), measured per position for
            # the first time: where does the repair make the output head listen.
            # `interaction` is how much more the repair buys BECAUSE the push happened, and
            # is the one contrast that cannot exist without a generative model -- a
            # covariance can score typicality but cannot map an off-manifold activation
            # back, which is what produces these distributions at all.
            #
            # Cost, measured rather than reasoned: the marginal cost per generation at
            # R8xT4 on an H100 is <0.2s for off_manifold (below this measurement's noise),
            # 1.73s for `gain` and 3.31s for `interaction`. So `interaction` is 1.9x `gain`,
            # almost exactly its ratio of forwards (8 vs 4) -- which refutes the guess that
            # its two extra matrices would be nearly free for carrying no SDEdit. What
            # dominates is the ESM forward over the batch of L masked variants, not the
            # diffusion. Absolute numbers stay small at this scale (a 240-row cell is ~8
            # min, against ~9 min to FOLD the same sequences), but the scaling is the ESM
            # forward's: batch L of length L, so quadratic in length, and 80x worse at 650M.
            # If it ever binds, score a random subsample of candidates instead of all L.
            sc = gain_aa.to(device).float()
            ident = lambda t: t

            # GPS-2 (§42.2): PRESCREEN by the cheap density score, then rank the survivors
            # by the expensive gain. A conjunction, not a sum -- `sel_nu` adds the prior's
            # opinion to gain's so a high gain can override a terrible density, and this
            # cannot: a site the prior dislikes never enters the pool. §40 measured the sum
            # and found no interior optimum, which is what motivates trying the other shape.
            #
            # `sel_prescreen` is the pool size m: a fraction of the candidates when in
            # (0, 1], an absolute count above 1. m=1.0 keeps every candidate and reproduces
            # pure gain byte-for-byte (the argsort below is over the same set in the same
            # order), m=k collapses to off_manifold because the pool is exactly the budget.
            # So this is again a one-parameter family whose ENDS are two existing rules --
            # but the interpolation is in the pool rather than the score, and the cost FALLS
            # as m shrinks.
            #
            # The null to beat was fixed before this ran, and it is not "better than
            # random": §42.3 measured gain to be orthogonal to density (Spearman -0.057,
            # top-4 overlap 0.031 against a 0.027 null), so a gain-top site survives the
            # pool with probability ~m/L. The compute saved and the best gain sites
            # discarded are therefore the SAME fraction, and "same ranking but cheaper" is
            # already dead. GPS-2 only counts if the conjunction lands ABOVE the chord
            # between pure gain and pure off_manifold -- the statistic that killed nu.
            pool_sel = torch.arange(cand.numel())
            if sel_prescreen is not None and density_fn is not None:
                m = (int(round(sel_prescreen * cand.numel())) if sel_prescreen <= 1.0
                     else int(sel_prescreen))
                # Never below the edit budget: a pool smaller than k would make the
                # "rank by gain" step vacuous and silently turn the arm into off_manifold
                # without saying so in the run name.
                m = max(kk, min(m, cand.numel()))
                # A full pool must be a literal NO-OP, not a prescreen that happens to
                # keep everything. Measured, not assumed: the first version ranked by
                # density unconditionally, so at m=1.0 `positions` came out in DENSITY
                # order rather than position order. The set was the same, but the batch
                # order changed, argsort broke its near-ties differently, and the
                # trajectories diverged from round 1 -- the identity smoke against pure
                # gain failed on every sequence. Skipping the branch keeps m=1.0
                # byte-identical, which is what makes the blended points comparable to
                # the parent cell they are differenced against.
                if m < cand.numel():
                    with torch.no_grad():
                        _, h_pre = steerer.forward(tokens, attn, override=None)
                    d_pre = density_fn(h_pre[0, 1:L + 1, :]).to(cand.device).float()
                    pool_sel = torch.argsort(-d_pre[cand])[:m].cpu()
            positions = cand[pool_sel]

            def _exp_score(sf, cf):
                return (_steered_marginal_matrix(steerer, tokens, sf, cf, device,
                                                 positions=positions).exp()
                        * sc).sum(-1)

            if selection == "gain":
                raw = _exp_score(steer_fn, correct_fn) - _exp_score(ident, correct_fn)
            elif selection == "repair":
                raw = _exp_score(steer_fn, correct_fn) - _exp_score(steer_fn, ident)
            else:
                raw = ((_exp_score(steer_fn, correct_fn) - _exp_score(steer_fn, ident))
                       - (_exp_score(ident, correct_fn) - _exp_score(ident, ident)))
            # `raw` is already restricted to `positions` (the pool), in pool order, so
            # it is NOT re-indexed by cand here as it was before the prescreen existed.
            keys = raw.float()
            # STRUCTURAL DEGENERACY, and it hits exactly the control arms. Both of these
            # contrasts collapse to identically zero in conditions the grid always runs:
            # `repair` is s(push,repair) - s(push,no-repair), so in the NAIVE arm -- where
            # correct_fn IS the identity -- both terms are the same forward and every key
            # is 0; `interaction` adds a second cancellation and is zero whenever the push
            # is off, i.e. at alpha=0 in BOTH arms. A zero key vector is not a tie the
            # ranking resolves: argsort returns 0,1,2,...,T, so the rule would silently
            # mask the FIRST T residues every round and the arm meant to be the control
            # would be a position-0 artefact instead. Measured on the smoke: naive came
            # out identical (+0.026) for both rules, which is that artefact.
            #
            # Falling back to a uniform draw is the honest reading -- the contrast carries
            # no information here, and "no information" is what the random control already
            # means -- and it keeps the differencing against alpha=0 valid. Detected
            # numerically rather than from (selection, alpha, corrected) so any further
            # cancellation I have not reasoned through is caught too.
            if float(keys.std()) < 1e-9:
                if degen_fn is not None:
                    degen_fn(round_idx)
                # Uniform among the candidates, and NOT blended with dens: nu weights the
                # property term against the prior's, and with no property term left the
                # blend would quietly turn this arm into `off_manifold` instead of a
                # control.
                order = torch.randperm(cand.numel(), generator=generator)[:kk]
            else:
                if sel_nu:
                    with torch.no_grad():
                        _, h_clean = steerer.forward(tokens, attn, override=None)
                    dens = density_fn(h_clean[0, 1:L + 1, :]).to(keys.device).float()[
                        positions.to(keys.device)]
                    z = lambda x: (x - x.mean()) / (x.std() + 1e-12)
                    keys = z(keys) + sel_nu * z(dens)
                # argsort is over the POOL, so map back to cand-space: everything
                # downstream (perm = cand[order], and no_revisit's keep[order]) indexes
                # candidates, and handing it pool indices would mask the wrong residues.
                order = pool_sel[torch.argsort(-keys)[:kk].cpu()]
        elif (selection == "composite" and score_vec is not None
              and density_fn is not None):
            # Edit where the property is wrong AND the prior finds the residue odd: a
            # weighted sum of the two existing rules' NORMALISED RANKS within the
            # candidate pool, so `sel_lambda=0` IS relatedness and `sel_lambda -> inf` IS
            # off_manifold and the sweep has both existing arms as its endpoints rather
            # than being a third unpaired arm.
            #
            # Ranks, not z-scores, for two reasons measured rather than assumed: the two
            # scores live on incomparable scales (cosine in [-1,1] against a GLP energy
            # around 0.84-1.03), and the energy has a long right tail, so with z-scores a
            # single extreme residue eats the whole budget. Ranks are scale-free and make
            # sel_lambda mean "how much the prior's opinion weighs against the property's".
            #
            # What to expect, recorded before any cell runs: on held-out residues the two
            # rankings are ANTI-correlated (Spearman -0.446) and their top-4 sets overlap
            # at chance (0.000 vs a 0.027 null), so their extremes barely intersect and a
            # middling lambda picks residues that are mid-rank on BOTH axes rather than
            # extreme on either. That may be the best trade or the worst of both; `rank_fn`
            # records the selected residues' mean normalised rank per axis so a null result
            # can be read as "it chose the bland middle" instead of being guessed at.
            with torch.no_grad():
                _, h_clean = steerer.forward(tokens, attn, override=None)
            reps = h_clean[0, 1:L + 1, :].float()
            sims = F.cosine_similarity(reps, score_vec.to(reps.device).float().expand_as(reps),
                                       dim=-1)
            dens = density_fn(reps).to(sims.device).float()
            c = cand.to(sims.device)
            denom = max(1, c.numel() - 1)
            # 1.0 = highest priority: most opposed to the target (relatedness masks the
            # LOWEST cosine) and least typical (off_manifold masks the HIGHEST loss).
            prio_prop = 1.0 - torch.argsort(torch.argsort(sims[c])).float() / denom
            prio_dens = 1.0 - torch.argsort(torch.argsort(-dens[c])).float() / denom
            order = torch.argsort(-(prio_prop + sel_lambda * prio_dens))[:kk].cpu()
            if rank_fn is not None:
                sel = order.to(prio_prop.device)
                rank_fn(round_idx, float(prio_prop[sel].mean()),
                        float(prio_dens[sel].mean()))
        else:
            order = torch.randperm(cand.numel(), generator=generator)[:kk]
        perm = cand[order]
        if site_fn is not None:
            site_fn(round_idx, perm)
        if no_revisit:
            keep = torch.ones(pending.numel(), dtype=torch.bool)
            keep[order] = False
            pending = pending[keep]
        pos = (perm + 1).to(device)
        prev = tokens[0, pos].clone()
        tokens[0, pos] = tok.mask_token_id

        _, hidden = steerer.forward(tokens, attn, override=None)
        if steer_scope in ("all", "probe"):
            # §63: PUSH EVERYWHERE, REPAIR WHERE IT HURT. Huang et al. §3.2 steer every
            # token; this repo has always steered only the T masked ones, which CLAUDE.md
            # carries as the untested deviation. Here the push goes to ALL L residue
            # positions, so the context the LM head reads is steered too, and the
            # correction is then aimed at a subset chosen from the whole protein rather
            # than from the T that happened to be masked this round.
            #
            # This is the pool §59 never had. At R8xT4 that experiment chose m of T=4 and
            # its null could not be told from insufficient power; here the candidate pool
            # is L (~134), so `off_manifold` and `random` disagree on nearly every pick.
            #
            # Note the cost asymmetry against §59.5: there `correct_fn` ran on all T and
            # the unchosen rows were thrown away, so m<T bought nothing. Here it runs on
            # the chosen rows ONLY -- with L candidates, correcting all of them would be
            # ~30x the work -- so a small `n_correct` is genuinely cheaper, and the
            # density pass is over L rows of a d-dim tensor, not a second LM forward.
            all_pos = torch.arange(1, L + 1, device=device)
            acts = hidden[0, all_pos, :]
            clamped = steer_fn(acts.to(device)).to(hidden.dtype).to(device)
            n_all = clamped.shape[0]
            if corr_selection == "all" or n_correct is None or n_correct >= n_all:
                corrected = correct_fn(clamped).to(hidden.dtype).to(device)
                # Every row repaired, so `probe` has nothing to revert and reduces to
                # `all`. Refused at parse time; defined here so the override below has one
                # expression instead of a special case.
                keep = torch.arange(n_all, device=clamped.device)
            else:
                if corr_selection == "random":
                    keep = torch.randperm(n_all, generator=generator)[:n_correct]
                else:
                    if density_fn is None:
                        raise ValueError("--steer-scope all with --correct-selection "
                                         "off_manifold/on_manifold needs a density "
                                         "source (--density-source)")
                    dens = density_fn(clamped).to(clamped.device).float()
                    keys = -dens if corr_selection == "off_manifold" else dens
                    keep = torch.argsort(keys)[:n_correct]
                    if corr_rank_fn is not None:
                        corr_rank_fn(round_idx, float(dens.std()))
                keep = keep.to(clamped.device)
                corrected = clamped.clone()
                corrected[keep] = correct_fn(clamped[keep]).to(hidden.dtype).to(device)
            if diag_fn is not None:
                # Deliberately (clamped, corrected) over all L in BOTH scopes, not the
                # rows that survive into the override: it answers "did SDEdit move the
                # activations it was given", which has to mean the same thing in `all` and
                # `probe` for the two cells' diagnostics to be comparable at all.
                diag_fn(round_idx, clamped, corrected)
            # The only thing this branch owns is `override`; everything after it --
            # resample, decode, select, stop, convergence -- is shared with the masked
            # path below, so the two scopes cannot drift apart in the tail.
            override_all = hidden.clone()
            if steer_scope == "all":
                override_all[0, all_pos, :] = corrected
            else:
                # §63.1: PUSH AS A PROBE. The push went everywhere so the prior could rank
                # everywhere, but only three kinds of row survive into the forward pass:
                #   - the m repaired rows      -> steered, then corrected
                #   - the T masked rows        -> steered, uncorrected unless also repaired
                #   - everything else          -> ORIGINAL activation, untouched
                # The masked T are exempted from the revert on purpose. They are the only
                # positions whose tokens get resampled this round, so reverting them too
                # would leave the push reaching the decoder through context alone, and a
                # null would then be a statement about the push having no steered site to
                # read rather than about the repair's aim.
                #
                # Order matters: write the push at the masked T first, then the repaired
                # rows, so a position that is BOTH masked and selected keeps its corrected
                # value rather than the bare `clamped` one.
                base = acts.to(hidden.dtype).to(device).clone()
                base[perm.to(base.device)] = clamped[perm.to(clamped.device)]
                base[keep.to(base.device)] = corrected[keep.to(corrected.device)]
                override_all[0, all_pos, :] = base
        else:
            override_all = None
            acts = hidden[0, pos, :]
            clamped = steer_fn(acts.to(device)).to(hidden.dtype).to(device)
            corrected = correct_fn(clamped).to(hidden.dtype).to(device)
        # §59: TARGETED CORRECTION. Correct only `n_correct` of the T steered positions,
        # chosen by how the prior scores the STEERED state -- `density_fn(clamped)`, not
        # `density_fn(acts)`. That distinction is the whole rule: `off_manifold` (§28)
        # ranks the state BEFORE steering to choose where to EDIT; this ranks the state
        # AFTER steering to choose where to REPAIR. The unchosen positions keep `clamped`,
        # i.e. they are steered but never corrected.
        #
        # `n_correct >= T` leaves `corrected` untouched and so reproduces every pre-§59
        # run byte for byte -- the identity smoke §43's own identity check justifies.
        #
        # `random` is the mandatory dose control: correcting FEWER positions is itself an
        # intervention, so a targeted-vs-all gap conflates "where" with "how much". Only
        # targeted-vs-random at matched m isolates the prior's aim. It draws from the same
        # `generator` as the site draw above, so the two stay on one RNG stream.
        T_pos = clamped.shape[0]
        if (override_all is None and corr_selection != "all"
                and n_correct is not None and n_correct < T_pos):
            if corr_selection == "random":
                keep = torch.randperm(T_pos, generator=generator)[:n_correct]
            else:
                if density_fn is None:
                    raise ValueError("--correct-selection off_manifold/on_manifold needs "
                                     "a density source (--density-source)")
                dens = density_fn(clamped).to(clamped.device).float()
                # off_manifold: repair where the STEERED state is least protein-like
                # (highest loss first). on_manifold: the mirror, per §28's rule that a
                # one-sided selector cannot tell a null from a flat axis.
                keys = -dens if corr_selection == "off_manifold" else dens
                keep = torch.argsort(keys)[:n_correct]
                if corr_rank_fn is not None:
                    corr_rank_fn(round_idx, float(dens.std()))
            merged = clamped.clone()
            merged[keep.to(clamped.device)] = corrected[keep.to(clamped.device)]
            corrected = merged
        if override_all is None:
            if diag_fn is not None:
                diag_fn(round_idx, clamped, corrected)
            override = hidden.clone()
            override[0, pos, :] = corrected
        else:
            # `--steer-scope all` already built it, diagnostics included: the push covers
            # every residue, so there is no second place to write it.
            override = override_all

        logits, _ = steerer.forward(tokens, attn, override=override)
        new_tok = _sample_positions(logits[0, pos].detach().cpu(), steerer.valid_aa_ids,
                                    sample_mode, temperature, generator)
        tokens[0, pos] = new_tok.to(device)

        cur_seq = None
        if select_fn is not None or log_fn is not None:
            cur_seq = decode()
        if log_fn is not None:
            log_fn(round_idx, cur_seq)
        if select_fn is not None:
            score = select_fn(round_idx, cur_seq)
            if score > best_score:
                best_seq, best_score = cur_seq, score

        # Step 3B: ask the stopping policy whether this sequence is done. Placed before
        # the convergence break so the policy sees every round it would have seen, and
        # given the CLEAN activations of the sequence as it now stands -- the same
        # statistic 3A ranked positions by, read at sequence level.
        if stop_fn is not None:
            with torch.no_grad():
                _, h_now = steerer.forward(tokens, attn, override=None)
            if stop_fn(round_idx, h_now[0, 1:L + 1, :]):
                break

        changed = (tokens[0, pos] != prev).float().mean().item()
        if changed < stabilize_tol:
            break

    return best_seq if select_fn is not None else decode()


def resolve_beam_prop_weights_by_key(property_key: str) -> Dict[str, float]:
    """GPS-S's per-residue weights for `property_key`, validated at parse time.

    Derived from `substitution_weights`, which reads them off the registry's own `score`
    rather than from a second copy of the Kyte-Doolittle table (CLAUDE.md: one definition
    per thing — a drifted copy here would make the steering term disagree with the very
    metric it is scored against). Raises for a non-compositional property, which is the
    honest failure: `instability` is a dipeptide sum and has no per-residue weight.

    Unlike `gain`'s `property_aa_scores`, which is GRAVY-only because `charge_at_pH`'s
    terminal terms "do not distribute over positions", charge IS available here: the
    terminal term cancels in a substitution delta, exactly at interior positions (checked
    at 7e-17) and to within 4.4e-3 at the two termini, which `substitution_delta_check`
    measures rather than assumes. That residual is ~1% of a measured charge effect and
    touches 2 of L positions.
    """
    from glp_plm.eval.steering_properties import substitution_weights

    return substitution_weights(property_key)


def order_beam_prop_weights(steerer: ESMSteerer, w: Dict[str, float]) -> List[float]:
    """`w` as a list aligned to `steerer.valid_aa_ids`, which is the order the beam's
    (L, 20) score matrix uses."""
    letters = steerer.tokenizer.convert_ids_to_tokens(steerer.valid_aa_ids.tolist())
    missing = [c for c in letters if c not in w]
    if missing:
        raise ValueError(f"no substitution weight for {missing}; valid_aa_ids and the "
                         "registry's canonical alphabet disagree")
    return [float(w[c]) for c in letters]


def _steered_marginal_matrix(steerer: ESMSteerer, tokens: torch.Tensor,
                             steer_fn: Callable[[torch.Tensor], torch.Tensor],
                             correct_fn: Callable[[torch.Tensor], torch.Tensor],
                             device: str,
                             positions: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Build the per-position conditional log-prob matrix A (L, 20) for `tokens`, under
    the SAME per-position steering + GLP correction masked_gibbs uses. A[i,:] is the
    model's log-distribution over the 20 canonical AAs at position i when position i is
    masked and its layer-4 activation is steered+corrected — i.e. the true (masked-marginal)
    pseudo-likelihood term for that position, made steering-aware.

    All L single-position-masked variants are forwarded as ONE batch of L, so the whole
    matrix costs two batched forwards (one clean to read each masked position's activation,
    one with the steered+corrected override to read its logits) rather than 2L sequential
    passes. This is what makes the beam search's "all single-substitution neighbour PLLs come
    free from A" trick (arXiv:2603.10302) cheap here.

    `positions` restricts the batch to a subset of the interior positions, returning
    (len(positions), 20) in that order instead of (L, 20). This is what makes a prescreen
    actually cheaper rather than merely selective: the BATCH is the cost (L variants of
    length L, quadratic in length, 80x worse at 650M), so narrowing the candidate set
    without narrowing this batch would save nothing at all. Default None keeps all L,
    which is what the beam search needs and what every run predating the prescreen did."""
    L = tokens.shape[1] - 2
    pos = (torch.arange(L, device=device) if positions is None
           else positions.to(device).long())
    n = int(pos.numel())
    rows = torch.arange(n, device=device)             # batch index, NOT the position
    cols = pos + 1                                    # interior token positions 1..L
    batch = tokens.to(device).repeat(n, 1)            # (n, L+2)
    batch[rows, cols] = steerer.tokenizer.mask_token_id   # variant j masks position pos[j]
    attn = torch.ones_like(batch)

    _, hidden = steerer.forward(batch, attn, override=None)     # (L, L+2, d)
    acts = hidden[rows, cols, :].to(device)                     # (L, d) masked-pos activations
    corrected = correct_fn(steer_fn(acts).to(hidden.dtype).to(device)).to(hidden.dtype).to(device)
    override = hidden.clone()
    override[rows, cols, :] = corrected
    logits, _ = steerer.forward(batch, attn, override=override)  # (L, L+2, vocab)

    valid = steerer.valid_aa_ids.to(device)
    diag = logits[rows, cols][:, valid].float()                 # (L, 20) over canonical AAs
    return F.log_softmax(diag, dim=-1)


def steered_beam_search_generate(steerer: ESMSteerer, init_tokens: torch.Tensor,
                                 steer_fn: Callable[[torch.Tensor], torch.Tensor],
                                 correct_fn: Callable[[torch.Tensor], torch.Tensor],
                                 beam_width: int, n_edits: int, temperature: float,
                                 generator: torch.Generator, device: str,
                                 select_fn: Optional[Callable[[int, str], float]] = None,
                                 log_fn: Optional[Callable[[int, str], None]] = None,
                                 density_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                                 density_lambda: float = 0.0,
                                 density_mode: str = "resid",
                                 prop_weights: Optional[Sequence[float]] = None,
                                 prop_mu: float = 0.0,
                                 prop_sign: float = 1.0) -> str:
    """Temperature-annealed stochastic beam search over pseudo-log-likelihood (Ruffolo-style,
    arXiv:2603.10302), used here as an alternative decoder to masked_gibbs_generate. Instead
    of many rounds of blind masked-Gibbs resampling (which rewrites already-correct residues
    and collapses the fold to a fixed point), it makes only `n_edits` single-residue edits
    from the real seed, each chosen to maximise the sequence's steered pseudo-likelihood — few,
    natural, property-shifted edits.

    Steering enters exactly as in masked_gibbs: the marginal matrix A is built with
    `steer_fn`+`correct_fn` applied to each masked position's activation, so the whole PLL
    landscape is tilted toward the target property and kept on GLP's manifold. The property
    moves because A is steered; naturalness is preserved because beam search prefers high-PLL
    edits and makes few of them.

    Beam step: for each of the `beam_width` sequences, build A, read off every single-
    substitution neighbour's PLL for free (PLL(x') = PLL(x) - A[k,x_k] + A[k,x'_k]), add
    Gumbel noise to PLL/temperature (higher temperature = more diversity, per the paper's note
    that the softmax temperature scales the likelihood term but not the Gumbel term), and keep
    the global top-`beam_width`. Returns the highest-PLL sequence found (or, if `select_fn` is
    given, the highest-scoring one under it).

    `density_lambda` > 0 adds the prior's own per-position signal to that score — GPS-M and
    GPS-O of the §44 registry, selected by `density_mode`:

        score[k,a] = ΔPLL[k,a]/T  +  λ·z(term_k)  +  Gumbel

      "raw"   (GPS-M) term_k = the GLP's flow-matching loss at position k.
      "resid" (GPS-O) term_k = that loss with the part the decoder's OWN pppl already
              carries regressed out, fitted within this sequence's L positions.

    Why `resid` is the default. The beam's first term IS a pseudo-likelihood, and §21.5
    measured Spearman(GLP loss, pppl) = −0.589 — so a raw density term largely re-weights
    `ΔPLL` against itself rather than adding anything. Out of sample (§48) the residual's
    junk-removal replicates and a Mahalanobis residual built the same way does NOT, so the
    residual is the part that is specific to the trained prior. Its foldability half is
    k-dependent and much smaller than §21.5 claimed; read §48 before quoting an effect.

    The term is per POSITION, broadcast over the 20 substitutions, and that is a real
    limitation rather than an approximation: a masked position's activation does not depend
    on which residue you would write there, so this re-ranks WHERE to edit and never WHICH
    substitution to make. A per-substitution density would cost 20L forwards, against the
    two this takes. Note that "where to edit" is the axis §45.1 found saturated in Gibbs —
    but the beam picks edits from the whole (L, 20) landscape rather than masking a fixed
    budget, so that verdict does not transfer and is what this is for.

    Sign: positive λ prefers HIGH loss / HIGH residual, i.e. the `off_manifold` end, which
    is the direction measured to help in §28/§29. Negative λ gives the `typical` end.

    λ=0 (the default) skips the extra forward entirely and reproduces every pre-existing
    beam run byte-for-byte, including its RNG stream: the Gumbel draw is unchanged and the
    term is added after it.

    `prop_mu` > 0 adds **GPS-S** (§53), the first term on this branch that is
    per-SUBSTITUTION rather than per-position:

        score[k,a] = ΔPLL[k,a]/T  +  λ·z(term_k)  +  μ·z(σ·(w[a] − w[x_k]))  +  Gumbel

    where `w` is `substitution_weights(property)` and σ=`prop_sign` is +1 steering up, −1
    down. It exists because §52 located the beam's efficacy ceiling in the **acceptance**:
    α saturates by α=3 (20× buys +0.08), so the pushed marginals are proposing the
    substitutions and `ΔPLL` is vetoing them. Every term tried before this one — all
    fifteen Gibbs selection rules and both density modes — is per-position, so none of
    them can address which substitution is taken; §45.1 found that axis saturated and this
    one is untouched.

    It costs **zero** extra forward passes: for a compositional property the per-residue
    weight is exact, so the (L, 20) delta is a table lookup, against the density term's
    +18.3% per cell (§50). Non-compositional properties have no such weight and the
    resolver refuses them (`instability`: a dipeptide sum, see `substitution_weights`).

    The honest reading, fixed in advance (§53): μ does not use the prior, so if μ alone
    moved both axes the prior would be unnecessary. That is the point of the design — with
    μ holding efficacy, the corrected-vs-naive contrast becomes a test of the prior at
    matched efficacy, which no cell on this branch has had, because everywhere else the
    correction was *also* the efficacy source (§14.5, §51).

    μ=0 (the default) skips the term entirely and is byte-identical to a pre-existing run
    for the same reason λ=0 is: it is added after the Gumbel draw and touches no RNG."""
    tok = steerer.tokenizer
    L = init_tokens.shape[1] - 2
    valid_ids = steerer.valid_aa_ids.tolist()
    id_to_idx = {tid: j for j, tid in enumerate(valid_ids)}  # vocab id -> 0..19

    def decode(tokens: torch.Tensor) -> str:
        ids = tokens[0, 1:L + 1].tolist()
        return "".join(tok.convert_ids_to_tokens(i) for i in ids)

    def cur_idx(tokens: torch.Tensor) -> torch.Tensor:
        # 0..19 index of each interior residue; a non-canonical residue maps to -1 and is
        # treated as "always improvable" (its PLL term is dropped, so any AA substitution
        # there is a pure gain — the beam will replace it, which is the desired cleanup).
        return torch.tensor([id_to_idx.get(t, -1) for t in tokens[0, 1:L + 1].tolist()])

    best_seq, best_score = None, float("-inf")
    use_density = density_fn is not None and abs(density_lambda) > 0.0
    use_prop = prop_weights is not None and abs(prop_mu) > 0.0
    w_vec = (torch.tensor([float(x) for x in prop_weights], dtype=torch.float32)
             if use_prop else None)                              # (20,) in valid_ids order

    def prop_term(ci: torch.Tensor) -> torch.Tensor:
        """z-scored per-SUBSTITUTION property gain, (L, 20). See the docstring."""
        # current residue's weight per position; a non-canonical residue (ci = -1) has no
        # weight, so it is given the mean — any substitution there is then scored on the
        # incoming residue alone, matching how cur_lp drops its PLL term.
        w_cur = torch.where(ci >= 0, w_vec[ci.clamp(min=0)], w_vec.mean())
        pd = prop_sign * (w_vec.unsqueeze(0) - w_cur.unsqueeze(1))   # (L, 20)
        sd = float(pd.std())
        if not (sd > 1e-8) or not torch.isfinite(pd).all():
            return torch.zeros_like(pd)
        return (pd - pd.mean()) / sd

    def density_term(tokens: torch.Tensor, cur_lp: torch.Tensor) -> torch.Tensor:
        """z-scored per-position editability bonus from the prior; see the docstring."""
        with torch.no_grad():
            t = tokens.to(device)
            _, h_clean = steerer.forward(t, torch.ones_like(t), override=None)
        dens = density_fn(h_clean[0, 1:L + 1, :]).float().cpu()
        if density_mode == "resid":
            x = cur_lp.float()
            ok = torch.isfinite(x) & torch.isfinite(dens)
            if int(ok.sum()) > 2:
                ones = torch.ones(int(ok.sum()))
                design = torch.stack([ones, x[ok]], dim=1)
                beta = torch.linalg.lstsq(design, dens[ok].unsqueeze(1)).solution.squeeze(1)
                dens = dens - (beta[0] + beta[1] * x)
        sd = float(dens.std())
        if not (sd > 1e-8) or not torch.isfinite(dens).all():
            # A flat or non-finite term must contribute NOTHING rather than a NaN that
            # silently poisons every candidate's score (the `gain` family's degeneracy
            # lesson, SITE_COLUMNS).
            return torch.zeros(L)
        return (dens - dens.mean()) / sd

    def consider(tokens: torch.Tensor, round_idx: int):
        nonlocal best_seq, best_score
        seq = decode(tokens)
        if log_fn is not None:
            log_fn(round_idx, seq)
        score = select_fn(round_idx, seq) if select_fn is not None else None
        return seq, score

    # beam holds (tokens, pll); pll of the seed is filled on its first expansion
    beam = [(init_tokens.clone().to(device), None)]
    seed_seq, seed_score = consider(init_tokens, -1)
    if select_fn is not None:
        best_seq, best_score = seed_seq, seed_score

    for edit in range(n_edits):
        cands = []   # (noisy_score, raw_pll, new_tokens)
        for tokens, _ in beam:
            A = _steered_marginal_matrix(steerer, tokens, steer_fn, correct_fn, device).cpu()  # (L,20)
            ci = cur_idx(tokens)                                # (L,)
            # current-token log-prob per position (0 where non-canonical, so those positions'
            # neighbours are scored as a pure A[k,a] gain rather than a delta)
            cur_lp = torch.zeros(L)
            has = ci >= 0
            cur_lp[has] = A[has, ci[has].clamp(min=0)]
            base_pll = float(cur_lp.sum())
            delta = A - cur_lp.unsqueeze(1)                     # (L,20) PLL change per substitution
            # forbid the no-op (substituting a position's current residue for itself)
            for k in range(L):
                if ci[k] >= 0:
                    delta[k, ci[k]] = float("-inf")
            neigh_pll = base_pll + delta                        # (L,20)
            gumbel = -torch.log(-torch.log(torch.rand(L, 20, generator=generator).clamp_min(1e-12)))
            noisy = neigh_pll / max(temperature, 1e-6) + gumbel
            if use_density:
                noisy = noisy + density_lambda * density_term(tokens, cur_lp).unsqueeze(1)
            if use_prop:
                noisy = noisy + prop_mu * prop_term(ci)
            noisy[~torch.isfinite(neigh_pll)] = float("-inf")
            flat = noisy.flatten()
            kk = min(beam_width, int(torch.isfinite(flat).sum()))
            if kk == 0:
                continue
            # keep this beam's best-few to bound work; the real prune is the GLOBAL top-B below
            for t in torch.topk(flat, kk).indices.tolist():
                k, a = divmod(t, 20)
                nt = tokens.clone()
                nt[0, k + 1] = valid_ids[a]
                cands.append((float(flat[t]), float(neigh_pll[k, a]), nt))
        if not cands:
            break
        # global stochastic top-beam_width by the NOISY score (Gumbel-top-k = sampling B
        # without replacement from the PLL distribution at `temperature`)
        cands.sort(key=lambda x: x[0], reverse=True)
        beam = [(nt, pll) for _, pll, nt in cands[:beam_width]]
        for tokens, pll in beam:
            seq, score = consider(tokens, edit)
            if select_fn is not None:
                if score > best_score:
                    best_seq, best_score = seq, score
            elif pll > best_score:
                best_seq, best_score = seq, pll

    if best_seq is None:
        best_seq = decode(beam[0][0]) if beam else seed_seq
    return best_seq


# --------------------------------------------------------------------------- #
#  Evaluation primitives
# --------------------------------------------------------------------------- #
def c2h2_concept_score(seq: str, pattern: re.Pattern = C2H2_RE) -> float:
    return float(len(pattern.findall(seq)))


def max_homopolymer_run(seq: str) -> int:
    """Longest run of a single repeated residue — cheap red flag for degenerate/
    repetitive generations, which pseudo-perplexity alone can't distinguish from
    genuine fluency (a trivial repeat is easy for the MLM to predict, so it scores
    as "natural" by pppl while being biologically meaningless)."""
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best


# UniProtKB residue-composition statistics (%), the reference distribution for
# `composition_distance`. Kept as a plain constant (not derived from the eval store) so the
# naturalness axis doesn't shift between runs.
AA_BACKGROUND = {"A": 8.25, "R": 5.53, "N": 4.06, "D": 5.45, "C": 1.38, "Q": 3.93,
                 "E": 6.75, "G": 7.07, "H": 2.27, "I": 5.96, "L": 9.66, "K": 5.84,
                 "M": 2.42, "F": 3.86, "P": 4.70, "S": 6.56, "T": 5.34, "W": 1.08,
                 "Y": 2.92, "V": 6.87}


def composition_distance(seq: str) -> float:
    """L1 distance (percentage points, 0-200) between `seq`'s amino-acid composition and
    the UniProtKB background. Higher = less protein-like composition.

    A composition-aware companion to pseudo-perplexity, which on its own points the wrong
    way here: measured on Exp B's alpha=0 GLP-corrected arm, pppl *improves* (15.0 -> 13.9,
    i.e. reads as more natural) while the correction drives Leu to ~18% and Val to ~14%
    — roughly 2x their natural abundance — and mechanically adds +1.35 GRAVY with no
    steering applied. Those sequences pass `is_degenerate_sequence` (no long homopolymer
    run, >8 unique AAs), so that filter doesn't catch this either. Reported per row and
    summarized per (alpha, arm) so the drift is visible instead of being credited to
    steering.

    Read it COMPARATIVELY (naive vs corrected, across alpha), not against zero: a finite
    sequence can't match a 20-way background exactly, so this has a length-dependent
    sampling-noise floor (~40pp at the L~145 of Exp B's held-out inits). On that first run
    the naive arm sat flat at 41-48pp for every alpha while the corrected arm rose
    monotonically — 55pp at alpha=0 (no steering at all), 65pp at 0.5, 69pp at 2, 82pp at
    20 — i.e. the correction, not the steering, is what degrades composition."""
    if not seq:
        return float("nan")
    n = len(seq)
    counts = Counter(seq)
    return float(sum(abs(100.0 * counts.get(a, 0) / n - bg) for a, bg in AA_BACKGROUND.items()))


@torch.no_grad()
def sae_feature_activation(sae, acts_raw: torch.Tensor, feat_idxs, device: str):
    """Mean/max SAE activation of `feat_idxs` over all positions of a (raw,
    un-standardized) activation tensor — a softer, direct check of whether the
    target concept's own SAE feature(s) actually fired in the finished sequence,
    independent of the strict/loose C2H2 regex matching the raw amino acids."""
    idxs = [feat_idxs] if isinstance(feat_idxs, int) else list(feat_idxs)
    x_norm, _ = sae._normalize_input_and_get_norms(acts_raw.to(device))
    feats = sae.encode(x_norm)[..., idxs]
    return float(feats.mean()), float(feats.max())


@torch.no_grad()
def sae_feature_peak_position(sae, acts_raw: torch.Tensor, feat_idxs, device: str) -> int:
    """Residue index where `feat_idxs` activates most strongly (max across features,
    argmax across positions) — a validity check InterPLM's own dashboard uses to
    characterize what a feature detects: if 7033/3684 are genuine C2H2 detectors,
    their peak position should land on Cys/His far more than the ~10% (2/20
    canonical AAs) base rate."""
    idxs = [feat_idxs] if isinstance(feat_idxs, int) else list(feat_idxs)
    x_norm, _ = sae._normalize_input_and_get_norms(acts_raw.to(device))
    feats = sae.encode(x_norm)[..., idxs]
    if feats.dim() == 1:
        feats = feats.unsqueeze(-1)
    return int(feats.max(dim=-1).values.argmax().item())


@torch.no_grad()
def diffmean_projection(v: torch.Tensor, acts_raw: torch.Tensor, device: str):
    """Mean/max cosine similarity of `v` (the diff-of-means steering vector) against
    each position's raw activation (arXiv:2509.07983 Eq. 4's relatedness score) — a
    direct, SAE-independent check of whether the target direction is actually
    present in the finished sequence's own (unclamped, re-embedded) activations."""
    x = acts_raw.to(device).float()
    sim = F.cosine_similarity(x, v.to(device).float().expand_as(x), dim=-1)
    return float(sim.mean()), float(sim.max())


@torch.no_grad()
def diffmean_peak_position(v: torch.Tensor, acts_raw: torch.Tensor, device: str) -> int:
    x = acts_raw.to(device).float()
    sim = F.cosine_similarity(x, v.to(device).float().expand_as(x), dim=-1)
    return int(sim.argmax().item())


def make_steer_fn(method: str, alpha: float, sae=None, feat_idxs=None, v: Optional[torch.Tensor] = None,
                  intervention: str = "clamp", b: float = 0.0, geo_model=None,
                  geo_scaler=None, geo_steps: int = 10, geo_eta: float = 0.05):
    if method == "sae":
        if intervention == "scale_shift":
            # Villegas Garcia & Ansuini's own formula (arXiv:2502.09135 Eq. 7) — `alpha`
            # here is their `a` (scale). No special-casing needed: a=1,b=0 (the caller's
            # job to pass in for the anchor condition) cancels algebraically to identity,
            # same as diffmean_clamp's alpha=0.
            return lambda x: sae_scale_shift(sae, x, feat_idxs, alpha, b)
        # clamp mode: alpha=0.0 is the null-baseline condition (Exp A's no-clamp anchor
        # arm): sae_clamp(..., alpha=0) would still overwrite the feature (suppressing
        # it), a real off-manifold intervention, not "unsteered" — so it's special-cased
        # to a no-op here. diffmean_clamp needs no such special-casing (alpha=0 -> x_new
        # == x exactly).
        if alpha == 0.0:
            return lambda a: a
        return lambda a: sae_clamp(sae, a, feat_idxs, alpha)
    if method == "diffmean_geodesic":
        return lambda a: diffmean_geodesic(v, a, alpha, model=geo_model, scaler=geo_scaler,
                                           n_steps=geo_steps, eta=geo_eta)
    return lambda a: diffmean_clamp(v, a, alpha)


def property_columns(init_seq: Optional[str], final_seq: str) -> Dict[str, float]:
    """`<p>_init`, `<p>_final`, `delta_<p>` for EVERY steerable property, not just the one
    being steered (glp_plm/eval/steering_properties.py, design point 2).

    This is what makes the specificity matrix possible after the fact: an off-target
    column that was never written cannot be recovered without regenerating. The steered
    property's columns are duplicated as `prop_*`/`delta_prop` by the caller, so
    `delta_gravy` keeps meaning Δgravy in every run, including charge and instability ones.
    """
    fin = score_all(final_seq)
    ini = score_all(init_seq) if init_seq else {}
    cols: Dict[str, float] = {}
    for k in SCORE_ALL_KEYS:
        cols[f"{k}_init"] = ini.get(k)
        cols[f"{k}_final"] = fin.get(k)
        cols[f"delta_{k}"] = (fin[k] - ini[k]) if (k in fin and k in ini) else None
    return cols


#: Column names `property_columns` produces, in CSV order.
PROPERTY_COLUMNS: List[str] = [
    name for k in SCORE_ALL_KEYS for name in (f"{k}_init", f"{k}_final", f"delta_{k}")]


def maha_columns(maha, acts_raw: torch.Tensor, tau: Optional[float]) -> Dict[str, Any]:
    """d_M of a finished generation's own re-embedded activations, and whether it passes.

    `mahalanobis_pass` is RECORDED, not applied: the pass rate is an outcome, exactly as
    `pass_rate_*` is for the degeneracy gate. CLAUDE.md finding 4 is the reason — a
    pLDDT>=70 cut took a set from 8% to 38% junk, and because the arms survive any filter
    at different rates, filtering and then comparing arms is survivor-biased. Dropping is
    opt-in via --mahalanobis-reject and is almost never what you want.

    Mean over residues, with max alongside: the mean is what the filter thresholds, but a
    single catastrophically atypical position is invisible in a length-diluted mean, and
    that is the shape an off-manifold edit leaves behind.
    """
    if maha is None:
        return {}
    d = maha.distance(acts_raw.float())
    mean_d, max_d = float(d.mean()), float(d.max())
    return {"mahalanobis_mean": mean_d, "mahalanobis_max": max_d,
            "mahalanobis_pass": (None if tau is None else mean_d <= tau)}


#: Column names `maha_columns` produces (empty dict when --mahalanobis is absent, so the
#: header must carry them only then — see the fieldnames assembly in `main`).
MAHA_COLUMNS: List[str] = ["mahalanobis_mean", "mahalanobis_max", "mahalanobis_pass"]

#: Best-of-N bookkeeping columns (`--n-candidates` > 1 only).
CANDIDATE_COLUMNS: List[str] = ["n_candidates", "candidate_select_by",
                                "candidate_score_best", "candidate_score_mean",
                                "candidate_score_sd"]

#: Step 3B bookkeeping (`--stop-criterion` != none only). `stop_round` is the number of
#: rounds the sequence actually received, which is the quantity the matched control has to
#: equal in distribution; `n_rounds_requested` is the ceiling it was allowed, so a run
#: where the criterion never fired is visible rather than indistinguishable from a fixed
#: one.
STOP_COLUMNS: List[str] = ["stop_criterion", "stop_round", "n_rounds_requested"]

#: Edit-site bookkeeping, written by the masked-Gibbs decoder only (the beam decoder makes
#: single-residue edits by a different rule and gets no `site_fn`). These exist to make the
#: ranking selectors' concentration visible: `--mask-selection relatedness` re-scores every
#: round, so nothing stops it from re-picking the same residues until the run ends, and
#: `sites_coverage` is the only column that would show it.
SITE_COLUMNS: List[str] = ["sites_edits", "sites_unique", "sites_coverage",
                           "sel_rank_property", "sel_rank_density",
                           #: Rounds in which a `gain`-family contrast came out
                           #: identically flat and the rule fell back to a uniform draw
                           #: (see the degeneracy note in `masked_gibbs_generate`). Must be
                           #: a column rather than a log line: `repair` is structurally
                           #: flat in the whole naive arm and `interaction` at every
                           #: alpha=0, so a reader has to be able to see WHICH rows were
                           #: actually a uniform control before comparing them to anything.
                           "sel_degenerate_rounds"]

#: §83's intersection diagnostic, carried as its OWN list rather than appended to
#: SITE_COLUMNS: that list is written for every Gibbs run, so adding a column there would
#: change the schema of every past cell and trip the append guard in `main` on any resume.
#: Added only when the rule is in use, like MAHA_COLUMNS.
INTERSECTION_COLUMNS: List[str] = ["sel_k_final_mean", "sel_k_final_max"]


#: Selection rules that score the EDIT rather than the residue, by reading the decoder's
#: conditional distribution out of `_steered_marginal_matrix`. They are three contrasts of
#: one push x repair square (see the branch in `masked_gibbs_generate`), so they share a
#: guard: all three need a property that decomposes over residues, and all three read
#: `--selection-nu`.
GAIN_RULES = frozenset({"gain", "repair", "interaction"})

#: GPS-L (§55). Selection rules that rank by the EDIT'S PRICE under the prior — the paired
#: delta `L(steer(h_i)) - L(h_i)` — rather than by the residue's own typicality. Two
#: directions of one axis, so they share the price callback and the alpha=0 degeneracy
#: fallback. Unlike `GAIN_RULES` they need no per-residue property decomposition (the
#: property enters only through `steer_fn`), so they are defined for every property.
PRICE_RULES = frozenset({"edit_price", "edit_price_hi"})


def property_aa_scores(prop: str) -> Optional[torch.Tensor]:
    """Per-amino-acid contribution to `prop`, in AA20 order, or None if it has none.

    `--mask-selection gain` needs the property to decompose over residues, because it
    scores a position by the expected property change of what the decoder would write
    there. GRAVY is the mean Kyte-Doolittle hydropathy, so it decomposes exactly. The
    other two do not: the instability index is a sum over DIPEPTIDES, so a residue's
    contribution depends on its neighbours and there is no per-residue term at all, and
    `charge_at_pH` adds fixed N- and C-terminal terms that do not distribute over
    positions. Returning None makes the caller refuse the rule rather than silently rank
    on a quantity that is not the property.
    """
    if prop != "gravy":
        return None
    from Bio.SeqUtils.ProtParam import ProtParamData

    return torch.tensor([ProtParamData.kd[a] for a in AA20], dtype=torch.float32)


def stop_key(direction: str, corrected: bool, alpha: float, init_id: str) -> str:
    """Key identifying ONE generation across the adaptive arm and its preset control.

    Must pin every coordinate the analysis pairs on, or the control's permutation would
    silently mix cells and stop matching the distribution it is supposed to reproduce.
    `alpha` is formatted with %g so 5 and 5.0 cannot become two different keys."""
    return f"{direction}|{int(bool(corrected))}|{alpha:g}|{init_id}"


def target_signal(method: str, acts_raw: torch.Tensor, device: str, sae=None, feat_idxs=None,
                  v: Optional[torch.Tensor] = None) -> Tuple[float, float]:
    if method == "sae":
        return sae_feature_activation(sae, acts_raw, feat_idxs, device)
    return diffmean_projection(v, acts_raw, device)


def target_peak_position(method: str, acts_raw: torch.Tensor, device: str, sae=None, feat_idxs=None,
                         v: Optional[torch.Tensor] = None) -> int:
    if method == "sae":
        return sae_feature_peak_position(sae, acts_raw, feat_idxs, device)
    return diffmean_peak_position(v, acts_raw, device)


@torch.no_grad()
def pseudo_perplexity(steerer: ESMSteerer, seq: str, device: str, batch_size: int = 32) -> float:
    """Standard MLM pseudo-perplexity: mask each residue one at a time, average NLL,
    exponentiate. Lower = more natural."""
    tok = steerer.tokenizer
    base_ids = [tok.cls_token_id] + [tok.convert_tokens_to_ids(a) for a in seq] + [tok.eos_token_id]
    base = torch.tensor(base_ids, dtype=torch.long)
    L = len(seq)
    nlls = []
    for start in range(0, L, batch_size):
        pos = list(range(start, min(start + batch_size, L)))
        batch = base.unsqueeze(0).repeat(len(pos), 1).clone()
        for row, p in enumerate(pos):
            batch[row, p + 1] = tok.mask_token_id
        attn = torch.ones_like(batch)
        batch, attn = batch.to(device), attn.to(device)
        logits = steerer.model(input_ids=batch, attention_mask=attn).logits
        for row, p in enumerate(pos):
            logp = torch.log_softmax(logits[row, p + 1], dim=-1)[base_ids[p + 1]]
            nlls.append(-logp.item())
    return float(np.exp(np.mean(nlls)))


def fold_confidence(seq: str, device: str,
                    _cache: dict = {}) -> Tuple[Optional[float], Optional[float]]:
    """Best-effort ESMFold confidence for `seq`, as (pLDDT on 0-100, pTM on 0-1).

    The field-standard naturalness axis for generated sequences, and the one Exp B was
    missing: pseudo-perplexity asks "is this sequence statistically typical", pLDDT/pTM ask
    "does it specify a structure" — an independent signal, which matters here because the
    correction's Leu/Val enrichment *improves* pppl while pushing composition away from
    natural (see `composition_distance`). Hydrophobic-enriched sequences are also
    aggregation-prone, so folding confidence is a real test of whether the steered
    sequences are plausible proteins at all rather than pppl-flattering junk.

    Both are reported because they fail differently: pLDDT is per-residue local confidence
    (averaged over CA atoms here), so a high mean can hide "confident fragments, incoherent
    global fold" — which pTM, a single global TM-score estimate, is meant to catch.

    Scales verified against the installed transformers (5.14.1), not assumed:
      * pLDDT — `categorical_lddt` -> `EsmCategoricalMixture(..., start=0, end=1).mean()`,
        a softmax-weighted average of bin centres on a 0-1 grid, so the output is in [0,1]
        and IS multiplied by 100 here for conventional reporting. (The previous comment
        claimed it already arrived 0-100, which would have made this a 10x inflation; it
        does not.)
      * pTM — openfold's `compute_tm`, which reduces over residues to a scalar already in
        TM-score units [0,1], so it is recorded as-is.

    Heavy: ESMFold is ~16-24GB GPU mem (PLAN.md D4 flags it Tier-2/feasibility-gated) and
    adds a fold per generated sequence, hence opt-in via --fold."""
    try:
        if "model" not in _cache:
            from transformers import AutoTokenizer, EsmForProteinFolding
            _cache["tok"] = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
            _cache["model"] = EsmForProteinFolding.from_pretrained(
                "facebook/esmfold_v1", low_cpu_mem_usage=True).to(device).eval()
        tok, model = _cache["tok"], _cache["model"]
        inputs = tok([seq], return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model(**inputs)
        # per-atom pLDDT, (1, L, 37); CA = atom index 1
        plddt = float(out["plddt"][0, :, 1].mean()) * 100.0
        ptm_val = getattr(out, "ptm", None)
        return plddt, (float(ptm_val) if ptm_val is not None else None)
    except Exception as e:  # opt-in path; don't take down the run over a folding failure
        print(f"[steering] WARNING: --fold failed for one sequence ({e}); recording None")
        return None, None


# --------------------------------------------------------------------------- #
#  Part 3 — analysis: Pareto plots, three-regime breakdown, rescue sanity check
# --------------------------------------------------------------------------- #
def is_degenerate_sequence(row: dict, min_unique_aa: int = 8, min_homopolymer_run: int = 12,
                           max_single_aa_fraction: float = 0.30) -> bool:
    """Flags collapsed/low-complexity generations (observed in Exp B naive
    diff-of-means steering at high alpha: sequences collapse into long homopolymer
    runs). Pseudo-perplexity scores these as artificially *more* natural (a
    repetitive sequence is trivially self-predictable), which silently dominates
    the naturalness-vs-concept Pareto comparison and the rescue-fraction
    comparator pool in Part 3. Excluded from analysis only — the raw row stays in
    the written CSV for inspection.

    `max_homopolymer_run`/`unique_aa_count` alone miss sequences that interleave a
    dominant residue with occasional others (e.g. long L-runs broken up every few
    residues) without ever hitting a single long run or collapsing unique-AA count
    — caught here by overall single-residue composition instead (>=30% of the
    sequence being one amino acid; random 20-AA composition is ~5%).

    Calibrated against real proteins rather than by eye (scripts/analyze_sequence_complexity.py
    reproduces this). Applied to the 80 natural held-out UniRef50 proteins the run starts from,
    this rejects 3/80 (3.8%) — comparable to the 2.9% it rejects of our own generations, i.e.
    it is not a filter tuned to target our failure mode specifically. Two of those three are
    genuinely low-complexity natural proteins (66% and 68% single-residue). The third was a
    false positive at the old `min_homopolymer_run=8`: an otherwise ordinary protein with a
    run of 9. Natural runs here have median 3 and p95 5.1, so 12 still sits far into the tail
    while no longer rejecting that sequence.

    Do NOT tighten this on local complexity. Complexity is affected by the treatment — in the
    corrected arm the minimum window entropy falls from 2.09 at alpha=0 to 1.73 at alpha=5,
    because steering toward hydrophobicity draws on a smaller sub-alphabet — so a complexity
    cut removes the successfully-steered sequences and biases the effect toward zero. Measured:
    the alpha=2 divergence goes 1.59 (no gate) -> 1.58 (this gate) -> 0.93 at SEG's 2.2-bit
    trigger, which would also reject 75% of the natural starting proteins."""
    seq = row.get("sequence")
    if seq and (max(Counter(seq).values()) / len(seq)) >= max_single_aa_fraction:
        return True
    return (int(float(row["unique_aa_count"])) <= min_unique_aa
            or int(float(row["max_homopolymer_run"])) >= min_homopolymer_run)


def _rescue_fraction(naive: List[dict], corrected: List[dict]) -> Tuple[float, int]:
    """Spec Part 3 sanity check: at matched-or-better naturalness, GLP-corrected
    concept score should beat the best naive concept score achieved at that (or
    worse) naturalness. A corrected point with no naturalness-matched naive
    comparator is excluded rather than counted as a free win (the old `default=-1.0`
    fallback made `concept_score=0 > -1.0` pass trivially)."""
    rescued = comparable = 0
    for c in corrected:
        matched = [n for n in naive if n["naturalness_score"] <= c["naturalness_score"]]
        if not matched:
            continue
        comparable += 1
        if c["concept_score"] > max(n["concept_score"] for n in matched):
            rescued += 1
    frac = rescued / comparable if comparable else float("nan")
    return frac, comparable


def three_regime_breakdown(rows: List[dict], naive_rows: List[dict]) -> Dict[str, dict]:
    """Bin `rows` into safe/transition/broken by diffusion-loss terciles computed
    from the NAIVE population only (so regime boundaries reflect how off-manifold
    naive steering gets, not shifted by GLP's own correction pulling losses back
    down) — spec Part 3: "bin samples by diffusion loss ... check where GLP
    correction helps most"."""
    naive_losses = np.array([r["diffusion_loss"] for r in naive_rows])
    if len(naive_losses) < 3:
        return {}
    lo, hi = np.percentile(naive_losses, [33.33, 66.67])

    def regime(loss: float) -> str:
        return "safe" if loss <= lo else ("transition" if loss <= hi else "broken")

    out = {"cutpoints": [float(lo), float(hi)]}
    for reg in ("safe", "transition", "broken"):
        naive_r = [r for r in naive_rows if regime(r["diffusion_loss"]) == reg]
        corr_r = [r for r in rows if r.get("corrected") and regime(r["diffusion_loss"]) == reg]
        rescue_frac, n_comp = _rescue_fraction(naive_r, corr_r) if naive_r and corr_r else (float("nan"), 0)
        out[reg] = {
            "n_naive": len(naive_r), "n_corrected": len(corr_r),
            "naive_concept_mean": float(np.mean([r["concept_score"] for r in naive_r])) if naive_r else None,
            "corrected_concept_mean": float(np.mean([r["concept_score"] for r in corr_r])) if corr_r else None,
            "rescue_fraction": rescue_frac, "rescue_comparable": n_comp,
        }
    return out


def _wilcoxon_p(vals: List[float]) -> Optional[float]:
    """Signed-rank p for `vals` vs 0, or None when it isn't computable (too few pairs /
    all-zero differences) — kept explicit so summary.json never carries a fake p."""
    from scipy.stats import wilcoxon

    if len(vals) < 5 or all(v == 0 for v in vals):
        return None
    try:
        return float(wilcoxon(vals).pvalue)
    except ValueError:
        return None


def steering_attributable_by_alpha(rows: List[dict], alphas: List[float],
                                   neutral_alpha: float = 0.0) -> Dict[str, dict]:
    """Exp B: concept score with each arm's OWN no-steering run subtracted, per init.

    Motivation (measured on the first Exp B run): at alpha=0 — no steering at all, so the
    two arms differ *only* by whether `glp_correct` ran — the GLP-corrected arm already
    gains +1.35 ΔGRAVY vs the naive arm's +0.40, because SDEdit enriches Leu/Val to ~2x
    natural abundance (see `composition_distance`). That drift is 65-97% of the corrected
    arm's raw ΔGRAVY at every alpha <= 2, so the raw naive-vs-corrected gap
    (`paired_wilcoxon_by_alpha`) credits the correction's compositional bias to steering.

    Differencing within an arm against its own alpha==neutral_alpha run, paired by
    `init_sequence_id`, removes both that drift and per-init variation, leaving the
    steering-attributable effect. On that first run it cut the corrected-vs-naive gap
    roughly in half (+0.93..+1.87 raw -> +0.28..+1.08) but *sharpened* the finding: naive
    steering is flat-to-slightly-negative in the safe range (pooled -0.12) while corrected
    scales monotonically with alpha (+0.23 -> +1.00, pooled +0.44, p=1e-4).

    Returns {} when the grid has no neutral-alpha arm to difference against."""
    base: Dict[Tuple[bool, str], float] = {
        (r["corrected"], r["init_sequence_id"]): r["concept_score"]
        for r in rows if r["alpha"] == neutral_alpha
    }
    if not base:
        print(f"[exp-b] WARNING: no alpha=={neutral_alpha} arm in this grid — skipping the "
              "steering-attributable breakdown (raw numbers include the correction's own "
              "no-steering drift; add 0 to --alphas to separate them).")
        return {}

    out: Dict[str, dict] = {}
    for a in alphas:
        if a == neutral_alpha:
            continue
        arms: Dict[bool, Dict[str, float]] = {}
        for corrected in (False, True):
            arms[corrected] = {
                r["init_sequence_id"]: r["concept_score"] - base[(corrected, r["init_sequence_id"])]
                for r in rows
                if r["alpha"] == a and r["corrected"] == corrected
                and (corrected, r["init_sequence_id"]) in base
            }
        entry: Dict[str, dict] = {}
        for corrected, name in ((False, "naive"), (True, "corrected")):
            v = list(arms[corrected].values())
            if v:
                entry[name] = {"mean": float(np.mean(v)), "n": len(v), "wilcoxon_p": _wilcoxon_p(v)}
        common = sorted(set(arms[False]) & set(arms[True]))
        if len(common) >= 2:
            gap = [arms[True][i] - arms[False][i] for i in common]
            entry["gap"] = {"mean": float(np.mean(gap)), "n": len(gap), "wilcoxon_p": _wilcoxon_p(gap)}
        if entry:
            out[str(a)] = entry
    return out


def divergence_by_alpha(rows: List[dict], alphas: List[float],
                        neutral_alpha: float = 0.0) -> Dict[str, dict]:
    """Bidirectional steering: how far the up and down trajectories separate at each alpha.

    Steering the SAME vector both ways (+alpha*v from low-GRAVY starts, -alpha*v from
    high-GRAVY starts) is a much stronger test than one rising curve, because a real
    steering direction must push the two apart while any direction-independent artefact
    pushes them the same way and cancels in the difference. Two flavours are reported:

      raw          mean(delta up) - mean(delta down). Cancels drift only to the extent the
                   drift is direction-independent — which is exactly what the alpha=0 arms
                   let you check rather than assume.
      attributable each direction first differenced against its OWN alpha=0 run per init
                   (see `steering_attributable_by_alpha`), then subtracted. Robust even when
                   the two directions' drifts differ (e.g. if the correction mean-reverts,
                   pushing GRAVY up from low starts but down from high ones).

    Positive = up finished more hydrophobic than down, i.e. the intended separation. Should
    grow monotonically with alpha, and grow faster for the GLP-corrected arm than the naive
    one if the correction is what makes steering effective."""
    up = [r for r in rows if r.get("direction", "up") == "up"]
    down = [r for r in rows if r.get("direction", "up") == "down"]
    if not up or not down:
        return {}
    attr = {"up": steering_attributable_by_alpha(up, alphas, neutral_alpha),
            "down": steering_attributable_by_alpha(down, alphas, neutral_alpha)}

    out: Dict[str, dict] = {}
    for a in alphas:
        entry: Dict[str, dict] = {}
        for corrected, arm in ((False, "naive"), (True, "corrected")):
            cell = {}
            u_raw = [r["concept_score"] for r in up
                     if r["alpha"] == a and r["corrected"] == corrected]
            d_raw = [r["concept_score"] for r in down
                     if r["alpha"] == a and r["corrected"] == corrected]
            if u_raw and d_raw:
                cell["raw"] = {"up": float(np.mean(u_raw)), "down": float(np.mean(d_raw)),
                               "divergence": float(np.mean(u_raw) - np.mean(d_raw)),
                               "n_up": len(u_raw), "n_down": len(d_raw)}
            u_a = attr["up"].get(str(a), {}).get(arm)
            d_a = attr["down"].get(str(a), {}).get(arm)
            if u_a and d_a:
                cell["attributable"] = {
                    "up": u_a["mean"], "down": d_a["mean"],
                    "divergence": u_a["mean"] - d_a["mean"],
                    "n_up": u_a["n"], "n_down": d_a["n"]}
            if cell:
                entry[arm] = cell
        if entry:
            out[str(a)] = entry
    return out


def composition_by_alpha(rows: List[dict], alphas: List[float]) -> Dict[str, dict]:
    """Mean `composition_distance` per (alpha, arm) — makes the correction's compositional
    drift visible next to pseudo-perplexity, which moves the opposite way (see
    `composition_distance`)."""
    out: Dict[str, dict] = {}
    for a in alphas:
        entry = {}
        for corrected, name in ((False, "naive"), (True, "corrected")):
            v = [composition_distance(r["sequence"]) for r in rows
                 if r["alpha"] == a and r["corrected"] == corrected and r.get("sequence")]
            if v:
                entry[name] = float(np.mean(v))
        if entry:
            out[str(a)] = entry
    return out


def fold_by_alpha(rows: List[dict], alphas: List[float]) -> Dict[str, dict]:
    """Mean ESMFold pLDDT / pTM per (alpha, arm), for rows where --fold produced a value.

    The structural counterpart to `composition_by_alpha`: reported next to
    pseudo-perplexity so the naturalness claim rests on an axis the correction's Leu/Val
    enrichment can't flatter. Skips rows with a missing/failed fold rather than treating
    them as zeros."""
    def num(r, key):
        v = r.get(key)
        if v in (None, "", "None"):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    out: Dict[str, dict] = {}
    for a in alphas:
        entry = {}
        for corrected, name in ((False, "naive"), (True, "corrected")):
            cell = [r for r in rows if r["alpha"] == a and r["corrected"] == corrected]
            for key in ("plddt", "ptm"):
                v = [x for x in (num(r, key) for r in cell) if x is not None]
                if v:
                    entry[f"{name}_{key}"] = float(np.mean(v))
                    entry[f"{name}_{key}_n"] = len(v)
        if entry:
            out[str(a)] = entry
    return out


def paired_wilcoxon_by_alpha(rows: List[dict], alphas: List[float]) -> Dict[str, dict]:
    """Exp B only: paired naive-vs-corrected concept-score (ΔGRAVY) comparison per
    alpha, paired by `init_sequence_id` (each held-out sequence run once per
    (alpha, arm) — spec: "reusing the same starting sequences across every alpha
    makes this a paired design ... recovers most of the statistical power")."""
    from scipy.stats import wilcoxon

    out = {}
    for a in alphas:
        naive = {r["init_sequence_id"]: r["concept_score"] for r in rows
                 if r["alpha"] == a and not r["corrected"]}
        corr = {r["init_sequence_id"]: r["concept_score"] for r in rows
                if r["alpha"] == a and r["corrected"]}
        common = sorted(set(naive) & set(corr))
        if len(common) < 2:
            continue
        d = [corr[i] - naive[i] for i in common]
        try:
            _, p = wilcoxon(d)
        except ValueError:
            p = float("nan")
        out[str(a)] = {"n_pairs": len(common), "mean_delta": float(np.mean(d)), "wilcoxon_p": float(p)}
    return out


def pareto_exp_a(rows: List[dict], out_dir: Path, run: RunLogger, alphas: List[float],
                 neutral_alpha: float = 0.0):
    """Aggregated per-alpha (spec: binary concept score -> no per-sample points),
    anchored at the no-steering arm (alpha==neutral_alpha, corrected=False — 0.0 for
    --sae-intervention=clamp, 1.0 for scale_shift)."""
    steered_alphas = [a for a in alphas if a != neutral_alpha]
    anchor = [r for r in rows if r["alpha"] == neutral_alpha and not r["corrected"]]
    naive = [r for r in rows if not r["corrected"] and r["alpha"] != neutral_alpha]
    corrected = [r for r in rows if r["corrected"] and r["alpha"] != neutral_alpha]

    def agg(subset, alphas_):
        pts = []
        for a in alphas_:
            cell = [r for r in subset if r["alpha"] == a]
            if not cell:
                continue
            pts.append({"alpha": a,
                       "naturalness_score": float(np.mean([r["naturalness_score"] for r in cell])),
                       "concept_score": float(np.mean([r["concept_score"] for r in cell]))})
        return pts

    naive_agg = agg(naive, steered_alphas)
    corr_agg = agg(corrected, steered_alphas)
    anchor_pt = agg(anchor, [neutral_alpha])

    style.apply_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    if naive_agg:
        ax.plot([p["naturalness_score"] for p in naive_agg], [p["concept_score"] for p in naive_agg],
               "o-", color=style.method_color("sae"), label="naive steering (SAE only)")
    if corr_agg:
        ax.plot([p["naturalness_score"] for p in corr_agg], [p["concept_score"] for p in corr_agg],
               "o-", color=style.method_color("glp"), label="GLP-corrected")
    if anchor_pt:
        ax.scatter([anchor_pt[0]["naturalness_score"]], [anchor_pt[0]["concept_score"]],
                  marker="*", s=220, color=style.BASELINE, edgecolors=style.INK, linewidths=0.6,
                  zorder=5, label="unsteered anchor")
    ax.set_xlabel("naturalness (mean pseudo-perplexity; lower = more natural)")
    ax.set_ylabel("motif hit rate (fraction with ≥1 C2H2 match)")
    ax.set_title("Zinc-finger motif hit rate vs. naturalness")
    ax.legend()
    style.save_fig(fig, run.figures_dir / "pareto.png")

    frac, n_comp = _rescue_fraction(naive_agg, corr_agg)
    _log_rescue(run, "A", frac, n_comp, len(corr_agg))


def pareto_exp_b(rows: List[dict], out_dir: Path, run: RunLogger, suffix: str = ""):
    """Per-sample scatter + mean trajectory overlay (spec explicitly allows this for
    Exp B's continuous ΔGRAVY score, unlike Exp A's aggregate-only)."""
    naive = [r for r in rows if not r["corrected"]]
    corrected = [r for r in rows if r["corrected"]]

    style.apply_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    if naive:
        ax.scatter([r["naturalness_score"] for r in naive], [r["concept_score"] for r in naive],
                  c=style.steering_arm_color(False), alpha=0.35, s=18, label="naive (per-sample)")
    if corrected:
        ax.scatter([r["naturalness_score"] for r in corrected], [r["concept_score"] for r in corrected],
                  c=style.steering_arm_color(True), alpha=0.35, s=18,
                  label="GLP-corrected (per-sample)")

    def mean_traj(subset):
        alphas = sorted(set(r["alpha"] for r in subset))
        return [(float(np.mean([r["naturalness_score"] for r in subset if r["alpha"] == a])),
                float(np.mean([r["concept_score"] for r in subset if r["alpha"] == a]))) for a in alphas]

    for subset, color, label in ((naive, style.steering_arm_color(False), "naive (mean)"),
                                 (corrected, style.steering_arm_color(True),
                                  "GLP-corrected (mean)")):
        pts = mean_traj(subset)
        if pts:
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, "o-", color=color, linewidth=2, label=label)
    ax.set_xlabel("naturalness (pseudo-perplexity; lower = more natural)")
    ax.set_ylabel("ΔGRAVY (final - init)")
    label = f" ({suffix.lstrip('_')} direction)" if suffix else ""
    ax.set_title(f"Hydrophobicity shift vs. naturalness{label}")
    ax.legend()
    # Deliberately NOT written to disk. Its x-axis is pseudo-perplexity, which on this
    # generation setup rates the degenerate poly-Leu/Val sequences as the most natural output
    # in the run — so the figure ranks its points by a quantity that is inverted where it
    # matters. The rescue fraction below is still logged (spec Part 3), and the figures that
    # carry the claims are built by scripts/plots/plot_steering_report.py against ESMFold2 pTM.
    plt.close(fig)

    frac, n_comp = _rescue_fraction(naive, corrected)
    _log_rescue(run, f"B{suffix}", frac, n_comp, len(corrected))


def _log_rescue(run: RunLogger, experiment: str, frac: float, comparable: int, n_corrected: int):
    if comparable == 0:
        print(f"[exp-{experiment}] WARNING: no GLP-corrected point has a naturalness-matched naive "
              "comparator — rescue fraction is undefined (spec Part 3).")
    elif frac < 0.5:
        print(f"[exp-{experiment}] WARNING: rescue sanity check only holds for {frac:.0%} of "
              f"{comparable} comparable GLP-corrected points — the 'rescue' framing needs "
              "revisiting (spec Part 3).")
    else:
        print(f"[exp-{experiment}] rescue sanity check holds for {frac:.0%} of {comparable} "
              "comparable GLP-corrected points.")
    run.log_summary(**{f"pareto_{experiment}_rescue_fraction": frac,
                       f"pareto_{experiment}_rescue_comparable": comparable,
                       f"pareto_{experiment}_rescue_n": n_corrected})


# --------------------------------------------------------------------------- #
#  main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", help="GLP checkpoint (default <output_dir>/checkpoints/glp_final.pt)")
    ap.add_argument("--scaler", help="rep_statistics.pt (default <output_dir>/checkpoints/rep_statistics.pt)")
    ap.add_argument("--eval-dir", help="…/swissprot/processed. Default: config data.eval_dir, "
                                        "else <output_dir>/swissprot/processed")
    ap.add_argument("--n-shards-per-split", type=int, help="bound eval-store reads (smoke tests)")

    ap.add_argument("--experiment", choices=["A", "B"], required=True,
                    help="'A': SAE-feature clamp on zinc-finger (plm-sae §3.4, random-AA "
                         "init, full resample, 100 rounds, z_k-argmax selection). 'B': "
                         "diff-of-means on hydrophobicity/GRAVY (Huang et al. §4.1.1, "
                         "held-out real init, 10%% mask, 20-50 rounds, last-round "
                         "selection). Deliberately NOT mechanically identical — see "
                         "glprot_steering_spec.md.")

    # Exp A specific
    ap.add_argument("--zinc-finger-concept", default="Zinc finger_C2H2-type")
    ap.add_argument("--zinc-finger-feature",
                    help="[A only] override/skip auto-selection; comma-separated for multiple "
                         "simultaneous features (e.g. '7033,4210')")
    ap.add_argument("--concept-detector", choices=["motif", "feature_activation"], default="motif",
                    help="[A only] how a generation counts as a concept hit. 'motif' (default): "
                         "the C2H2_RE_PROSITE regex on the raw sequence -- an independent, "
                         "sequence-only ground-truth check that only exists for zinc-finger's "
                         "PROSITE-curated pattern. It is NOT a general secondary-structure "
                         "detector and silently reports near-zero hits for any other concept "
                         "(e.g. --zinc-finger-concept 'Coiled coil'), since real proteins don't "
                         "contain C2H2 motifs there. 'feature_activation': re-embed the FINISHED "
                         "discrete sequence through ESM+SAE fresh (already computed as "
                         "target_feature_activation_max, independent of the internal clamped "
                         "activation used during generation) and call a hit when "
                         "--concept-sign * that value clears --concept-threshold -- the same "
                         "per-residue F1-calibrated criterion compare_feature_methods.py already "
                         "validated against real Swiss-Prot ground truth for that feature/concept. "
                         "Use this for any non-zinc-finger concept.")
    ap.add_argument("--concept-threshold", type=float, default=None,
                    help="[A, feature_activation only] required. The per-residue activation "
                         "threshold for a concept hit -- take it from compare_feature_methods.py's "
                         "own/interplm_exact 'threshold' output for the feature(s) passed via "
                         "--zinc-finger-feature (same concept, same representation).")
    ap.add_argument("--concept-sign", type=int, default=1, choices=[1, -1],
                    help="[A, feature_activation only] sign convention matching "
                         "compare_feature_methods.py's own 'sign' output for this feature -- "
                         "-1 means the feature encodes the concept negatively.")
    ap.add_argument("--top-n-features", type=int, default=1,
                    help="[A only] auto-select this many top features by domain-adjusted F1 "
                         "when --zinc-finger-feature is not given (arXiv:2502.09135 finds "
                         "top_n=2 much stronger than 1)")
    ap.add_argument("--length-range", default="25,40",
                    help="[A only] min,max sequence length for the random-AA init (spec: ~25-40aa)")
    ap.add_argument("--sae-intervention", choices=["clamp", "scale_shift"], default="clamp",
                    help="[A only] 'clamp': feats[idx] = alpha*rescale_factor, a hard set to "
                         "an absolute target value (this repo's original design). "
                         "'scale_shift': z*_k = alpha*z_k + b (Villegas Garcia & Ansuini's own "
                         "formula, arXiv:2502.09135 Eq. 7) — scales/shifts the feature's OWN "
                         "naturally-arising activation instead of overriding it. Changes what "
                         "--alphas defaults to and means (their 'a', not a multiple of max "
                         "activation) — see --shift-b.")
    ap.add_argument("--shift-b", type=float, default=10.0,
                    help="[A, scale_shift only] the 'b' shift term (arXiv:2502.09135 Eq. 7 "
                         "tests b in [0.1,1,10,50,100,200]; 10 is a representative single "
                         "value — not swept, to keep the sequence budget comparable to the "
                         "clamp-mode run). Applied to every alpha EXCEPT the anchor (alpha=1, "
                         "which always uses b=0 — the algebraic identity, not this value).")

    # Exp B specific
    ap.add_argument("--property", default="gravy", choices=sorted(PROPERTIES),
                    help="[B only] which whole-sequence property to steer. 'gravy' "
                         "(hydrophobicity), 'charge' (net charge per residue at pH 7) and "
                         "'instability' (Guruprasad index) are the three Banerjee et al. "
                         "steer. Selects the contrast file, the reported effect, and the "
                         "default out-dir leaf; every generation is scored on ALL of them "
                         "regardless, so off-target effects are always recoverable.")
    ap.add_argument("--contrast", "--gravy-contrast", dest="contrast",
                    help="[B only] path to <property>_contrast.json (default "
                         "<out-dir>/<property>_contrast.json — built automatically via "
                         "build_property_contrast.py if missing)")
    ap.add_argument("--alpha-mode", choices=["raw", "relative"], default="raw",
                    help="[B only] how --alphas is interpreted. 'raw' (default, and what "
                         "every existing run used): h + alpha*v, so alpha is in units of "
                         "1/||v|| and is NOT comparable between properties whose vectors "
                         "have different norms. 'relative': h + alpha*mean||h||*v/||v||, so "
                         "alpha is the fraction of the activation norm added along the "
                         "direction — the same rotation for every property, which is what a "
                         "cross-property comparison needs.")
    ap.add_argument("--match-length", action="store_true",
                    help="[B only] pass through to the contrast builder when it has to "
                         "build: force the two contrast sets onto a shared length "
                         "distribution. Only affects a build, not an existing contrast file.")
    ap.add_argument("--restart-contrast", action="store_true",
                    help="[B only] rebuild the contrast file even if it exists. Separate "
                         "from --restart (which regenerates this run's SEQUENCES) because "
                         "rebuilding costs a full UniRef50 rescan and, more importantly, "
                         "rebuilds with whatever flags THIS invocation carries — silently "
                         "replacing a contrast that was built separately with e.g. "
                         "--match-length.")

    ap.add_argument("--alphas", default=None,
                    help="steering strengths. Exp A default '0.5,1,2,4,8' (multiples of the "
                         "feature's max activation) — 0.0 (the mandatory no-clamp Pareto "
                         "anchor, a categorical condition per spec, not part of the swept "
                         "grid) is auto-added if not already present, so it always runs. "
                         "Exp B default '0,0.05,0.25,0.5,1,2,5,20' (arXiv:2509.07983's own "
                         "log2 grid; 0 is a valid neutral baseline here, no special-casing "
                         "needed).")
    ap.add_argument("--n-samples-diagnostic", type=int, default=2000)
    ap.add_argument("--n-repeats", type=int, default=4, help="diffusion-loss t/eps repeats")
    ap.add_argument("--density-shared-t", action="store_true",
                    help="draw ONE timestep per repeat and share it across the positions "
                         "of a protein when ranking them by density "
                         "(--mask-selection off_manifold/typical). §72: with a per-position "
                         "t the selector runs at ICC 0.32 and only ~0.20 of the selected "
                         "set is reproducible, because each position is scored at a "
                         "different point of the loss surface; sharing t compares them at "
                         "the same point and lifts that to 0.34 (8M) / 0.54 (650M) at no "
                         "cost, Spearman +0.938 between the two estimators' 160-draw means "
                         "(same ranking, lower variance). OFF by default: every existing "
                         "run used the per-position estimator and must keep reproducing.")

    ap.add_argument("--n-sequences", type=int, default=None,
                    help="generated sequences per (alpha, corrected). Default: 100 for A "
                         "(spec's floor); ignored for B (always all held-out sequences, "
                         "for the paired design)")
    ap.add_argument("--mask-fraction", type=float, default=None,
                    help="fraction of positions re-masked per round. Default: 1.0 for A "
                         "(full resample, plm-sae §3.4), 0.10 for B (Huang et al. §4.1.1)")
    ap.add_argument("--n-rounds", type=int, default=None,
                    help="Default: 100 for A (spec, fixed), 30 for B (spec's 20-50 pilot "
                         "range midpoint)")
    ap.add_argument("--stabilize-tol", type=float, default=0.0,
                    help="early-stop if the re-sampled fraction that actually changed drops "
                         "below this. Default 0.0 effectively disables early stopping — the "
                         "spec wants fixed round counts for both experiments, not "
                         "convergence-gated ones; raise this to re-enable early stop.")
    ap.add_argument("--stop-criterion", choices=["none", "glp_patience", "preset"],
                    default="none",
                    help="[B] step 3B: let the PRIOR decide WHEN to stop, per sequence. "
                         "'none': fixed --n-rounds (current behaviour, the third arm). "
                         "'glp_patience': track the GLP's sequence-level diffusion loss "
                         "after every round and stop once it has failed to improve on its "
                         "running minimum for --stop-patience consecutive rounds. The "
                         "natural start is on-manifold and the Gibbs loop drifts it off "
                         "(SS13 finding 5), so the first sustained failure to improve is "
                         "where the sequence stops becoming more protein-like. Chosen "
                         "because it calibrates no threshold and is scale-free. "
                         "'preset': read each sequence's stop round from "
                         "--stop-rounds-file -- THE INDISPENSABLE CONTROL, built by "
                         "scripts/build_stop_round_control.py by permuting the adaptive "
                         "arm's own realized stop rounds within each "
                         "(direction, corrected, alpha) cell, so the control matches not "
                         "merely the mean round but the whole distribution, and any win is "
                         "attributable to WHICH sequence stopped when rather than to "
                         "having spent fewer rounds.")
    ap.add_argument("--stop-patience", type=int, default=3,
                    help="[--stop-criterion glp_patience] consecutive non-improving rounds "
                         "before stopping.")
    ap.add_argument("--stop-n-repeats", type=int, default=None,
                    help="[--stop-criterion glp_patience] (t, eps) repeats for the STOPPING "
                         "monitor only; defaults to --n-repeats. Its own flag because the "
                         "criterion compares two consecutive loss ESTIMATES and the default "
                         "4 repeats leaves ~27%% of the variance it reads as sampling noise "
                         "(measured: estimator SD 0.0103 against a mean round-to-round "
                         "change of 0.0225, scripts/adhoc_3b_estimator_noise.py). Noise in "
                         "a running-minimum rule is not symmetric -- it turns real "
                         "improvements into 'failed to improve' and so biases the criterion "
                         "toward stopping EARLY. 16 repeats puts it at ~6%%. Separate from "
                         "--n-repeats so every other column stays comparable with existing "
                         "runs.")
    ap.add_argument("--stop-rounds-file", default=None,
                    help="[--stop-criterion preset] JSON of "
                         "'direction|corrected|alpha|init_id' -> stop round.")
    ap.add_argument("--stop-trace", action="store_true",
                    help="[B] write per-round GLP diffusion loss per sequence to "
                         "stop_trace.csv. This is step 3B's monitoring deliverable and what "
                         "the criterion must be fixed from BEFORE any pTM or divergence is "
                         "looked at; it has its own file so it cannot perturb the existing "
                         "round-log schema. Implied by --stop-criterion glp_patience.")
    ap.add_argument("--generation-pilot", action="store_true",
                    help="[B] sweep round count x sampling temperature at the anchor and a mid "
                         "alpha, and exit. Diagnoses the foldability loss: the alpha=0 NAIVE "
                         "arm (no steering, no correction) already drops pTM from the starting "
                         "proteins' 0.50 to 0.26, so the masked-Gibbs decode loop — not "
                         "steering and not GLP — is what costs foldability. Writes "
                         "generation_pilot.csv in the run's own schema so submit_fold.sh can "
                         "fold it directly.")
    ap.add_argument("--rounds-grid", default="5,10,20,30",
                    help="[--generation-pilot] round counts to sweep")
    ap.add_argument("--mask-fraction-grid", default="",
                    help="[--generation-pilot] mask fractions to sweep (empty = just "
                         "--mask-fraction). Needed to explore the light-editing regime: the "
                         "gentlest setting tested so far still rewrites 37%% of the protein "
                         "(5 rounds x 10%%), and foldability is already collapsed there, so "
                         "whether ANY edit budget preserves the fold is unanswered below that")
    ap.add_argument("--temperature-grid", default="1.0,0.7,0.5",
                    help="[--generation-pilot] sampling temperatures to sweep. Repeatedly "
                         "sampling at T=1.0 from an 8M model is the suspected drift source: "
                         "30 rounds at 10%% masking resample each position ~3x")
    ap.add_argument("--mask-selection",
                    choices=["random", "relatedness", "confidence", "off_manifold",
                             "typical", "composite", "gain", "repair",
                             "interaction", "edit_price", "edit_price_hi",
                             "intersection"],
                    default="random",
                    help="[B] how each round picks positions to mutate. 'random': a uniform "
                         "mask_fraction subset (what this repo has always done). "
                         "'relatedness': Huang et al. Algorithm 1 lines 5-6 — score every "
                         "token by cosine similarity to the steering vector (their Eq. 4) and "
                         "mutate the --n-mutations LOWEST, i.e. the residues most opposed to "
                         "the target property. 'confidence': MaskGIT/LLaDA confidence-frozen "
                         "remasking — remask the k residues with the LOWEST model endorsement "
                         "p(x_i|context) and freeze the rest; needs no steering vector so it is "
                         "defined at alpha=0, the arm where the fold collapse was measured. "
                         "Random masking rewrites every position ~3x over 30 rounds and destroys "
                         "the fold (starting proteins pTM 0.501 -> 0.256 after five rounds, with "
                         "no steering at all); relatedness and confidence both leave "
                         "already-good residues alone. "
                         "'off_manifold'/'typical' (step 3A): rank by the GLP's own "
                         "per-position diffusion loss and mask the k most atypical, or the k "
                         "most ordinary, respectively — the prior choosing WHERE to edit, "
                         "which is a job the Mahalanobis baseline that ties it as a selector "
                         "(§24-§25) cannot do. Same k as random, so the comparison is at a "
                         "matched edit budget. "
                         "'composite': a weighted sum of the normalised ranks of the first "
                         "two — edit where the property is wrong AND the prior finds the "
                         "residue odd. See --selection-lambda, whose endpoints ARE the two "
                         "rules it combines. "
                         "'edit_price'/'edit_price_hi' (GPS-L, §55): rank by what the EDIT "
                         "costs the prior — the paired delta L(steer(h_i))-L(h_i) under this "
                         "run's own steer_fn, cheapest first or most expensive first. Not "
                         "the same quantity as off_manifold/typical, which score where the "
                         "residue already is. Both fall back to a uniform draw at alpha=0, "
                         "where the delta is structurally zero (recorded in "
                         "sel_degenerate_rounds). "
                         "'intersection' (§83): the positions BOTH 'relatedness' and "
                         "'off_manifold' call bad, as a set intersection of their top-k "
                         "with k grown until T members survive — the conjunction shape, "
                         "where 'composite' is the sum and --mask-prescreen the filter. "
                         "Both parents are converted to badness first (relatedness is "
                         "worst at LOW cosine, the loss at HIGH value). Logs "
                         "sel_k_final_mean/max: k_final~T means the parents agree and the "
                         "rule adds nothing, k_final~L/2 means they contradict. Not to be "
                         "confused with 'interaction', which is a push x repair contrast.")
    ap.add_argument("--mask-prescreen", type=float, default=None,
                    help="[--mask-selection gain/repair/interaction] GPS-2 (§42.2): keep "
                         "only the top-m candidates by the prior's density BEFORE running "
                         "gain's expensive forward, then rank those by gain. A fraction of "
                         "the candidates in (0,1], an absolute count above 1. m=1.0 "
                         "reproduces pure gain; m=k is off_manifold. Unlike --selection-nu "
                         "this is a conjunction, not a weighted sum: a site the prior "
                         "dislikes cannot be rescued by a high gain.")
    ap.add_argument("--selection-nu", type=float, default=0.0,
                    help="[--mask-selection gain] weight on the prior's typicality against "
                         "the edit's expected property gain, on within-pool z-scores: nu "
                         "reads as SD of property given up per SD of typicality bought. "
                         "0 is pure gain. The offline screen (11,221 held-out residues) "
                         "puts nu=0.25 at 95%% of pure gain's property at every T, so that "
                         "is the cell to run against 0 -- it says whether the 5%% given up "
                         "comes back as foldability. Inert for every other rule.")
    ap.add_argument("--selection-lambda", type=float, default=1.0,
                    help="[--mask-selection composite] weight on the prior's rank against "
                         "the property's: score = rank_property + lambda * rank_density, "
                         "both normalised within the candidate pool. 0 reproduces "
                         "'relatedness' exactly and a large value reproduces "
                         "'off_manifold', so a lambda sweep has the two existing arms as "
                         "its endpoints and every cell is paired with them. Inert for "
                         "every other selection.")
    ap.add_argument("--mask-without-replacement", action="store_true",
                    help="[B] draw each round's masked positions from the ones NOT YET "
                         "resampled, so --n-rounds x --mask-fraction = 1.0 covers every "
                         "position exactly once and none twice (Huang et al.; Zhang et al. "
                         "arXiv:2608.18597 App. A use 10 rounds x 10%%). Orthogonal to "
                         "--mask-selection: it changes the POOL each rule draws from, not the "
                         "rule. Default off (every run before 2026-10-14 drew from all L). "
                         "This is not a tuning knob — drawing from all L makes the loop a "
                         "Gibbs chain that mixes away from the starting protein, which is "
                         "what the start-independent foldability fixed point (0.214 pTM, "
                         "r=-0.98 between a start set's foldability and its loss) IS. "
                         "Without replacement the loop is a bounded one-pass edit and that "
                         "mixing cannot happen. Caveat before reading the result: our "
                         "per-pass edit is much weaker than theirs (one layer, masked "
                         "positions only, vs all layers and all tokens), so our effect "
                         "partly comes from revisiting — expect efficacy to drop too, and "
                         "report both axes.")
    ap.add_argument("--n-mutations", type=int,
                    help="Mutation sites per round as a fixed COUNT (Huang et al.'s T; they "
                         "use T=4 over R=8 rounds for thermostability, T=2 over R=4 for "
                         "solubility and GFP). Applies to EVERY --mask-selection including "
                         "random, so their rule at their T has a uniform-masking control at "
                         "the same T. Unset: k = round(mask_fraction * L), the budget every "
                         "existing run used.")
    ap.add_argument("--decoder", choices=["gibbs", "beam"], default="gibbs",
                    help="[B] sequence decoder. 'gibbs' (default): the masked-Gibbs refinement "
                         "loop (--n-rounds x --mask-fraction resampling). 'beam': temperature-"
                         "annealed stochastic beam search over steered pseudo-log-likelihood "
                         "(arXiv:2603.10302) — makes only --n-edits single-residue edits from "
                         "the real seed, each maximising the steered/GLP-corrected PLL, instead "
                         "of many rounds of blind resampling. Steering and GLP enter identically "
                         "(they tilt the PLL matrix A); the property moves via the steered "
                         "marginals and naturalness is preserved by making few high-PLL edits.")
    ap.add_argument("--beam-width", type=int, default=5,
                    help="[--decoder beam] beam size B (paper: 5 unguided, 20 guided)")
    ap.add_argument("--n-edits", type=int, default=5,
                    help="[--decoder beam] number of single-residue edits from the seed "
                         "(paper: 3-5). This is the whole edit budget, vs gibbs' ~3x rewrite.")
    ap.add_argument("--beam-density-lambda", type=float, default=0.0,
                    help="[--decoder beam] GPS-M/GPS-O (§44): weight on the prior's own "
                         "per-position signal, added to the edit score as "
                         "lambda*z(term) alongside dPLL/T. Positive prefers the "
                         "off_manifold end (high loss), negative the typical end. 0 (the "
                         "default) skips the extra forward and reproduces every existing "
                         "beam run byte-for-byte. The term is per POSITION, so it re-ranks "
                         "WHERE to edit, never which substitution — see the function "
                         "docstring.")
    ap.add_argument("--beam-density-mode", choices=["resid", "raw"], default="resid",
                    help="[--beam-density-lambda] 'resid' (GPS-O, the default) regresses "
                         "the prior's loss on the decoder's own per-position pppl and uses "
                         "only the residual, because the beam's first term IS a "
                         "pseudo-likelihood and §21.5 measured the two to correlate at "
                         "-0.589. 'raw' (GPS-M) uses the loss itself and is the control "
                         "that prices that correction — run it as GPS-O's control, not "
                         "on its own (§47.2).")
    ap.add_argument("--beam-prop-mu", type=float, default=0.0,
                    help="[--decoder beam] GPS-S (§53): weight on the per-SUBSTITUTION "
                         "property gain, added as mu*z(sign*(w[a]-w[x_k])) alongside "
                         "dPLL/T. This is the only term on this branch that re-ranks WHICH "
                         "substitution to make rather than where to edit, which is where "
                         "§52 located the beam's efficacy ceiling (alpha saturates by 3, so "
                         "dPLL is vetoing the substitutions the marginals propose). Costs "
                         "no extra forward: the weights are exact for a compositional "
                         "property. 0 (the default) skips it and reproduces existing beam "
                         "runs byte-for-byte. Needs a compositional --property (not "
                         "instability).")
    ap.add_argument("--beam-temperature", type=float, default=1.5,
                    help="[--decoder beam] stochastic-beam-search temperature (paper: 1.5); "
                         "scales the PLL term relative to the Gumbel noise, so higher = more "
                         "diverse leaves.")
    ap.add_argument("--sample-mode", choices=["sample", "argmax"], default="sample")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--pppl-batch-size", type=int, default=32)

    ap.add_argument("--t-start", type=float, default=None,
                    help="GLP SDEdit start noise level. Default: 0.5 for A (the spec's value, "
                         "chosen for the zinc-finger setting) and 0.7 for B (measured — see "
                         "the note where this default is applied)")
    ap.add_argument("--t-start-pilot", action="store_true",
                    help="run only the t_start in {0.3,0.5,0.7} pilot (spec Part 1) and exit. "
                         "Each t_start runs at both the no-steering anchor and the mid alpha "
                         "so the correction's own drift is separated from the steering gain "
                         "(see the pilot block's comment) — pick on attributable gain, not "
                         "raw concept score.")
    ap.add_argument("--t-start-grid", default="0.3,0.5,0.7",
                    help="[--t-start-pilot] t_start values to sweep (spec Part 1 uses "
                         "0.3,0.5,0.7). Cost is len(grid) x --n-pilot x 2 generations.")
    ap.add_argument("--n-pilot", type=int, default=8,
                    help="[--t-start-pilot] sequences per (t_start, alpha) cell, capped at "
                         "--n-sequences. Default 8 is a smoke-test size — the pilot is cheap "
                         "(~2s/generation for Exp B), so raise it before drawing a conclusion: "
                         "at n=8 the cells' sem on drift is +-0.14..0.30 GRAVY.")
    ap.add_argument("--sde-steps", type=int, default=20)

    # --- on-manifold steering without a correction stage (Exp B) -------------------
    ap.add_argument("--steer-mode", choices=["clamp", "guided", "geodesic"], default="clamp",
                    help="clamp (default, every run so far): edit the activation off the "
                         "manifold, then glp_correct repairs it. guided: ONE guided reverse "
                         "integration in which the push enters at every Euler step, so "
                         "there is no edit to repair and no correction stage at all "
                         "(--guidance-scale replaces alpha; the clamp becomes the "
                         "identity). geodesic: reach the clamp's destination along a "
                         "path that descends grad E at every predictor step, so the edit "
                         "never leaves the manifold in the first place; glp_correct still "
                         "runs on top unless --no-correct, since the two repair different "
                         "things. The three are different operators, not a tuning knob.")
    ap.add_argument("--geodesic-steps", type=int, default=10,
                    help="--steer-mode geodesic: predictor steps per round. Each costs one "
                         "GLP forward+backward, so this is the arm's dominant cost; the "
                         "single-pass study (adhoc_geodesic_steering.py) used 40.")
    ap.add_argument("--geodesic-eta", type=float, default=0.05,
                    help="--steer-mode geodesic: corrector step size in standardized space. "
                         "NOT rescaled per host: at 650M the single-pass geodesic deviated "
                         "from the chord by 0-1%% against 2-4%% at 8M, and whether that is "
                         "the geometry or an under-dosed corrector is unresolved.")
    ap.add_argument("--guidance-scale", type=float, default=20.0,
                    help="--steer-mode guided only: push strength, as a fraction of the "
                         "state's norm per unit time. NOT in alpha's units (alpha is a "
                         "multiple of 1/||v||). Sign is taken from the direction, so pass "
                         "a positive value. Default 20.0 is the value the adhoc guided "
                         "pilots used and is UNVALIDATED as an operating point — sweep it.")
    ap.add_argument("--arms", choices=["both", "corrected", "naive"], default="both",
                    help="which generation arms to run. Default `both` is every run so "
                         "far and must stay the default. `corrected` exists for "
                         "--steer-mode guided, where the naive arm carries no "
                         "information: the push lives inside the integration, so with "
                         "correction off NOTHING steers and all alphas collapse to the "
                         "same unsteered decode. Dropping it halves the job. Do NOT pass "
                         "it in clamp mode, where naive is the comparison that makes the "
                         "corrected arm mean anything.")

    # --- Mahalanobis: the cheap on-manifold reference -------------------------------
    ap.add_argument("--mahalanobis", nargs="?", const="auto", default=None,
                    help="path to mahalanobis.pt from scripts/fit_mahalanobis.py; pass the "
                         "flag with NO value to use <checkpoints>/mahalanobis.pt, which is "
                         "where that script writes it (so a launcher does not have to "
                         "reconstruct a $GLP_RUNS_ROOT path it cannot expand). Given alone "
                         "it only RECORDS d_M per generation; the flags below make it act.")
    ap.add_argument("--density-source", choices=["glp", "mahalanobis"], default="glp",
                    help="where the PER-POSITION density that --mask-selection "
                         "off_manifold/typical ranks by comes from. 'glp' (default): the "
                         "trained prior's flow-matching loss. 'mahalanobis': the distance "
                         "under a Gaussian fitted to the same activations, which is the "
                         "control that decides whether the SELECTION half of GPS needs a "
                         "generative model at all -- the two tie as post-hoc sequence "
                         "rankers (Spearman ~0.95), and whether that parity extends to "
                         "ranking SITES has never been measured. Requires --mahalanobis. "
                         "Nothing else changes, so a cell differs from its GLP parent in "
                         "exactly this one callback.")
    ap.add_argument("--mahalanobis-tau", default=None,
                    help="in-loop trust region: shrink each steering edit until the edited "
                         "activation sits at this distance. A quantile name calibrated by "
                         "the fit ('p95', 'p99') or an absolute distance. Off by default.")
    ap.add_argument("--mahalanobis-filter-tau", default=None,
                    help="final filter threshold, same format. By default this only marks "
                         "rows (mahalanobis_pass) so the pass rate is an OUTCOME; add "
                         "--mahalanobis-reject to actually drop them.")
    ap.add_argument("--mahalanobis-reject", action="store_true",
                    help="drop generations outside --mahalanobis-filter-tau instead of "
                         "marking them. Read finding 4 in CLAUDE.md before using this: the "
                         "pLDDT>=70 cut took a set from 8%% to 38%% junk, and the arms "
                         "survive any filter at different rates, so filtering and then "
                         "comparing arms is survivor-biased. Marking is almost always what "
                         "you want.")

    # --- selection: use the prior to CHOOSE rather than to correct -------------------
    ap.add_argument("--select-by", choices=["last", "glp", "mahalanobis", "random"],
                    default="last",
                    help="per-round selection inside the decoding loop: return the "
                         "best-scoring round instead of the last one. 'last' (default) is "
                         "every run so far. Attacks the decoder's start-independent fixed "
                         "point (CLAUDE.md finding 5) directly, since a mid-chain round is "
                         "closer to the starting protein than the chain's stationary "
                         "distribution.")
    # --- §59: targeted correction (where to REPAIR, not where to edit) ----------
    ap.add_argument("--correct-selection",
                    choices=["all", "off_manifold", "on_manifold", "random"],
                    default="all",
                    help="§59: which of the T steered positions the GLP correction is "
                         "applied to. 'all' (default) corrects every one -- the pre-§59 "
                         "behaviour, reproduced byte for byte. 'off_manifold' corrects the "
                         "--n-correct positions whose STEERED activation the prior scores "
                         "as least protein-like (repair what steering broke); "
                         "'on_manifold' is its mirror (§28: a one-sided rule cannot "
                         "separate a null from a flat axis). 'random' is the MANDATORY "
                         "dose control -- correcting fewer positions is itself an "
                         "intervention, so only targeted-vs-random at matched --n-correct "
                         "isolates the prior's aim. Ranks density_fn(STEERED), unlike "
                         "--mask-selection off_manifold which ranks the pre-steering state.")
    ap.add_argument("--n-correct", type=int, default=None,
                    help="[--correct-selection != all] how many of the T positions to "
                         "correct. >= T (i.e. --n-mutations) is the identity and leaves "
                         "every run unchanged; the sweep is 1..T-1.")
    ap.add_argument("--n-candidates", type=int, default=1,
                    help="best-of-N: generate this many sequences per (init, alpha, arm) "
                         "and keep the best by --candidate-select-by. 1 (default) disables "
                         "it. Costs N times the generation budget.")
    ap.add_argument("--candidate-select-by", choices=["glp", "mahalanobis", "random"],
                    default="glp",
                    help="scorer for --n-candidates. ALWAYS run the 'random' arm too: "
                         "best-of-N improves things partly just by drawing N times, and "
                         "without that control a 'glp' gain is not attributable to the "
                         "prior.")
    ap.add_argument("--max-heldout", type=int, default=None,
                    help="Exp B only: cap the held-out starts per direction. --n-sequences "
                         "is IGNORED for Exp B (it uses every held-out sequence), so this is "
                         "the only way to fit a run into a short QOS. Truncation is safe for "
                         "the paired design — each effect is differenced against that init's "
                         "own alpha=0 run, never against the other direction — but it costs "
                         "power, so a run using it is a pilot.")
    ap.add_argument("--log-round-diagnostics", action="store_true",
                    help="log per-round diffusion loss before/after SDEdit (corrected=True "
                         "rows only) to <out-dir>/round_diagnostics.csv, plus a per-round "
                         "trajectory log (round_feature_activation.csv for A, round_property.csv "
                         "for B — the latter is how you check Exp B's round-count pilot: does "
                         "ΔGRAVY plateau by round 20-50?)")
    ap.add_argument("--log-round-sequences", action="store_true",
                    help="[B] write the sequence as it stands at the END OF EVERY ROUND to "
                         "<out-dir>/round_sequences.csv, so the decoding trajectory can be "
                         "folded round by round (the final-round row duplicates the run's own "
                         "output). Its `sample_id` is COMPOSITE -- '<sample_id>r<round>' -- "
                         "because fold_steering_outputs.py dedups on sample_id alone and would "
                         "otherwise fold only the first round of each sequence; the real id is "
                         "in `base_sample_id`. Fold it with "
                         "`--input round_sequences.csv --out fold_rounds.csv`. "
                         "Implies the per-round trajectory hook (no diffusion-loss calls, so it "
                         "is far cheaper than --log-round-diagnostics).")
    ap.add_argument("--diag-n-repeats", type=int, default=1,
                    help="t/eps repeats for --log-round-diagnostics' diffusion-loss calls "
                         "(kept low by default — this runs every round, not once per sequence)")

    ap.add_argument("--fold", action=argparse.BooleanOptionalAction, default=None,
                    help="ESMFold pLDDT + pTM. Default: True for A (spec: 'Needs folding: "
                         "Yes'), False for B (spec: 'Needs folding: No'). Heavy (16-24GB GPU "
                         "mem, one fold per generated sequence) — use --no-fold for cheap A "
                         "smoke tests, and --fold on B when you need the structural "
                         "naturalness axis rather than pseudo-perplexity (which the "
                         "correction's Leu/Val enrichment flatters — see "
                         "composition_distance). NOTE: for Exp B this flag was previously a "
                         "silent no-op (the only fold call sat inside the Exp A branch and "
                         "plddt was not a B column); it now works for both.")
    ap.add_argument("--skip-diagnostic", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--restart", action="store_true", help="ignore any existing partial CSVs")
    ap.add_argument("--exp-name", help="REQUIRED (unless --out-dir is given): a unique tag "
                                       "for this steering run. The out-dir leaf becomes "
                                       "steering_sae_zinc_<exp-name> (A) / steering_diffmean_hydro_"
                                       "<exp-name> (B). RunLogger redirects metrics/figures to "
                                       "$GLP_RUNS_ROOT/<leaf>/ keyed ONLY on that leaf name, so a "
                                       "non-unique tag silently clobbers another run's "
                                       "metrics/figures — pick a fresh one per run.")
    ap.add_argument("--out-dir", help="explicit out-dir path, overrides --exp-name. Its basename "
                                      "is still the RunLogger redirect key, so keep it unique too.")
    ap.add_argument("--directions", default="auto",
                    help="[B only] steering directions to run. 'up' starts from the held-out "
                         "LOW-GRAVY sequences and applies +alpha*v (raise hydrophobicity); "
                         "'down' starts from the held-out HIGH-GRAVY set and applies -alpha*v "
                         "(lower it). Running both is bidirectional steering: the two "
                         "trajectories should diverge monotonically, which is far stronger "
                         "evidence than one rising curve, and their difference cancels any "
                         "direction-independent drift. 'down' needs `heldout_high` in "
                         "the contrast file. Default 'auto' runs both when that key is "
                         "present and falls back to up-only (with a warning) when it is not, "
                         "so a contrast file built before bidirectional steering still runs "
                         "its original single direction rather than erroring; naming a "
                         "direction explicitly is honoured strictly. Doubles generation cost. "
                         "Exp A is up-only.")
    ap.add_argument("--steer-scope", choices=["masked", "all", "probe"], default="masked",
                    help="which residues the steering push is applied to. `masked` "
                         "(default, and every run before §63) steers only the T positions "
                         "masked this round, leaving the context the LM head reads "
                         "untouched. `all` steers every residue, which is what Huang et "
                         "al. §3.2 do and what CLAUDE.md carries as the untested "
                         "deviation; the correction is then aimed with "
                         "--correct-selection/--n-correct at a subset chosen from the "
                         "whole protein instead of from the T masked ones. `probe` "
                         "(§63.1) pushes all L only to SCORE them, then reverts every "
                         "residue the correction did not pick back to its original "
                         "activation — so the push persists at the masked T (exempted, or "
                         "the decoder would have no steered site to read) plus the m "
                         "repaired ones, and nowhere else. `all` and `probe` share one "
                         "candidate pool and one repair rule and differ only in what the "
                         "background carries, which is the contrast. Gibbs, Exp B.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    is_a = args.experiment == "A"
    method = "sae" if is_a else "diffmean"

    # `gain` ranks positions by the expected property change of what the decoder would
    # write there, so it needs a property that decomposes over residues. Refused here, at
    # parse time, rather than in the loop: an unsatisfied `elif` guard there would fall
    # through to the random branch and the run would look like a successful `gain` cell
    # while actually being a second uniform control.
    gain_aa_scores = None if is_a else property_aa_scores(args.property)
    if args.mask_selection in GAIN_RULES and gain_aa_scores is None:
        ap.error(f"--mask-selection {args.mask_selection} needs a property that decomposes over residues, "
                 f"and {args.property!r} does not: the instability index is a sum over "
                 f"dipeptides, so no per-residue term exists, and charge_at_pH's terminal "
                 f"terms do not distribute over positions. GRAVY only.")
    # GPS-S's weights, refused at parse time for the same reason as `gain` above: an
    # unsatisfied guard inside the decoder would silently fall through to a plain beam and
    # the cell would look like a GPS-S run while being a second lambda=0 control.
    beam_prop_weights = None
    if args.beam_prop_mu != 0.0:
        if args.decoder != "beam":
            ap.error("--beam-prop-mu is GPS-S, a term in the beam's edit score, and this "
                     f"run uses --decoder {args.decoder!r}; it would be silently ignored.")
        if is_a:
            ap.error("--beam-prop-mu needs a steered property and Exp A has none.")
        try:
            beam_prop_weights = resolve_beam_prop_weights_by_key(args.property)
        except ValueError as exc:
            ap.error(f"--beam-prop-mu: {exc}")
    if args.mask_prescreen is not None:
        if args.mask_selection not in GAIN_RULES:
            ap.error(f"--mask-prescreen is only read by {sorted(GAIN_RULES)}, and this run "
                     f"uses {args.mask_selection!r}; it would be silently ignored. The "
                     f"prescreen exists to spare gain's O(L) forward, which no other rule "
                     f"runs.")
        if args.mask_prescreen <= 0:
            ap.error("--mask-prescreen must be positive: a fraction in (0,1] or a count.")
    # §83's joint rule needs BOTH parents' signals, and both of its guards are silent
    # failures rather than crashes: without a steering vector (Exp A) or under the beam
    # decoder the `elif` in the loop is unsatisfied and selection falls through to the
    # random branch, so the cell would look like an `intersection` run in summary.json
    # while being a third uniform control. Refused here for the same reason as `gain`'s
    # property guard above.
    if args.mask_selection == "intersection":
        if is_a:
            ap.error("--mask-selection intersection needs a steering vector for its "
                     "relatedness half, and Exp A has none.")
        if args.decoder != "gibbs":
            ap.error(f"--mask-selection intersection is a masking rule for the Gibbs "
                     f"decoder and this run uses --decoder {args.decoder!r}, which picks "
                     f"its own edit sites; it would be silently ignored.")
    if args.selection_nu and args.mask_selection not in GAIN_RULES:
        ap.error(f"--selection-nu is only read by {sorted(GAIN_RULES)}, and this run uses "
                 f"{args.mask_selection!r}; it would be silently ignored.")
    if args.density_source == "mahalanobis":
        if not args.mahalanobis:
            ap.error("--density-source mahalanobis needs --mahalanobis (the fitted "
                     "covariance); without it the selector would silently fall back to "
                     "the GLP and the cell would look like the control while being a "
                     "second copy of its parent.")
        if (args.mask_selection not in ("off_manifold", "typical")
                and args.correct_selection not in ("off_manifold", "on_manifold")):
            ap.error(f"--density-source is only read by the density selectors "
                     f"(--mask-selection off_manifold/typical, or §59's "
                     f"--correct-selection off_manifold/on_manifold) and this run uses "
                     f"{args.mask_selection!r}/{args.correct_selection!r}; it would be "
                     f"silently ignored.")
    # §59, refused at parse time like the guards above: a flag that would be silently
    # ignored is worse than an error, because summary.json would still record it.
    if args.steer_scope in ("all", "probe"):
        if args.decoder != "gibbs":
            ap.error(f"--steer-scope {args.steer_scope} is Gibbs only; under --decoder "
                     f"beam the push is applied inside the PLL matrix, where 'which "
                     f"positions' means something else entirely.")
        if args.experiment != "B":
            ap.error(f"--steer-scope {args.steer_scope} is defined for Exp B's partial "
                     f"refinement. Exp A resamples every position every round, so "
                     f"steering all of them is already what the masked scope does there.")
    # §63.1: `probe` is defined by what it reverts, so with nothing to revert it is not a
    # cell — it is a second copy of `--steer-scope all`, under a name that would make the
    # two look like a contrast in the figures.
    if args.steer_scope == "probe" and args.correct_selection == "all":
        ap.error("--steer-scope probe needs --correct-selection off_manifold/on_manifold/"
                 "random with --n-correct: repairing every residue leaves nothing "
                 "reverted, which is exactly --steer-scope all.")
    if args.correct_selection != "all":
        if args.n_correct is None:
            ap.error("--correct-selection needs --n-correct (how many of the T positions "
                     "to correct). --n-correct >= --n-mutations is the identity.")
        if args.n_correct < 1:
            ap.error(f"--n-correct must be >= 1, got {args.n_correct}")
        if args.decoder != "gibbs":
            ap.error(f"--correct-selection targets the masked-Gibbs loop's per-round "
                     f"correction and this run uses --decoder {args.decoder!r}, which "
                     f"applies the correction inside the PLL matrix instead.")
    elif args.n_correct is not None:
        ap.error("--n-correct does nothing without --correct-selection.")
    # GPS-L, refused at parse time for the same reason as the two guards above: the beam
    # decoder gets no site rule at all, so a price rule under --decoder beam would run a
    # plain beam cell that LOOKS like GPS-L in its summary.json.
    if args.mask_selection in PRICE_RULES and args.decoder != "gibbs":
        ap.error(f"--mask-selection {args.mask_selection} is a masking rule for the Gibbs "
                 f"decoder and this run uses --decoder {args.decoder!r}, which picks its "
                 f"own edit sites; it would be silently ignored.")

    if is_a and args.concept_detector == "feature_activation":
        if args.concept_threshold is None:
            raise SystemExit("--concept-detector feature_activation requires --concept-threshold "
                              "(from compare_feature_methods.py's own/interplm_exact output for "
                              "this feature/concept).")
        if not args.zinc_finger_feature:
            raise SystemExit("--concept-detector feature_activation requires an explicit "
                              "--zinc-finger-feature -- auto-selection (select_zinc_finger_features) "
                              "is C2H2-specific and would pick the wrong feature for this concept.")

    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.output_dir)
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)
    if args.eval_dir:
        processed = Path(args.eval_dir)
    elif cfg.data.eval_dir:
        processed = resolve_config_data_dir(cfg.data.eval_dir)
    else:
        processed = resolve_storage_dir(out, "swissprot", "GLP_DATA_ROOT", symlink=False) / "processed"

    prop = None if is_a else get_property(args.property)
    # "hydro" rather than "gravy" so the GRAVY leaf is unchanged from before the other two
    # properties existed (runs/steering_crg/steering_diffmean_hydro_* stay findable).
    leaf = "steering_sae_zinc" if is_a else f"steering_diffmean_{prop.leaf}"
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.exp_name:
        out_dir = out / f"{leaf}_{args.exp_name}"
    else:
        # No default: RunLogger redirects metrics/figures to $GLP_RUNS_ROOT/<leaf>/ keyed
        # only on the out-dir basename, so a fixed default leaf (steering_diffmean_hydro)
        # made every Exp B run collide on one shared metrics/figures dir. Force a unique
        # name instead of silently clobbering.
        ap.error(f"steering runs must be uniquely named: pass --exp-name <tag> (leaf becomes "
                 f"{leaf}_<tag>) or --out-dir <path>. Without it, metrics/figures would redirect "
                 f"to a shared $GLP_RUNS_ROOT/{leaf}/ dir and clobber other runs.")
    out_dir.mkdir(parents=True, exist_ok=True)
    run = RunLogger(out_dir)
    run.log_config(cfg)

    # §64: resolved, not as-given. The bug there was a checkpoint that came from a
    # DEFAULT while the config came from a flag, so recording only what was passed would
    # have recorded nothing at all for the one field that mattered.
    scaler_path = Path(args.scaler) if args.scaler else ckpt_dir / "rep_statistics.pt"
    ckpt_path = Path(args.ckpt) if args.ckpt else ckpt_dir / "glp_final.pt"
    scaler = Scaler.load(scaler_path).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # --- the cheap on-manifold reference, if asked for ----------------------------
    maha = tau_loop = tau_filter = None
    needs_maha = (args.mahalanobis_tau or args.mahalanobis_filter_tau
                  or args.select_by == "mahalanobis"
                  or (args.n_candidates > 1 and args.candidate_select_by == "mahalanobis"))
    if args.mahalanobis:
        maha_path = (ckpt_dir / "mahalanobis.pt" if args.mahalanobis == "auto"
                     else Path(args.mahalanobis))
        if not maha_path.exists():
            raise SystemExit(f"{maha_path} does not exist — run "
                             "scripts/fit_mahalanobis.py (or submit_fit_mahalanobis.sh) "
                             "first, or pass --mahalanobis <path> explicitly")
        args.mahalanobis = str(maha_path)
        maha = MahalanobisModel.load(maha_path)
        if maha.d != cfg.model.activation_dim:
            raise SystemExit(
                f"{args.mahalanobis} was fitted at d={maha.d} but this config's activations "
                f"are d={cfg.model.activation_dim} — it is a fit of a different model's "
                "activation distribution, and d_M computed against it is meaningless")
        tau_loop = maha.resolve_tau(args.mahalanobis_tau) if args.mahalanobis_tau else None
        tau_filter = (maha.resolve_tau(args.mahalanobis_filter_tau)
                      if args.mahalanobis_filter_tau else None)
        print(f"[mahalanobis] loaded {args.mahalanobis} (d={maha.d}, n_fit={maha.n_fit:,}); "
              f"trust-region tau={tau_loop}, filter tau={tau_filter}, "
              f"reject={args.mahalanobis_reject}")
    elif needs_maha:
        raise SystemExit("--mahalanobis-tau/--mahalanobis-filter-tau/--select-by mahalanobis "
                         "need --mahalanobis <mahalanobis.pt> (scripts/fit_mahalanobis.py)")

    if args.steer_mode == "guided" and is_a:
        raise SystemExit("--steer-mode guided is Exp B only (it steers along the "
                         "diff-of-means vector; Exp A clamps SAE features)")

    sae = feat_idxs = diffmean_vec = heldout = None
    if is_a:
        from interplm.sae.inference import load_sae_from_hf
        plm = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
        sae = load_sae_from_hf(plm, cfg.data.layer).to(device)

        feat_path = out_dir / "zinc_finger_feature.json"
        if args.zinc_finger_feature is not None:
            feat_idxs = [int(x) for x in args.zinc_finger_feature.split(",") if x.strip()]
            feat_val_f1s = feat_test_f1s = [None] * len(feat_idxs)
        elif feat_path.exists() and not args.restart:
            d = json.loads(feat_path.read_text())
            feat_idxs = d["feature_indices"]
            feat_val_f1s = d.get("val_f1s", [None] * len(feat_idxs))
            feat_test_f1s = d.get("test_f1s", [None] * len(feat_idxs))
        else:
            feat_idxs, feat_val_f1s, feat_test_f1s = select_zinc_finger_features(
                sae, processed, cfg.data.layer, args.zinc_finger_concept,
                top_n=args.top_n_features, n_shards=args.n_shards_per_split)
            feat_path.write_text(json.dumps({
                "feature_indices": feat_idxs, "val_f1s": feat_val_f1s, "test_f1s": feat_test_f1s,
                "concept": args.zinc_finger_concept, "selection_metric": "domain_adjusted_f1",
                "activation_rescale_factors": [float(sae.activation_rescale_factor[i]) for i in feat_idxs],
            }, indent=2))
        f1_str = ", ".join(f"{i}=(val {v:.3f}/test {t:.3f})" if v is not None else f"{i}=?"
                           for i, v, t in zip(feat_idxs, feat_val_f1s, feat_test_f1s))
        print(f"[steering] zinc-finger features = {feat_idxs} (domain-adjusted F1: {f1_str})")
        if args.sae_intervention == "scale_shift":
            default_alphas = "2,5,10,20,30"  # Villegas Garcia & Ansuini's own tested `a` grid
            neutral_alpha = 1.0  # a=1,b=0 is the algebraic identity for this formula
        else:
            default_alphas = "0.5,1,2,4,8"
            neutral_alpha = 0.0  # sae_clamp's null-baseline special-case (see make_steer_fn)
        len_lo, len_hi = (int(x) for x in args.length_range.split(","))
    else:
        from build_property_contrast import build_property_contrast
        contrast_path = (Path(args.contrast) if args.contrast
                         else out_dir / f"{args.property}_contrast.json")
        # NOT args.restart: --restart means "regenerate this run's sequences". Letting it
        # also rebuild the contrast would (a) rescan 12 GB of UniRef50 and (b) silently
        # rebuild with THIS invocation's flags — so a --restart of a run whose contrast was
        # built separately with --match-length would quietly replace the vector with an
        # unmatched one, and the resumed run would no longer be the run it claims to be.
        build_property_contrast(cfg, contrast_path, prop_key=args.property, seed=args.seed,
                                restart=args.restart_contrast, device=device,
                                match_length=args.match_length)
        gd = json.loads(contrast_path.read_text())
        # Pre-generalization files are GRAVY-only and use `gravy_*` keys; read either.
        file_prop = gd.get("property", "gravy")
        if file_prop != args.property:
            ap.error(f"{contrast_path} was built for property {file_prop!r} but "
                     f"--property is {args.property!r}. Point --contrast at the right file "
                     "or pass --restart to rebuild it in place.")
        high_mean = gd.get("prop_high_mean", gd.get("gravy_high_mean"))
        low_mean = gd.get("prop_low_in_mean", gd.get("gravy_low_in_mean"))
        diffmean_vec = torch.tensor(gd["vector"], dtype=torch.float32)
        heldout = gd["heldout"]
        heldout_high = gd.get("heldout_high") or []
        print(f"[steering] {args.property} contrast: high={high_mean:.4f} vs "
              f"low={low_mean:.4f} (||v||={gd['vector_norm']:.4f}), "
              f"{len(heldout)} held-out starting sequences")
        if gd.get("length_gap_pool_sd") is not None and not gd.get("match_length"):
            print(f"[steering] contrast-set length gap {gd['length_gap_pool_sd']:+.2f} pool SD "
                  "(rebuild with --match-length --restart if this is large)")

        # --alpha-mode is implemented by rescaling the vector ONCE, so every call site
        # (pilots included) inherits it and `alpha` keeps its plain meaning in the CSV.
        # Only diffmean_clamp is affected: the projection columns are cosine similarities,
        # which are scale-invariant.
        alpha_scale = 1.0
        if args.arms != "both" and args.steer_mode != "guided":
            ap.error("--arms is for --steer-mode guided, where the naive arm is an "
                     "unsteered decode at every alpha. In clamp mode naive is the "
                     "comparison the corrected arm is read against — dropping it would "
                     "leave the run uninterpretable.")
        if args.steer_mode == "guided":
            # In guided mode alpha IS the guidance scale, so one job sweeps the grid
            # exactly as the clamp arm does and alpha=0 stays the untouched control.
            # --alpha-mode is inert here and must not be accepted: the guidance step is
            # direction-normalized, so ||v|| never enters and rescaling the vector changes
            # nothing — a run labelled `relative` would look comparable to a relative-mode
            # clamp run while being a different quantity entirely.
            if args.alpha_mode != "raw":
                ap.error("--steer-mode guided ignores --alpha-mode (the guidance step is "
                         "direction-normalized, so ||v|| does not enter). Drop it; the "
                         "guidance scale is already in property-independent units.")
            if not args.alphas:
                gs = args.guidance_scale
                args.alphas = ",".join(f"{gs * m:g}" for m in (0.0, 0.05, 0.25, 1.0, 2.0))
                print(f"[steering] steer-mode=guided: alpha IS the guidance scale; "
                      f"defaulting --alphas to {args.alphas} around --guidance-scale={gs:g} "
                      "(UNVALIDATED operating point — sweep it)")
        elif args.alpha_mode == "relative":
            mean_act_norm = gd.get("mean_act_norm")
            if not mean_act_norm or not np.isfinite(mean_act_norm):
                ap.error(f"--alpha-mode relative needs `mean_act_norm` in {contrast_path}, "
                         "which predates it — rebuild the contrast with --restart.")
            alpha_scale = float(mean_act_norm) / float(gd["vector_norm"])
            diffmean_vec = diffmean_vec * alpha_scale
            print(f"[steering] alpha-mode=relative: alpha is now the fraction of mean||h||="
                  f"{mean_act_norm:.4f} added along v/||v|| (raw-mode alpha x {alpha_scale:.3f})")
            if not args.alphas:
                # The raw default grid ('0,...,5,20') was chosen for GRAVY in RAW units; in
                # relative units the same numbers mean an enormous perturbation (alpha=1
                # adds a vector as long as ||h|| itself). And the point of relative mode is a
                # grid SHARED across properties, which cannot be derived from one property's
                # own scale — so it has to be stated explicitly.
                raw_default = [float(a) for a in "0,0.05,0.25,0.5,1,2,5,20".split(",")]
                equiv = ",".join(f"{a / alpha_scale:g}" for a in raw_default)
                ap.error(
                    "--alpha-mode relative requires an explicit --alphas: the raw default "
                    "grid means a different perturbation in these units. For THIS property "
                    f"the raw default grid is equivalent to --alphas {equiv}. Pick one grid "
                    "and pass it to every property, or the runs are not comparable.")
        # The contrast can live outside the run dir (a shared multi-property build passes
        # --contrast), so record where it came from AND copy the two fields the analyses
        # need out of it — otherwise a downstream script that only sees the run dir cannot
        # standardize its numbers or subtract the natural coupling.
        run.log_summary(steered_property=args.property, alpha_mode=args.alpha_mode,
                        mask_selection=args.mask_selection, decoder=args.decoder,
                        # §59. Recorded for the same reason t_start is (see below): a cell
                        # whose correction was partial is indistinguishable afterwards from
                        # one that corrected everything, and that difference IS the result.
                        correct_selection=args.correct_selection,
                        n_correct=args.n_correct,
                        # §63, recorded for exactly the same reason: a cell that steered
                        # every residue is otherwise indistinguishable afterwards from one
                        # that steered only the masked T, and that difference IS the cell.
                        steer_scope=args.steer_scope,
                        mask_without_replacement=bool(args.mask_without_replacement),
                        # §62: the RNG seed, which no cell recorded until now. §61's whole
                        # subject is the between-run term, and the only way to tell a
                        # replicate from a re-run of the same stream was the leaf name.
                        # §64 is the same gap for the checkpoint, so the GLP run goes in
                        # beside it: a cell has to say which model produced it.
                        seed=int(args.seed),
                        glp_ckpt=str(ckpt_path.resolve()),
                        glp_scaler=str(scaler_path.resolve()),
                        n_rounds=args.n_rounds, mask_fraction=args.mask_fraction,
                        # The budget is k = n_mutations when set, else round(mask_fraction*L)
                        # (line 718). Only the second was ever logged, so a finished cell's
                        # summary.json said mask_fraction 0.10 while the cell actually ran a
                        # fixed T=4 -- inert, as submit_huang_regime.sh's caveat warns in
                        # prose. With both keys present the pair says which form ran.
                        n_mutations=args.n_mutations,
                        beam_width=args.beam_width, n_edits=args.n_edits,
                        beam_temperature=args.beam_temperature,
                        alpha_scale=alpha_scale, vector_norm=float(gd["vector_norm"]),
                        contrast_path=str(contrast_path.resolve()),
                        contrast_length_gap_pool_sd=gd.get("length_gap_pool_sd"),
                        contrast_prop_gap_pool_sd=gd.get("prop_gap_pool_sd"),
                        contrast_match_length=bool(gd.get("match_length")),
                        contrast_pool_property_stats=gd.get("pool_property_stats"),
                        contrast_natural_correlations=gd.get("natural_correlations"))
        default_alphas = "0,0.05,0.25,0.5,1,2,5,20"
        neutral_alpha = 0.0  # diffmean_clamp's alpha=0 -> x_new == x exactly, no special-casing
        if args.directions.strip() == "auto":
            directions = ["up", "down"] if heldout_high else ["up"]
            if not heldout_high:
                print("[steering] WARNING: this contrast file has no `heldout_high`, so "
                      "only the 'up' direction will run (it predates bidirectional steering). "
                      "Bidirectional is the stronger design — two trajectories that must "
                      "diverge, whose difference cancels direction-independent drift — so "
                      "rebuild the contrast with --restart to enable it.")
        else:
            directions = [d.strip() for d in args.directions.split(",") if d.strip()]
            bad = [d for d in directions if d not in ("up", "down")]
            if bad:
                ap.error(f"--directions must be 'up' and/or 'down' (or 'auto'), got {bad}")
            if "down" in directions and not heldout_high:
                ap.error(f"--directions includes 'down' but {contrast_path} has no `heldout_high` "
                         "(it predates bidirectional steering). Rebuild it with "
                         "`--contrast <path> --restart`, or pass --directions up.")
        heldout_sets = {"up": heldout, "down": heldout_high}
        if args.max_heldout:
            # The ONLY way to shrink an Exp B run: --n-sequences is ignored here by
            # design. Truncation is safe for the pairing, because every effect is
            # differenced against that same init's own alpha=0 run, not against the other
            # direction — the two held-out sets are different proteins and were never
            # paired with each other. It costs statistical power and nothing else.
            before = {d: len(s) for d, s in heldout_sets.items()}
            heldout_sets = {d: s[: args.max_heldout] for d, s in heldout_sets.items()}
            heldout, heldout_high = heldout_sets["up"], heldout_sets["down"]
            print(f"[steering] --max-heldout {args.max_heldout}: "
                  + ", ".join(f"{d} {before[d]}->{len(s)}" for d, s in heldout_sets.items())
                  + " starts per direction. REDUCED POWER — this is a pilot, do not quote "
                    "it against a full-n run as the same experiment.")
        elif args.n_sequences is not None and args.n_sequences != len(heldout):
            print(f"[steering] --n-sequences ignored for experiment B — using all held-out "
                  "sequences per direction (paired design); use --max-heldout to shrink a run")
        args.n_sequences = len(heldout)
        print("[steering] directions=" + ",".join(
            f"{d}(n={len(heldout_sets[d])})" for d in directions))

    if args.n_sequences is None:
        args.n_sequences = 100
    if args.mask_fraction is None:
        args.mask_fraction = 1.0 if is_a else 0.10
    if args.n_rounds is None:
        args.n_rounds = 100 if is_a else 30
    if args.fold is None:
        args.fold = is_a
    if args.t_start is None:
        # Exp B: 0.7, not the 0.5 inherited from the zinc-finger experiment. A 7-point
        # pilot at n=15 per cell (--t-start-pilot --t-start-grid 0.2..0.8) found 0.5-0.6 to
        # be a pathological band: highest correction drift (1.55/1.69 ΔGRAVY with NO
        # steering), composition cost of +11pp that is clearly nonzero, and — the tell —
        # the *best* pseudo-perplexity, because their Leu/Val enrichment is easy for the MLM
        # to predict. 0.7 gives the strongest AND most reliable steering-attributable gain in
        # the grid (+0.43, p=0.0001) with a composition cost indistinguishable from zero.
        # Confirmed on the full sweep: switching 0.5 -> 0.7 dropped degenerate generations
        # from 62/240 (26%) to 23/300 (7.7%), took alpha=5's usable corrected rows from 2 to
        # 14, and made the dose-response monotone through alpha=5 — i.e. the "breakdown at
        # alpha=5" was an artefact of t_start, not a property of steering strength.
        # Exp A keeps 0.5: none of the above was measured for the SAE-clamp/zinc-finger path.
        args.t_start = 0.5 if is_a else 0.7

    # Logged HERE and not with the other decoding knobs above, because the default is
    # resolved on the lines just above and logging it there writes None. t_start was the
    # one knob missing from summary.json while n_rounds, mask_fraction, mask_selection,
    # decoder and the beam parameters were all present, so there was no way to check after
    # the fact which value a finished cell used -- and §13.4 is precisely the case where a
    # wrong t_start manufactured a finding ("the correction breaks down at alpha=5") that
    # turned out not to exist. Cells generated before this line cannot be verified; they
    # have no t_start key at all, which is the honest state rather than a backfilled guess.
    run.log_summary(t_start=float(args.t_start))

    alphas = [float(a) for a in (args.alphas or default_alphas).split(",") if a.strip()]
    if is_a and neutral_alpha not in alphas:
        # The no-steering anchor (spec's mandatory Pareto anchor, "do NOT use alpha=0
        # [as steering strength], instead run a separate arm with no clamping at all")
        # rides whichever alpha value make_steer_fn treats as an algebraic no-op for
        # the active --sae-intervention (0.0 for clamp, 1.0+b=0 for scale_shift) — but
        # the default grid doesn't include it, so it has to be added explicitly or the
        # anchor arm silently never runs.
        alphas = [neutral_alpha] + alphas

    if is_a:
        directions = ["up"]   # bidirectional is a diff-of-means (Exp B) construct

    steerer = ESMSteerer(cfg.data.model_name, cfg.data.layer, device)
    # GPS-S: reorder the parse-time-validated weights into the beam's own column order.
    if beam_prop_weights is not None:
        beam_prop_weights = order_beam_prop_weights(steerer, beam_prop_weights)

    def b_for(alpha: float) -> float:
        """[A, scale_shift only] the anchor (alpha==neutral_alpha) always uses b=0 (the
        algebraic identity); every other alpha uses the fixed --shift-b."""
        return 0.0 if alpha == neutral_alpha else args.shift_b

    def build_init(i: int, generator: torch.Generator, direction: str = "up"):
        """`direction` selects which held-out set the start comes from: 'up' -> the
        low-score set (steered +v), 'down' -> the high-score set (steered -v). Exp A ignores
        it (random-AA inits).

        Returns (tokens, length, held-out id, starting property score, starting sequence).
        `score` is the generic contrast key, `gravy` the pre-generalization one that
        archived contrast files still use. The starting sequence comes back so every
        property can be differenced init->final, not just the steered one."""
        if is_a:
            length = int(np.random.default_rng(args.seed * 7919 + i).integers(len_lo, len_hi + 1))
            return (random_aa_init_tokens(steerer.tokenizer, length, generator), length,
                    None, None, None)
        ho = heldout_sets[direction][i]
        init_score = ho["score"] if "score" in ho else ho["gravy"]
        return (seq_to_init_tokens(steerer.tokenizer, ho["sequence"]), len(ho["sequence"]),
                ho["id"], init_score, ho["sequence"])

    if args.t_start_pilot:
        extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)
        mid_alpha = alphas[len(alphas) // 2]
        n_pilot = min(args.n_pilot, args.n_sequences)
        t_start_grid = [float(t) for t in args.t_start_grid.split(",") if t.strip()]
        # Each t_start is run at BOTH the no-steering anchor and mid_alpha, on the same
        # seeds (so the two share a masking schedule and differ only by the steer_fn).
        # Scoring a t_start on its steered concept score alone would reward exactly the
        # pathology this pilot needs to avoid: a high t_start injects more noise, so the
        # correction rewrites more of the sequence freely, and on Exp B that free rewriting
        # is itself strongly concept-directed (+1.35 ΔGRAVY at alpha=0 via Leu/Val
        # enrichment, at t_start=0.5). The anchor arm makes that drift measurable, so a
        # t_start can be picked on the steering-ATTRIBUTABLE gain and its composition cost.
        pilot_alphas = [neutral_alpha, mid_alpha] if mid_alpha != neutral_alpha else [neutral_alpha]
        pilot_rows = []
        for t_start in t_start_grid:
            for i in range(n_pilot):
                for alpha in pilot_alphas:
                    seed_i = args.seed * 1000 + i
                    g = torch.Generator().manual_seed(seed_i)
                    g_dev = torch.Generator(device=device).manual_seed(seed_i)
                    init_tokens, length, init_id, init_score, _ = build_init(i, g)
                    seq = masked_gibbs_generate(
                        steerer, init_tokens,
                        steer_fn=make_steer_fn(method, alpha, sae=sae, feat_idxs=feat_idxs, v=diffmean_vec,
                                               intervention=args.sae_intervention, b=b_for(alpha)),
                        correct_fn=lambda a: glp_correct(model, scaler, a, t_start=t_start,
                                                         num_steps=args.sde_steps, device=device, generator=g_dev),
                        mask_fraction=args.mask_fraction, n_rounds=args.n_rounds,
                        stabilize_tol=args.stabilize_tol, sample_mode=args.sample_mode,
                        temperature=args.temperature, generator=g, device=device,
                        selection=args.mask_selection, n_mutations=args.n_mutations,
                        no_revisit=args.mask_without_replacement,
                        score_vec=None if is_a else diffmean_vec)
                    acts = torch.from_numpy(extractor.extract_single(seq)).float()
                    dloss = float(diffusion_loss(model, scaler, acts, n_repeats=args.n_repeats,
                                                 device=device, generator=g_dev).mean())
                    concept = c2h2_concept_score(seq) if is_a else prop.score(seq) - init_score
                    pilot_rows.append({"t_start": t_start, "alpha": alpha, "sample_idx": i,
                                      "length": length, "concept_score": concept,
                                      "pseudo_perplexity": pseudo_perplexity(steerer, seq, device),
                                      "diffusion_loss": dloss,
                                      "composition_distance": composition_distance(seq)})
                    print(f"[t_start-pilot] t_start={t_start} alpha={alpha} sample={i} "
                          f"concept={concept:+.4f} pppl={pilot_rows[-1]['pseudo_perplexity']:.2f} "
                          f"dloss={dloss:.4f} comp={pilot_rows[-1]['composition_distance']:.1f}pp",
                          flush=True)

        # per-t_start read-out: drift vs steering-attributable gain vs composition cost
        print(f"\n[t_start-pilot] anchor alpha={neutral_alpha}, steered alpha={mid_alpha}, "
              f"n={n_pilot} per cell")
        for t_start in t_start_grid:
            base = {r["sample_idx"]: r for r in pilot_rows
                    if r["t_start"] == t_start and r["alpha"] == neutral_alpha}
            steered = {r["sample_idx"]: r for r in pilot_rows
                       if r["t_start"] == t_start and r["alpha"] == mid_alpha}
            if not base:
                continue
            drift = float(np.mean([r["concept_score"] for r in base.values()]))
            comp_b = float(np.mean([r["composition_distance"] for r in base.values()]))
            common = sorted(set(base) & set(steered))
            attr = (float(np.mean([steered[i]["concept_score"] - base[i]["concept_score"]
                                   for i in common])) if common else float("nan"))
            comp_s = (float(np.mean([steered[i]["composition_distance"] for i in common]))
                      if common else float("nan"))
            pppl_s = (float(np.mean([steered[i]["pseudo_perplexity"] for i in common]))
                      if common else float("nan"))
            print(f"[t_start-pilot] t_start={t_start}: drift(no steering)={drift:+.4f}  "
                  f"attributable={attr:+.4f}  composition={comp_b:.1f}->{comp_s:.1f}pp  "
                  f"pppl={pppl_s:.2f}")
        print("[t_start-pilot] pick the t_start with the best attributable gain per unit of "
              "drift/composition cost — NOT the largest raw concept score.")
        pilot_csv = out_dir / "t_start_pilot.csv"
        with open(pilot_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pilot_rows[0].keys()))
            w.writeheader(); w.writerows(pilot_rows)
        print(f"[t_start-pilot] wrote {pilot_csv} — pick a t_start from this, then re-run "
              f"without --t-start-pilot (--t-start <chosen>).")
        return

    if args.generation_pilot:
        if is_a:
            ap.error("--generation-pilot is an Exp B diagnostic (it needs the real held-out "
                     "starting proteins to measure what the decode loop costs)")
        extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)
        mid_alpha = alphas[len(alphas) // 2]
        pilot_alphas = sorted({neutral_alpha, mid_alpha})
        rounds_grid = [int(x) for x in args.rounds_grid.split(",") if x.strip()]
        temp_grid = [float(x) for x in args.temperature_grid.split(",") if x.strip()]
        mf_grid = ([float(x) for x in args.mask_fraction_grid.split(",") if x.strip()]
                   or [args.mask_fraction])
        n_pilot = min(args.n_pilot, len(heldout_sets["up"]))
        print(f"[gen-pilot] rounds={rounds_grid} temps={temp_grid} alphas={pilot_alphas} "
              f"arms=naive,corrected n={n_pilot} (direction=up)", flush=True)
        rows_p, sid = [], 0
        for n_rounds in rounds_grid:
          for mask_frac in mf_grid:
            for temp in temp_grid:
                for alpha in pilot_alphas:
                    for corrected in (False, True):
                        for i in range(n_pilot):
                            seed_i = args.seed * 1000 + i
                            g = torch.Generator().manual_seed(seed_i)
                            g_dev = torch.Generator(device=device).manual_seed(seed_i)
                            init_tokens, length, init_id, init_score, init_seq = build_init(
                                i, g, "up")
                            seq = masked_gibbs_generate(
                                steerer, init_tokens,
                                steer_fn=make_steer_fn(method, alpha, v=diffmean_vec),
                                correct_fn=(lambda a: glp_correct(
                                    model, scaler, a, t_start=args.t_start,
                                    num_steps=args.sde_steps, device=device, generator=g_dev))
                                if corrected else (lambda a: a),
                                mask_fraction=mask_frac, n_rounds=n_rounds,
                                stabilize_tol=args.stabilize_tol, sample_mode=args.sample_mode,
                                temperature=temp, generator=g, device=device,
                                selection=args.mask_selection, n_mutations=args.n_mutations,
                                no_revisit=args.mask_without_replacement,
                                score_vec=diffmean_vec)
                            rows_p.append({
                                "sample_id": sid, "init_sequence_id": init_id,
                                "n_rounds": n_rounds, "temperature": temp, "alpha": alpha,
                                "mask_fraction": mask_frac, "selection": args.mask_selection,
                                "corrected": corrected, "direction": "up", "length": length,
                                "property": args.property,
                                "prop_init": init_score, "prop_final": prop.score(seq),
                                "delta_prop": prop.score(seq) - init_score,
                                **property_columns(init_seq, seq),
                                "naturalness_score": pseudo_perplexity(
                                    steerer, seq, device, batch_size=args.pppl_batch_size),
                                "max_homopolymer_run": max_homopolymer_run(seq),
                                "unique_aa_count": len(set(seq)),
                                "composition_distance": composition_distance(seq),
                                "sequence": seq})
                            sid += 1
                        print(f"[gen-pilot] rounds={n_rounds} mask={mask_frac} T={temp} "
                              f"alpha={alpha} corrected={corrected} done ({sid} total)",
                              flush=True)
        out_csv = out_dir / "generation_pilot.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_p[0].keys()))
            w.writeheader(); w.writerows(rows_p)
        print(f"[gen-pilot] wrote {out_csv} ({len(rows_p)} sequences). Fold it with:\n"
              f"  sbatch scripts/cluster/submit_fold.sh <run-dir> --input {out_csv} "
              f"--out {out_dir / 'generation_pilot_fold.csv'}")
        return

    if not args.skip_diagnostic:
        acts_test, _, _ = sl.load_split(processed, "test", cfg.data.layer, n_shards=args.n_shards_per_split)
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(acts_test.shape[0], generator=g)[:args.n_samples_diagnostic]
        baseline_acts = acts_test[idx].float()
        # neutral_alpha (null-baseline condition, see make_steer_fn) is redundant here —
        # the diagnostic already has its own unclamped "baseline" row.
        diag_alphas = [a for a in alphas if a != neutral_alpha]
        if is_a and args.sae_intervention == "scale_shift":
            diag_clamp_fn = lambda a, al: sae_scale_shift(sae, a, feat_idxs, al, args.shift_b)
        elif is_a:
            diag_clamp_fn = lambda a, al: sae_clamp(sae, a, feat_idxs, al)
        else:
            diag_clamp_fn = lambda a, al: diffmean_clamp(diffmean_vec, a, al)
        # `correct_fn` here is deliberately generation-free: one SDEdit pass straight onto the
        # clamped activations, so Part 0 also answers "does the correction operator itself
        # recover a heavily-clamped activation, or does the collapse need the Gibbs loop?"
        g_diag = torch.Generator(device=device).manual_seed(args.seed)
        run_off_manifold_diagnostic(model, scaler, diag_clamp_fn, diag_alphas, baseline_acts,
                                    out_dir, run, device, args.n_repeats, args.seed, args.experiment,
                                    correct_fn=lambda a: glp_correct(
                                        model, scaler, a, t_start=args.t_start,
                                        num_steps=args.sde_steps, device=device, generator=g_diag))

    if not args.skip_generate:
        extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)

        # "gravy" rather than the property key for the hydrophobicity run, so the archived
        # expB_diffmean_gravy.csv name is unchanged; charge/instability get their own.
        csv_name = "expA_sae_zincfinger.csv" if is_a else f"expB_diffmean_{args.property}.csv"
        csv_path = out_dir / csv_name
        existing = []
        if csv_path.exists() and not args.restart:
            with open(csv_path) as f:
                existing = list(csv.DictReader(f))
        if is_a and existing and "concept_count_strict" not in existing[0]:
            raise SystemExit(
                f"{csv_path} predates the PROSITE-primary `motif_hit`/`concept_count` change "
                "(2026-08-19) -- its rows were scored with C2H2_RE (strict), not "
                "C2H2_RE_PROSITE. Resuming would silently mix the two detectors' semantics "
                "in one file/column. Use --restart (rescoring everything under PROSITE) or a "
                "new --exp-name (keeping the old CSV as-is for historical comparison).")
        done_counts = {}
        for r in existing:
            # legacy CSVs (pre-bidirectional) have no direction column -> they are all "up"
            key = (r.get("direction") or "up", r["alpha"], r["corrected"])
            done_counts[key] = done_counts.get(key, 0) + 1

        if is_a:
            fieldnames = ["sample_id", "alpha", "corrected", "length", "concept_detector",
                         "motif_hit",
                         "concept_count", "concept_count_strict", "concept_count_loose",
                         "naturalness_score",
                         "diffusion_loss", "max_homopolymer_run", "unique_aa_count",
                         "composition_distance",
                         "target_feature_activation_mean", "target_feature_activation_max",
                         "target_feature_peak_residue", "plddt", "ptm", "sequence"]
        else:
            fieldnames = (["sample_id", "init_sequence_id", "alpha", "corrected", "length",
                          "property", "prop_init", "prop_final", "delta_prop"]
                          + PROPERTY_COLUMNS +
                          ["naturalness_score",
                           "diffusion_loss", "max_homopolymer_run", "unique_aa_count",
                           "composition_distance",
                           "target_projection_mean", "target_projection_max",
                           "plddt", "ptm", "direction"]
                          # only when the run actually produces them: an all-None column
                          # in every past run's schema would trip the append guard below
                          # for no reason
                          + (MAHA_COLUMNS if maha is not None else [])
                          + (CANDIDATE_COLUMNS if args.n_candidates > 1 else [])
                          + (STOP_COLUMNS if args.stop_criterion != "none" else [])
                          + (SITE_COLUMNS if args.decoder == "gibbs" else [])
                          + (INTERSECTION_COLUMNS
                             if args.mask_selection == "intersection" else [])
                          + ["sequence"])

        mode = "a" if existing else "w"
        if existing and set(existing[0].keys()) != set(fieldnames):
            # Appending rows in a different schema to an existing CSV produces a file whose
            # header does not describe its own later rows — silent corruption that only
            # shows up as nonsense in the analysis. This fires for runs started before the
            # multi-property columns existed.
            added = sorted(set(fieldnames) - set(existing[0]))
            dropped = sorted(set(existing[0]) - set(fieldnames))
            ap.error(
                f"{csv_path} was written with a different column set (added: {added or '-'}; "
                f"dropped: {dropped or '-'}), so resuming would append rows the header does "
                "not describe. Pass --restart to regenerate it, or point --out-dir/--exp-name "
                "at a fresh run.")
        rows_for_analysis = []
        for r in existing:
            # legacy CSVs (pre-generalization) carry only delta_gravy, which was the
            # steered property's delta by construction there.
            concept_score = ((1.0 if r["motif_hit"] == "True" else 0.0) if is_a
                             else float(r.get("delta_prop") or r["delta_gravy"]))
            rows_for_analysis.append({
                **r, "alpha": float(r["alpha"]), "corrected": r["corrected"] == "True",
                "direction": r.get("direction") or "up",
                "naturalness_score": float(r["naturalness_score"]),
                "diffusion_loss": float(r["diffusion_loss"]), "concept_score": concept_score,
            })
        sample_id = len(existing)

        diag_path = out_dir / "round_diagnostics.csv"
        diag_fieldnames = ["sample_id", "alpha", "corrected", "round",
                           "diffusion_loss_pre", "diffusion_loss_post"]
        diag_file = diag_writer = None
        if args.log_round_diagnostics:
            diag_mode = "a" if diag_path.exists() and not args.restart else "w"
            diag_file = open(diag_path, diag_mode, newline="")
            diag_writer = csv.DictWriter(diag_file, fieldnames=diag_fieldnames)
            if diag_mode == "w":
                diag_writer.writeheader()

        roundlog_name = "round_feature_activation.csv" if is_a else "round_property.csv"
        roundlog_path = out_dir / roundlog_name
        roundlog_fieldnames = (["sample_id", "alpha", "corrected", "round",
                                "feature_activation_mean", "feature_activation_max"] if is_a
                               else ["sample_id", "alpha", "corrected", "round",
                                     "property", "prop_current"])
        roundlog_file = roundlog_writer = None
        if args.log_round_diagnostics:
            rl_mode = "a" if roundlog_path.exists() and not args.restart else "w"
            roundlog_file = open(roundlog_path, rl_mode, newline="")
            roundlog_writer = csv.DictWriter(roundlog_file, fieldnames=roundlog_fieldnames)
            if rl_mode == "w":
                roundlog_writer.writeheader()

        # --log-round-sequences: the trajectory itself, one row per (sequence, round).
        # Separate file from round_property.csv because it is a different unit of record
        # (a sequence, not a scalar) and because the fold stage reads it directly, so its
        # header has to match what that stage keys on.
        roundseq_path = out_dir / "round_sequences.csv"
        roundseq_fieldnames = ["sample_id", "base_sample_id", "init_sequence_id",
                               "direction", "alpha", "corrected", "round", "property",
                               "prop_current", "length", "sequence"]
        roundseq_file = roundseq_writer = None
        if args.log_round_sequences:
            rs_mode = "a" if roundseq_path.exists() and not args.restart else "w"
            if rs_mode == "a":
                with open(roundseq_path, newline="") as fh:
                    head = next(csv.reader(fh), [])
                if head != roundseq_fieldnames:
                    raise SystemExit(
                        f"{roundseq_path} exists with a different header; pass --restart "
                        f"or move it aside")
            roundseq_file = open(roundseq_path, rs_mode, newline="")
            roundseq_writer = csv.DictWriter(roundseq_file, fieldnames=roundseq_fieldnames)
            if rs_mode == "w":
                roundseq_writer.writeheader()

        # Step 3B's monitoring deliverable: the GLP's sequence-level diffusion loss round
        # by round, per sequence. Its own file, never the round log, so adding it cannot
        # change an existing run's schema. Written for the ADAPTIVE arm (where it is what
        # the criterion reads) and for `preset` too when asked, since the control's
        # trajectories are what show the two arms stopped at the same rounds for different
        # reasons.
        stoptrace_path = out_dir / "stop_trace.csv"
        stoptrace_file = stoptrace_writer = None
        want_trace = args.stop_trace or args.stop_criterion == "glp_patience"
        if not is_a and want_trace:
            st_mode = "a" if stoptrace_path.exists() and not args.restart else "w"
            stoptrace_file = open(stoptrace_path, st_mode, newline="")
            stoptrace_writer = csv.DictWriter(
                stoptrace_file, fieldnames=["sample_id", "stop_key", "direction", "alpha",
                                            "corrected", "round", "glp_loss",
                                            "running_min", "n_stale", "stopped"])
            if st_mode == "w":
                stoptrace_writer.writeheader()

        # The adaptive arm's realized stop rounds, keyed by `stop_key`. Dumped at the end
        # so build_stop_round_control.py can permute them into the matched control.
        stop_rounds_realized: Dict[str, int] = {}
        stop_rounds_preset: Dict[str, int] = {}
        if args.stop_criterion == "preset":
            if not args.stop_rounds_file:
                ap.error("--stop-criterion preset needs --stop-rounds-file (built by "
                         "scripts/build_stop_round_control.py from the adaptive arm's "
                         "stop_rounds.json)")
            with open(args.stop_rounds_file) as fh:
                loaded = json.load(fh)
            stop_rounds_preset = {k: int(v) for k, v in
                                  (loaded.get("stop_rounds", loaded)).items()}
            print(f"[step3b] preset stop rounds: {len(stop_rounds_preset)} entries from "
                  f"{args.stop_rounds_file}")

        # Which arms the generation loop runs. `both` for every run so far; see --arms.
        arms_to_run = {"both": (False, True), "naive": (False,),
                       "corrected": (True,)}[args.arms]
        if args.arms != "both":
            print(f"[steering] --arms {args.arms}: running only the "
                  f"{'corrected' if args.arms == 'corrected' else 'naive'} arm")

        # Per-round selection scores: written whenever --select-by is active, not gated on
        # --log-round-diagnostics, because this IS the record of what selection chose. Its
        # spread across rounds is the only way to tell "the prior picked a better round"
        # from "every round scored the same and selection was a no-op".
        roundsel_path = out_dir / "round_selection.csv"
        roundsel_file = roundsel_writer = None
        if not is_a and args.select_by != "last":
            rs_mode = "a" if roundsel_path.exists() and not args.restart else "w"
            roundsel_file = open(roundsel_path, rs_mode, newline="")
            roundsel_writer = csv.DictWriter(
                roundsel_file, fieldnames=["sample_id", "alpha", "corrected", "round",
                                           "select_by", "score"])
            if rs_mode == "w":
                roundsel_writer.writeheader()

        # Best-of-N: every candidate, not only the winner (see select_best_candidate).
        cand_path = out_dir / "candidates.csv"
        cand_file = cand_writer = None
        if args.n_candidates > 1:
            c_mode = "a" if cand_path.exists() and not args.restart else "w"
            cand_file = open(cand_path, c_mode, newline="")
            cand_writer = csv.DictWriter(
                cand_file, fieldnames=["sample_id", "alpha", "corrected", "candidate",
                                       "select_by", "score", "chosen", "sequence"])
            if c_mode == "w":
                cand_writer.writeheader()

        with open(csv_path, mode, newline="") as fcsv:
            w = csv.DictWriter(fcsv, fieldnames=fieldnames)
            if mode == "w":
                w.writeheader()
            for direction in directions:
                # -v for the down direction; `alpha` stays the magnitude in the CSV so both
                # directions share an x-axis and `direction` carries the sign.
                sign = 1.0 if direction == "up" else -1.0
                n_seq_dir = args.n_sequences if is_a else len(heldout_sets[direction])
                for alpha in alphas:
                    for corrected in arms_to_run:
                        key = (direction, str(alpha), str(corrected))
                        n_done = done_counts.get(key, 0)
                        for i in range(n_done, n_seq_dir):
                            seed_i = args.seed * 1_000_003 + sample_id
                            g = torch.Generator().manual_seed(seed_i)
                            g_dev = torch.Generator(device=device).manual_seed(seed_i)
                            # Step 3A's density scoring draws its own (t, eps), so it must
                            # NOT share g_dev: scoring positions would otherwise advance the
                            # sampling stream and the new selection modes would differ from
                            # `random` in the generation noise as well as in which positions
                            # move, which is not the matched-budget comparison the plan asks
                            # for. Offset is an arbitrary fixed prime.
                            g_dens = torch.Generator(device=device).manual_seed(seed_i + 7919)

                            (init_tokens, length, init_sequence_id, init_score,
                             init_seq) = build_init(i, g, direction)
                            # spec's selection caveat: Exp A's no-steering anchor (alpha==
                            # neutral_alpha) keeps the LAST round (select_fn=None), not the
                            # z_k-argmax criterion, to avoid cherry-picking an unsteered run's
                            # best-looking round. Exp B never selects (always last round).
                            use_select = is_a and alpha != neutral_alpha

                            # sign flips the diff-of-means vector for the down direction;
                            # alpha=0 is identity either way, which is what makes the
                            # alpha=0 down arm a clean read on the correction's own drift
                            # from a HIGH-GRAVY start (a fixed hydrophobic bias would still
                            # push up there; mean-reversion would push down).
                            if args.steer_mode == "guided":
                                # the push happens inside the integration, so the clamp is
                                # the identity and `glp_correct` never runs: there is no
                                # off-manifold edit for it to repair. alpha survives only
                                # as the on/off and sign switch, so the alpha=0 arm is
                                # still the untouched control it is everywhere else.
                                steer_fn = lambda x: x
                            elif args.steer_mode == "geodesic":
                                # same destination as the clamp, reached along a path that
                                # stays in high density. alpha=0 is NOT identity here: the
                                # corrector still runs, which is this arm's own drift and
                                # is differenced out exactly like the correction's.
                                steer_fn = make_steer_fn("diffmean_geodesic", sign * alpha,
                                                         v=diffmean_vec, geo_model=model,
                                                         geo_scaler=scaler,
                                                         geo_steps=args.geodesic_steps,
                                                         geo_eta=args.geodesic_eta)
                            else:
                                # sign flips the diff-of-means vector for the down
                                # direction; alpha=0 is identity either way.
                                steer_fn = make_steer_fn(method, sign * alpha, sae=sae,
                                                         feat_idxs=feat_idxs, v=diffmean_vec,
                                                         intervention=args.sae_intervention,
                                                         b=b_for(alpha) if is_a else 0.0)

                            if maha is not None and tau_loop is not None:
                                # Trust region on the EDIT, not on the activation: it takes
                                # the unedited and edited endpoints, so it constrains how
                                # far steering may move this activation without knowing
                                # which steering method produced it, and leaves an
                                # already-atypical start untouched rather than pulling it
                                # toward the mean (that would be a second intervention).
                                def steer_fn(a, _inner=steer_fn, _tau=tau_loop):
                                    return maha.project(a, _inner(a), _tau).to(a.dtype)

                            def correct_fn(a, _corrected=corrected, _g=g_dev, _alpha=alpha,
                                           _sign=sign):
                                if not _corrected:
                                    return a
                                if args.steer_mode == "guided":
                                    # alpha IS the guidance scale here (see the grid default
                                    # in main); sign flips it for the down direction, and
                                    # alpha=0 leaves sample_on_manifold_guided reproducing
                                    # plain SDEdit bit for bit — the control arm.
                                    return glp_guide(model, scaler, a, diffmean_vec,
                                                     _sign * _alpha,
                                                     t_start=args.t_start,
                                                     num_steps=args.sde_steps, device=device,
                                                     generator=_g)
                                return glp_correct(model, scaler, a, t_start=args.t_start,
                                                  num_steps=args.sde_steps, device=device, generator=_g)

                            diag_fn = None
                            if diag_writer is not None and corrected:
                                def diag_fn(round_idx, clamped, corrected_acts,
                                           _sample_id=sample_id, _alpha=alpha, _g=g_dev):
                                    loss_pre = float(diffusion_loss(
                                        model, scaler, clamped.detach(), n_repeats=args.diag_n_repeats,
                                        device=device, generator=_g).mean())
                                    loss_post = float(diffusion_loss(
                                        model, scaler, corrected_acts.detach(), n_repeats=args.diag_n_repeats,
                                        device=device, generator=_g).mean())
                                    diag_writer.writerow({
                                        "sample_id": _sample_id, "alpha": _alpha, "corrected": True,
                                        "round": round_idx, "diffusion_loss_pre": loss_pre,
                                        "diffusion_loss_post": loss_post})
                                    diag_file.flush()

                            select_fn = None
                            if use_select:
                                def select_fn(round_idx, cur_seq, _sample_id=sample_id, _alpha=alpha,
                                             _corrected=corrected):
                                    acts = torch.from_numpy(extractor.extract_single(cur_seq)).float()
                                    mean_act, max_act = target_signal(method, acts, device, sae=sae,
                                                                      feat_idxs=feat_idxs, v=diffmean_vec)
                                    if roundlog_writer is not None:
                                        roundlog_writer.writerow({
                                            "sample_id": _sample_id, "alpha": _alpha, "corrected": _corrected,
                                            "round": round_idx, "feature_activation_mean": mean_act,
                                            "feature_activation_max": max_act})
                                        roundlog_file.flush()
                                    # max, not mean: the target feature is sparse (active at a
                                    # handful of positions at most), so a length-diluted mean
                                    # can't tell a round with a strong local hit from none at all.
                                    return max_act

                            log_fn = None
                            if not is_a and (roundlog_writer is not None
                                             or roundseq_writer is not None):
                                def log_fn(round_idx, cur_seq, _sample_id=sample_id, _alpha=alpha,
                                          _corrected=corrected, _direction=direction,
                                          _init=init_sequence_id):
                                    score = prop.score(cur_seq)
                                    if roundlog_writer is not None:
                                        roundlog_writer.writerow({
                                            "sample_id": _sample_id, "alpha": _alpha,
                                            "corrected": _corrected, "round": round_idx,
                                            "property": args.property, "prop_current": score})
                                        roundlog_file.flush()
                                    if roundseq_writer is not None:
                                        roundseq_writer.writerow({
                                            "sample_id": f"{_sample_id}r{round_idx}",
                                            "base_sample_id": _sample_id,
                                            "init_sequence_id": _init, "direction": _direction,
                                            "alpha": _alpha, "corrected": _corrected,
                                            "round": round_idx, "property": args.property,
                                            "prop_current": score, "length": len(cur_seq),
                                            "sequence": cur_seq})
                                        roundseq_file.flush()

                            # Exp B per-round selection (--select-by): return the round the
                            # prior likes best instead of the last one. Exp A's own
                            # z_k-argmax selection takes precedence — it is a different
                            # criterion (the steered feature's activation), and silently
                            # replacing it would change what Exp A measures.
                            if select_fn is None and not is_a and args.select_by != "last":
                                _round_scorer = make_sequence_scorer(
                                    args.select_by, model=model, scaler=scaler, maha=maha,
                                    extractor=extractor, device=device,
                                    n_repeats=args.diag_n_repeats, generator=g_dev)

                                def select_fn(round_idx, cur_seq, _s=_round_scorer,
                                              _sample_id=sample_id, _alpha=alpha,
                                              _corrected=corrected):
                                    sc = _s(cur_seq)
                                    if roundsel_writer is not None:
                                        roundsel_writer.writerow({
                                            "sample_id": _sample_id, "alpha": _alpha,
                                            "corrected": _corrected, "round": round_idx,
                                            "select_by": args.select_by, "score": sc})
                                        roundsel_file.flush()
                                    return sc

                            # ---- step 3B: the stopping policy ----------------------
                            # Built per generation so each sequence gets its own loss
                            # history. `_stopped_at` is a one-element list because the
                            # closure has to write a value the enclosing scope reads back
                            # after generation, and the row needs the realized round.
                            stop_fn = None
                            _skey = stop_key(direction, corrected, alpha,
                                             str(init_sequence_id))
                            _stopped_at: List[Optional[int]] = [None]
                            if not is_a and args.stop_criterion != "none":
                                # Its own RNG stream, like 3A's density scoring: the
                                # monitoring draws (t, eps) to evaluate the loss, and
                                # sharing g_dev would make the adaptive arm differ from its
                                # control in the SAMPLING noise as well as in when it
                                # stopped. Arbitrary fixed prime offset.
                                g_stop = torch.Generator(device=device).manual_seed(
                                    seed_i + 104729)
                                _hist: Dict[str, Any] = {"best": None, "stale": 0}
                                _preset = stop_rounds_preset.get(_skey)

                                def stop_fn(round_idx, clean_acts, _skey=_skey,
                                            _h=_hist, _g=g_stop, _preset=_preset,
                                            _sample_id=sample_id, _alpha=alpha,
                                            _corrected=corrected, _direction=direction,
                                            _at=_stopped_at):
                                    # The loss is only COMPUTED when something reads it:
                                    # the preset arm needs no monitoring, and paying for it
                                    # there would make the control slower for no reason —
                                    # but we still trace it when asked, because the two
                                    # arms' trajectories at equal rounds are the evidence
                                    # that they stopped for different reasons.
                                    loss = None
                                    if args.stop_criterion == "glp_patience" or stoptrace_writer:
                                        loss = float(fm.per_sample_loss(
                                            model, scaler, clean_acts.detach(),
                                            n_repeats=(args.stop_n_repeats
                                                       or args.n_repeats),
                                            device=device, generator=_g).mean())
                                    if args.stop_criterion == "glp_patience":
                                        if _h["best"] is None or loss < _h["best"]:
                                            _h["best"], _h["stale"] = loss, 0
                                        else:
                                            _h["stale"] += 1
                                        stop = _h["stale"] >= args.stop_patience
                                    else:
                                        # preset: stop once this sequence has had the
                                        # rounds its control assignment allots it. A key
                                        # missing from the file means the adaptive arm
                                        # never produced that cell, and silently running
                                        # the full --n-rounds there would put an unmatched
                                        # generation in the control; fail loudly instead.
                                        if _preset is None:
                                            raise KeyError(
                                                f"--stop-criterion preset: no stop round "
                                                f"for '{_skey}' in {args.stop_rounds_file}")
                                        stop = (round_idx + 1) >= _preset
                                    if stoptrace_writer is not None:
                                        stoptrace_writer.writerow({
                                            "sample_id": _sample_id, "stop_key": _skey,
                                            "direction": _direction, "alpha": _alpha,
                                            "corrected": _corrected, "round": round_idx,
                                            "glp_loss": loss, "running_min": _h["best"],
                                            "n_stale": _h["stale"], "stopped": stop})
                                        stoptrace_file.flush()
                                    if stop:
                                        _at[0] = round_idx + 1
                                    return stop

                            # Which residues the selector actually spent its budget on.
                            # Reset per generation (and so per best-of-N candidate, which
                            # leaves the winner's own tally in place for n_candidates=1 --
                            # every selector run so far).
                            _sites: List[int] = []

                            def _record_sites(round_idx, positions, _s=_sites):
                                _s.extend(int(p) for p in positions.tolist())

                            # Where on each axis the composite's picks actually landed.
                            # Only `composite` calls this, so the columns stay empty for
                            # every other selection rather than being filled with a
                            # quantity that has no meaning there.
                            _ranks: List[Tuple[float, float]] = []

                            _degen: List[int] = []

                            def _record_degen(round_idx, _d=_degen):
                                _d.append(int(round_idx))

                            def _record_ranks(round_idx, r_prop, r_dens, _r=_ranks):
                                _r.append((r_prop, r_dens))

                            # §83's k_final, one per round: how far the intersection's
                            # expansion loop had to reach before T positions survived in
                            # both parents' top-k. Only `intersection` calls this.
                            _kfin: List[int] = []

                            def _record_kfin(round_idx, k_final, _k=_kfin):
                                _k.append(int(k_final))

                            if args.density_source == "mahalanobis":
                                # Per-position distance under the fitted covariance.
                                # Returned on CPU like per_sample_loss, so the selector
                                # branch needs no change at all.
                                def density_fn(a, _m=maha):
                                    return _m.distance(a.float().to(device)).cpu()
                            else:
                                def density_fn(a):
                                    return fm.per_sample_loss(
                                        model, scaler, a, n_repeats=args.n_repeats,
                                        device=device, generator=g_dens,
                                        shared_t=bool(args.density_shared_t))

                            def generate_once(_sel=select_fn, _s=_sites):
                                _s.clear()
                                if args.decoder == "beam":
                                    # beam search shares steer_fn/correct_fn (steering + GLP enter
                                    # through the PLL matrix A) but is Exp B only; select_fn/log_fn
                                    # are threaded so Exp A's z_k-selection and the round-property
                                    # log keep working, though Exp B uses neither.
                                    return steered_beam_search_generate(
                                        steerer, init_tokens, steer_fn, correct_fn,
                                        beam_width=args.beam_width, n_edits=args.n_edits,
                                        temperature=args.beam_temperature, generator=g, device=device,
                                        select_fn=_sel, log_fn=log_fn,
                                        # GPS-M / GPS-O (§44, §47.2-3). Same per-position
                                        # statistic the Gibbs selectors rank by; inert at
                                        # the default lambda=0, which costs no forward.
                                        density_fn=lambda a: fm.per_sample_loss(
                                            model, scaler, a, n_repeats=args.n_repeats,
                                            device=device, generator=g_dens,
                                            shared_t=bool(args.density_shared_t)),
                                        density_lambda=float(args.beam_density_lambda),
                                        density_mode=args.beam_density_mode,
                                        # GPS-S (§53). Per-SUBSTITUTION, so unlike every
                                        # other term it re-ranks WHICH residue to write.
                                        # Resolved once per run and lru_cached; inert at
                                        # the default mu=0, and free even when active.
                                        prop_weights=beam_prop_weights,
                                        prop_mu=float(args.beam_prop_mu),
                                        # Same convention as score_vec below: steering up
                                        # wants high-w residues, down wants low-w.
                                        prop_sign=float(sign))
                                return masked_gibbs_generate(
                                    steerer, init_tokens, steer_fn, correct_fn, args.mask_fraction,
                                    args.n_rounds, args.stabilize_tol, args.sample_mode,
                                    args.temperature, g, device, diag_fn=diag_fn, select_fn=_sel,
                                    log_fn=log_fn, selection=args.mask_selection,
                                    n_mutations=args.n_mutations,
                                    no_revisit=args.mask_without_replacement,
                                    # sign-adjust so relatedness masks positions opposed to THIS
                                    # direction's target: for 'down' (sign=-1) the residues most
                                    # opposed to lowering the property are the ones most aligned
                                    # with +v (highest property), so the vector must flip too —
                                    # cosine is scale-invariant, so the alpha_scale on diffmean_vec
                                    # is irrelevant here and only the sign matters. Inert for
                                    # random/confidence (they ignore score_vec).
                                    score_vec=None if is_a else sign * diffmean_vec,
                                    # Step 3A's per-position signal. Raw (un-standardized)
                                    # activations in, one loss per residue out — the same
                                    # statistic the selector ranked whole sequences by,
                                    # applied per position. Built unconditionally; inert for
                                    # the selection modes that ignore it.
                                    # The density the site selector ranks by. Default is
                                    # the trained prior; --density-source mahalanobis
                                    # swaps in the Gaussian's distance on the SAME
                                    # activations, which is the control for whether the
                                    # selection half needs a generative model. Only this
                                    # callback differs between the two cells.
                                    density_fn=density_fn,
                                    # GPS-L's per-position signal (§55): the price of the
                                    # edit, not the state of the residue. `_sf=steer_fn`
                                    # binds THIS alpha's and THIS direction's operator, so
                                    # the rule scores the edit the run would actually make
                                    # — including diffmean_clamp's renormalisation, whose
                                    # omission is what makes §38.5's screen of the same
                                    # quantity not a measurement of this rule. Inert for
                                    # every other selection mode (one extra paired forward
                                    # per round only when PRICE_RULES is in use).
                                    price_fn=lambda a, _sf=steer_fn: fm.paired_loss_delta(
                                        model, scaler, a, _sf(a), n_repeats=args.n_repeats,
                                        device=device, generator=g_dens),
                                    # Step 3B's per-sequence stopping policy; None unless
                                    # --stop-criterion is set, so the fixed-round arm runs
                                    # the identical loop with no extra forward.
                                    stop_fn=stop_fn,
                                    site_fn=_record_sites,
                                    # Signed by direction, exactly as `score_vec` above:
                                    # steer_fn already pushes toward the target, so for
                                    # 'down' the raw Kyte-Doolittle gain is NEGATIVE and an
                                    # unsigned vector would make the rule pick the most
                                    # counterproductive residues in half the cells.
                                    gain_aa=(None if gain_aa_scores is None
                                             else sign * gain_aa_scores),
                                    sel_nu=args.selection_nu,
                                    sel_prescreen=args.mask_prescreen,
                                    sel_lambda=args.selection_lambda,
                                    rank_fn=_record_ranks,
                                    degen_fn=_record_degen,
                                    kfin_fn=_record_kfin,
                                    corr_selection=args.correct_selection,
                                    # §63/§63.1 ran five cells BEFORE this line existed.
                                    # `--steer-scope` was parsed (:2710), validated
                                    # (:2783-2798) and recorded in log_summary (:3031), but
                                    # never reached here, so the default "masked" applied
                                    # and the `all`/`probe` branch at :1040-1160 was dead
                                    # code. All five cells came out byte-identical to the
                                    # plain masked cell and to each other -- a flag that
                                    # named the run dir, asserted itself in summary.json,
                                    # and changed nothing. Same failure shape as §64.
                                    steer_scope=args.steer_scope,
                                    n_correct=args.n_correct)

                            if args.n_candidates > 1:
                                cand_scorer = make_sequence_scorer(
                                    args.candidate_select_by, model=model, scaler=scaler,
                                    maha=maha, extractor=extractor, device=device,
                                    n_repeats=args.n_repeats, generator=g_dev)
                                seq, candidates = select_best_candidate(
                                    generate_once, args.n_candidates, cand_scorer)
                                cand_scores = [s for _, s in candidates]
                                # the losers' scores, not just the winner's: a best-of-N whose
                                # candidates all score alike is a no-op that looks identical to
                                # a working method if only the winner is written down
                                cand_cols = {
                                    "n_candidates": args.n_candidates,
                                    "candidate_select_by": args.candidate_select_by,
                                    "candidate_score_best": max(cand_scores),
                                    "candidate_score_mean": float(np.mean(cand_scores)),
                                    "candidate_score_sd": float(np.std(cand_scores, ddof=1))
                                                          if len(cand_scores) > 1 else 0.0}
                                if cand_writer is not None:
                                    for ci, (cseq, cscore) in enumerate(candidates):
                                        cand_writer.writerow({
                                            "sample_id": sample_id, "alpha": alpha,
                                            "corrected": corrected, "candidate": ci,
                                            "select_by": args.candidate_select_by,
                                            "score": cscore, "chosen": cseq == seq,
                                            "sequence": cseq})
                                    cand_file.flush()
                            else:
                                seq = generate_once()
                                cand_cols = {}

                            # Step 3B bookkeeping. `_stopped_at` stays None when the
                            # criterion never fired, which means the sequence ran the full
                            # ceiling -- recorded as n_rounds so the mean stop round is
                            # computed over what actually happened, with
                            # n_rounds_requested alongside to show the ceiling was hit.
                            # Where the budget went. `sites_edits` is the total number of
                            # position-edits (rounds x k, after any early stop),
                            # `sites_unique` how many DISTINCT residues those touched, and
                            # `sites_coverage` that as a fraction of the protein. For
                            # uniform random at 30x10% the ratio is ~1/3 by the coupon
                            # collector; a ranking selector that locks onto one patch
                            # drives it to k/L with no other number moving.
                            site_cols = {
                                "sites_edits": len(_sites),
                                "sites_unique": len(set(_sites)),
                                "sites_coverage": (len(set(_sites)) / length) if length else "",
                            } if _sites else {}
                            # The composite's self-diagnostic: 1.0 means it picked the most
                            # opposed / least typical residues, 0.5 the middle of the pool.
                            # Both near 0.5 is the failure mode anti-correlated scores make
                            # likely -- a compromise that is extreme on neither axis.
                            if _ranks:
                                site_cols["sel_rank_property"] = sum(
                                    r[0] for r in _ranks) / len(_ranks)
                                site_cols["sel_rank_density"] = sum(
                                    r[1] for r in _ranks) / len(_ranks)
                            # Written for every gain-family row, zero included: "0 of 8
                            # rounds fell back" and "this column is empty because the rule
                            # does not have it" must not look the same.
                            # GPS-L is in this list too (§55.3): its price is structurally
                            # zero at alpha=0, which is the condition that makes the column
                            # load-bearing rather than decorative. Gating it on GAIN_RULES
                            # alone silently dropped it for the first GPS-L cell (48195414),
                            # so the fallback happened and could not be verified from the
                            # CSV — the exact failure the comment above describes.
                            if args.mask_selection in GAIN_RULES | PRICE_RULES:
                                site_cols["sel_degenerate_rounds"] = len(_degen)
                            # §83: written for every intersection row, so "the parents
                            # agreed on this protein" and "this column does not apply to
                            # this rule" cannot look the same. Mean AND max, because one
                            # contradicting round is what makes a cell's selected pair
                            # near-arbitrary and a mean over R rounds hides it.
                            if _kfin:
                                site_cols["sel_k_final_mean"] = sum(_kfin) / len(_kfin)
                                site_cols["sel_k_final_max"] = max(_kfin)

                            stop_cols = {}
                            if args.stop_criterion != "none":
                                realized = (_stopped_at[0] if _stopped_at[0] is not None
                                            else args.n_rounds)
                                stop_rounds_realized[_skey] = int(realized)
                                stop_cols = {"stop_criterion": args.stop_criterion,
                                             "stop_round": int(realized),
                                             "n_rounds_requested": args.n_rounds}

                            pppl = pseudo_perplexity(steerer, seq, device, batch_size=args.pppl_batch_size)
                            acts_final = torch.from_numpy(extractor.extract_single(seq)).float()
                            dloss = float(diffusion_loss(model, scaler, acts_final, n_repeats=args.n_repeats,
                                                         device=device, generator=g_dev).mean())

                            if is_a:
                                feat_act_mean, feat_act_max = target_signal(method, acts_final, device,
                                                                            sae=sae, feat_idxs=feat_idxs)
                                peak_pos = target_peak_position(method, acts_final, device, sae=sae,
                                                                feat_idxs=feat_idxs)
                                peak_residue = seq[peak_pos] if 0 <= peak_pos < len(seq) else None
                                plddt, ptm = fold_confidence(seq, device) if args.fold else (None, None)
                                if args.concept_detector == "motif":
                                    # PROSITE PS00028 is the primary detector (best-validated on real
                                    # Swiss-Prot ground truth, see C2H2_RE_PROSITE's docstring above);
                                    # C2H2_RE (strict) is kept alongside for continuity with earlier
                                    # results, C2H2_RE_LOOSE for continuity only (not safe on its
                                    # own). Zinc-finger only -- this regex has no meaning for any
                                    # other concept (see --concept-detector's help).
                                    concept_count = c2h2_concept_score(seq, C2H2_RE_PROSITE)
                                    concept_count_strict = c2h2_concept_score(seq)
                                    concept_count_loose = c2h2_concept_score(seq, C2H2_RE_LOOSE)
                                    motif_hit = concept_count > 0
                                else:
                                    # Generalizes to any concept: re-embed the FINISHED discrete
                                    # sequence through ESM+SAE fresh (feat_act_max, above -- this is
                                    # NOT the clamped internal activation used during generation) and
                                    # apply the same per-residue F1-calibrated sign/threshold
                                    # compare_feature_methods.py validated against real Swiss-Prot
                                    # ground truth for this feature/concept.
                                    signed_val = args.concept_sign * feat_act_max
                                    motif_hit = signed_val >= args.concept_threshold
                                    concept_count = float(motif_hit)
                                    concept_count_strict = concept_count_loose = concept_count
                                row = {"sample_id": sample_id, "alpha": alpha, "corrected": corrected,
                                      "length": length, "concept_detector": args.concept_detector,
                                      "motif_hit": motif_hit,
                                      "concept_count": concept_count, "concept_count_strict": concept_count_strict,
                                      "concept_count_loose": concept_count_loose,
                                      "naturalness_score": pppl, "diffusion_loss": dloss,
                                      "max_homopolymer_run": max_homopolymer_run(seq),
                                      "unique_aa_count": len(set(seq)),
                                      "composition_distance": composition_distance(seq),
                                      "target_feature_activation_mean": feat_act_mean,
                                      "target_feature_activation_max": feat_act_max,
                                      "target_feature_peak_residue": peak_residue,
                                      "plddt": plddt, "ptm": ptm, "sequence": seq}
                                concept_score = float(motif_hit)
                                log_line = (f"[exp-a] alpha={alpha} corrected={corrected} sample={i} "
                                           f"detector={args.concept_detector} motif_hit={motif_hit} "
                                           f"count(prosite/strict/loose)="
                                           f"{concept_count}/{concept_count_strict}/{concept_count_loose} "
                                           f"pppl={pppl:.2f} dloss={dloss:.4f} plddt={plddt} ptm={ptm}")
                            else:
                                prop_final = prop.score(seq)
                                delta_prop = prop_final - init_score
                                plddt, ptm = fold_confidence(seq, device) if args.fold else (None, None)
                                proj_mean, proj_max = target_signal(method, acts_final, device, v=diffmean_vec)
                                row = {"sample_id": sample_id, "init_sequence_id": init_sequence_id,
                                      "alpha": alpha, "corrected": corrected, "length": length,
                                      "property": args.property, "prop_init": init_score,
                                      "prop_final": prop_final, "delta_prop": delta_prop,
                                      **property_columns(init_seq, seq),
                                      "naturalness_score": pppl,
                                      "diffusion_loss": dloss, "max_homopolymer_run": max_homopolymer_run(seq),
                                      "unique_aa_count": len(set(seq)),
                                      "composition_distance": composition_distance(seq),
                                      "target_projection_mean": proj_mean, "target_projection_max": proj_max,
                                      "plddt": plddt, "ptm": ptm, "direction": direction,
                                      **maha_columns(maha, acts_final, tau_filter),
                                      **cand_cols,
                                      **site_cols,
                                      **stop_cols,
                                      "sequence": seq}
                                concept_score = delta_prop
                                fold_str = (f" plddt={plddt:.1f} ptm={ptm:.3f}"
                                            if plddt is not None and ptm is not None else "")
                                log_line = (f"[exp-b] dir={direction} alpha={alpha} corrected={corrected} "
                                           f"init_id={init_sequence_id} {args.property} "
                                           f"{init_score:{prop.fmt}}->{prop_final:{prop.fmt}} "
                                           f"(d={delta_prop:{prop.fmt}}) pppl={pppl:.2f} "
                                           f"dloss={dloss:.4f}{fold_str}")

                            w.writerow(row)
                            fcsv.flush()
                            rows_for_analysis.append({**row, "concept_score": concept_score,
                                                      "naturalness_score": pppl,
                                                      "diffusion_loss": dloss,
                                                      "direction": direction})
                            sample_id += 1
                            print(log_line, flush=True)

        if diag_file is not None:
            diag_file.close()
            print(f"[steering] wrote {diag_path}")
        if roundlog_file is not None:
            roundlog_file.close()
        if roundseq_file is not None:
            roundseq_file.close()
            print(f"[steering] wrote {roundlog_path}")
        if roundsel_file is not None:
            roundsel_file.close()
            print(f"[steering] wrote {roundsel_path}")
        if cand_file is not None:
            cand_file.close()
            print(f"[steering] wrote {cand_path}")
        if stoptrace_file is not None:
            stoptrace_file.close()
            print(f"[steering] wrote {stoptrace_path}")
        if stop_rounds_realized:
            # The adaptive arm's realized stop rounds, which
            # scripts/build_stop_round_control.py permutes into the matched control. The
            # per-cell means go in the same file so the control can be checked against
            # them without recomputing, and so a run whose criterion never fired (every
            # stop round == the ceiling) is obvious at a glance.
            sr_path = out_dir / "stop_rounds.json"
            rounds = list(stop_rounds_realized.values())
            per_cell: Dict[str, List[int]] = {}
            for k, v in stop_rounds_realized.items():
                per_cell.setdefault("|".join(k.split("|")[:3]), []).append(v)
            with open(sr_path, "w") as fh:
                json.dump({
                    "stop_criterion": args.stop_criterion,
                    "stop_patience": args.stop_patience,
                    # provenance: the criterion's resolution. At 4 repeats ~27% of the
                    # variance it compares is sampling noise, so a stop-round
                    # distribution is not interpretable without this number.
                    "stop_n_repeats": args.stop_n_repeats or args.n_repeats,
                    "n_rounds_requested": args.n_rounds,
                    "mean_stop_round": float(np.mean(rounds)),
                    "n_hit_ceiling": int(sum(r >= args.n_rounds for r in rounds)),
                    "per_cell_mean": {k: float(np.mean(v)) for k, v in per_cell.items()},
                    "stop_rounds": stop_rounds_realized,
                }, fh, indent=2)
            print(f"[steering] wrote {sr_path}  mean stop round "
                  f"{np.mean(rounds):.2f} / {args.n_rounds}, "
                  f"{sum(r >= args.n_rounds for r in rounds)}/{len(rounds)} hit the ceiling")

        if maha is not None and tau_filter is not None:
            # The pass RATE is the result; dropping is opt-in and warned about, because the
            # arms survive any filter at different rates (CLAUDE.md finding 4).
            passed = [r for r in rows_for_analysis
                      if r.get("mahalanobis_pass") is not False]
            rate = len(passed) / max(len(rows_for_analysis), 1)
            print(f"[steering] mahalanobis filter tau={tau_filter:.3f}: "
                  f"{len(passed)}/{len(rows_for_analysis)} pass ({rate:.1%})")
            run.log_summary(mahalanobis_tau_filter=float(tau_filter),
                            mahalanobis_pass_rate=rate,
                            mahalanobis_rejected=bool(args.mahalanobis_reject))
            if args.mahalanobis_reject:
                print("[steering] WARNING: --mahalanobis-reject is DROPPING the failures. "
                      "Comparing arms after this is survivor-biased — the arms do not fail "
                      "at the same rate. Report the pass rate as an outcome instead.")
                rows_for_analysis = passed

        n_before_filter = len(rows_for_analysis)
        degenerate_rows = [r for r in rows_for_analysis if is_degenerate_sequence(r)]
        rows_for_analysis = [r for r in rows_for_analysis if not is_degenerate_sequence(r)]
        if degenerate_rows:
            print(f"[steering] excluded {len(degenerate_rows)}/{n_before_filter} degenerate sequences "
                  "(see is_degenerate_sequence) from Part 3 analysis — still present in "
                  f"{csv_path.name} for inspection.")
            run.log_summary(n_degenerate_excluded=len(degenerate_rows))

        if is_a:
            naive_steered = [r for r in rows_for_analysis if not r["corrected"] and r["alpha"] != neutral_alpha]
            pareto_exp_a(rows_for_analysis, out_dir, run, alphas, neutral_alpha)
            regimes = three_regime_breakdown(rows_for_analysis, naive_steered)
            anchor_rows = [r for r in rows_for_analysis if r["alpha"] == neutral_alpha and not r["corrected"]]
            if anchor_rows:
                anchor_hits = sum(1 for r in anchor_rows if r["concept_score"] > 0)
                print(f"[exp-a] unsteered anchor (no steering): {anchor_hits}/{len(anchor_rows)} strict "
                      "concept hits — the C2H2 regex's own false-positive rate on this model's "
                      "unsteered generation distribution.")
        else:
            # Pooling the directions would average a rising trajectory against a falling one
            # and cancel the effect, so every per-alpha statistic is computed WITHIN a
            # direction; `divergence_by_alpha` is what combines them.
            dirs_present = sorted({r.get("direction", "up") for r in rows_for_analysis},
                                  key=lambda d: 0 if d == "up" else 1)
            attrib_by_dir, comp_by_dir, w_by_dir, regimes_by_dir = {}, {}, {}, {}
            for d in dirs_present:
                sub = [r for r in rows_for_analysis if r.get("direction", "up") == d]
                tag = f"[exp-b/{d}]"
                pareto_exp_b(sub, out_dir, run, suffix="" if d == "up" else f"_{d}")
                regimes_by_dir[d] = three_regime_breakdown(
                    sub, [r for r in sub if not r["corrected"]])
                w_by_dir[d] = paired_wilcoxon_by_alpha(sub, alphas)
                attrib_by_dir[d] = steering_attributable_by_alpha(sub, alphas, neutral_alpha)
                comp_by_dir[d] = composition_by_alpha(sub, alphas)

                for a, st in w_by_dir[d].items():
                    print(f"{tag} paired Wilcoxon alpha={a}: n={st['n_pairs']} "
                          f"mean_delta={st['mean_delta']:+.4f} p={st['wilcoxon_p']:.4f}")
                # The alpha=0 arms are the drift read-out, and with both directions present
                # they also identify its mechanism: a fixed hydrophobic bias stays positive
                # from HIGH-GRAVY starts, whereas mean-reversion toward typical composition
                # flips sign there.
                base_rows = [r for r in sub if r["alpha"] == neutral_alpha]
                for corrected, name in ((False, "naive"), (True, "corrected")):
                    v = [r["concept_score"] for r in base_rows if r["corrected"] == corrected]
                    if v:
                        print(f"{tag} baseline drift (alpha={neutral_alpha}, NO steering) "
                              f"{name}: mean_delta={np.mean(v):+.4f} (n={len(v)})")
                for a, st in attrib_by_dir[d].items():
                    parts = []
                    for name in ("naive", "corrected", "gap"):
                        if name in st:
                            pv = st[name]["wilcoxon_p"]
                            parts.append(f"{name}={st[name]['mean']:+.4f}"
                                         f"(n={st[name]['n']},p="
                                         f"{'n/a' if pv is None else f'{pv:.4f}'})")
                    print(f"{tag} steering-attributable alpha={a}: " + "  ".join(parts))
                for a, st in comp_by_dir[d].items():
                    print(f"{tag} composition distance alpha={a}: "
                          + "  ".join(f"{k}={v:.2f}pp" for k, v in st.items()))

            # single-direction runs keep the flat (unkeyed) schema so older readers still work
            if len(dirs_present) == 1:
                d = dirs_present[0]
                run.log_summary(paired_wilcoxon=w_by_dir[d],
                                steering_attributable=attrib_by_dir[d],
                                composition_distance=comp_by_dir[d])
                regimes = regimes_by_dir[d]
            else:
                run.log_summary(paired_wilcoxon_by_direction=w_by_dir,
                                steering_attributable_by_direction=attrib_by_dir,
                                composition_distance_by_direction=comp_by_dir)
                regimes = regimes_by_dir

            diverg = divergence_by_alpha(rows_for_analysis, alphas, neutral_alpha)
            if diverg:
                run.log_summary(divergence=diverg)
                for a, st in diverg.items():
                    for arm in ("naive", "corrected"):
                        if arm not in st:
                            continue
                        bits = []
                        for flavour in ("raw", "attributable"):
                            if flavour in st[arm]:
                                c = st[arm][flavour]
                                bits.append(f"{flavour}: up={c['up']:+.4f} down={c['down']:+.4f} "
                                            f"diverg={c['divergence']:+.4f} "
                                            f"(n={c['n_up']}/{c['n_down']})")
                        print(f"[exp-b] divergence alpha={a} {arm}: " + "  |  ".join(bits))
            elif len(dirs_present) > 1:
                print("[exp-b] WARNING: both directions present but divergence could not be "
                      "computed (no shared alphas with usable rows).")
        # structural naturalness axis (only populated when --fold ran); split per direction
        # for the same reason the per-alpha stats are — the two trajectories aren't comparable
        # pooled.
        fold_dirs = sorted({r.get("direction", "up") for r in rows_for_analysis},
                           key=lambda d: 0 if d == "up" else 1)
        folds = {d: fold_by_alpha([r for r in rows_for_analysis
                                   if r.get("direction", "up") == d], alphas)
                 for d in fold_dirs}
        folds = {d: v for d, v in folds.items() if v}
        if folds:
            run.log_summary(fold_confidence=(folds[fold_dirs[0]] if len(folds) == 1 else folds))
            for d, per_alpha in folds.items():
                for a, st in per_alpha.items():
                    print(f"[exp-{args.experiment.lower()}/{d}] fold alpha={a}: "
                          + "  ".join(f"{k}={v:.3f}" for k, v in st.items()
                                      if not k.endswith("_n")))
        run.log_summary(three_regime=regimes)
        print(f"[steering] wrote {csv_path}")

    print(f"[steering] done. outputs under {out_dir}")


if __name__ == "__main__":
    main()
