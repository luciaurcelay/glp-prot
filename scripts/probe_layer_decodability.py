#!/usr/bin/env python
"""Where does each steerable property become linearly decodable, layer by layer?

**A diagnostic, not an experiment.** No GLP, no steering, no training of anything but
sklearn logistic regressions on CPU. It answers one question: Huang et al. (ICML 2025)
§3.3 do NOT fix the layer at which they score residues -- they train a per-layer linear
classifier on the positive/negative protein sets and use the layer with the highest
validation accuracy, per property and per model (their released code scores at layers 2-3
for thermostability and 28-29 for solubility on ESM3). We hook ONE fixed layer per host:
layer 4 of ESM-2-8M (6 blocks) and layer 18 of ESM-2-650M (33 blocks), chosen because a
released InterPLM SAE existed there, not for depth or decodability. This script measures
how far those layers sit from the probe peak that the published method would have picked.

Why it matters beyond wording: `off_manifold` site selection wins at 8M and inverts at
650M (steering_history.md §56, §57.1a, §63.2), and the two hosts are hooked at different
RELATIVE depths (4/6 = 0.67 against 18/33 = 0.55). Differing relative depth is a live
non-size explanation for that inversion, and it is cheap to price.

The probe matches the steering vector's own definition of the quantity (Eq. 2, as
implemented by `build_property_contrast.whole_seq_mean_acts`): the **mean activation over
amino-acid positions**, cls/eos dropped. So "decodable at layer L" here means decodable
from the same statistic the steering vector is a difference of -- not from some other
pooling that would not bear on the vector at all.

## The P/N sets, and why this script re-derives them

`<property>_contrast.json` stores the vector, summary stats and the 80 HELD-OUT starting
sequences -- it does NOT store the 100+100 held-IN sequences the vector was built from.
They are reproducible, because `assemble_pool` -> `build_contrast` is seeded end to end,
but reproducing them means re-running the reservoir sample over the whole ~8.8 GB gzipped
UniRef50 (one streaming pass, no download).

That re-derivation is **gated on an exact check that costs no forward passes**: the JSON
*does* store the held-out sequences, and they come out of the same draw as the held-in
ones, so if the re-derived held-out sets match the stored ones string-for-string then the
pool and the split reproduced exactly and the held-in sets are the right ones. If the
check fails the script refuses to write a `heldin` row for that property rather than
probing a lookalike set (the §53.3 rule: an identity check that cannot bind is worse than
none).

Two probe sets are therefore reported, and the `probe_set` column says which:

  * `heldin`  -- the 100+100 that built the vector. The spec'd set; needs the UniRef50
                 pass; gated as above.
  * `heldout` -- the 40+40 held-out starts, read straight from the JSON. Free, always
                 available, and an honest out-of-sample replication for the vector (these
                 sequences were excluded from it by construction). Smaller n, so noisier.

Agreement between the two is the thing to read; `--probe-sets heldout` skips the UniRef50
pass entirely and still answers the question, with wider error bars.

## The composition control, which turned out to be the headline

Huang et al.'s criterion was written for thermostability and solubility, which are not
closed-form functions of amino-acid composition. All three of OUR properties are (GRAVY
exactly, charge up to two terminal terms, instability as a dipeptide sum), and ESM-2 uses
rotary position embeddings, so `hidden_states[0]` is a pure per-token embedding lookup
whose mean over positions is an exact linear image of the 20-dim composition vector --
measured here at R^2 = 1.0000. A probe at layer 0 therefore hits ~1.0 by algebra, and
"the peak layer" is layer 0 for every property unless the control is in front of you.

So every row carries `comp_probe_*` (a probe on composition alone) and `comp_r2` (how much
of that layer's means is still a linear function of composition). Read any accuracy against
`comp_probe_*`, never against chance: a peak that does not beat it is composition, not
representation. `comp_r2`'s fall with depth is the more informative depth axis here.

Outputs:
  docs/data/layer_probe_accuracy.csv
      host, property, layer, relative_depth, val_acc, n_train, n_val, probe_set, cv_acc,
      is_hooked_layer, n_layers, comp_probe_val_acc, comp_probe_cv_acc, comp_r2
  docs/figures/layer_probe_accuracy.png
      x = relative depth, one line per property, one panel per host, hooked layer marked.

`val_acc` is the spec'd statistic: one fixed stratified split, identical across layers so
the comparison is within-sequence-set. It is also coarse -- n_val=60 on `heldin` resolves
accuracy to 1.7pp -- so `cv_acc` (5-fold stratified CV over all of P+N, free on CPU) is
reported beside it and is the more stable basis for naming a peak layer. The summary
prints both and flags where they disagree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval.steering_properties import CANONICAL_AA, PROPERTY_KEYS

#: (label, HF model id, the layer this project hooks). The hooked layers are
#: cfg.data.layer in configs/esm8m_1b_stream_d24_steer.yaml and
#: configs/esm650m_1b_stream_d24_steer.yaml -- the steering configs, i.e. the layer every
#: steering cell on this branch actually ran at.
HOSTS: Dict[str, Tuple[str, int]] = {
    "ESM-2-8M": ("facebook/esm2_t6_8M_UR50D", 4),
    "ESM-2-650M": ("facebook/esm2_t33_650M_UR50D", 18),
}

#: Default contrast JSONs -- the same paths submit_huang_regime.sh defaults to, so this
#: probes the sets the measured steering cells actually used.
DEFAULT_CONTRASTS = {
    "gravy": "steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json",
    "charge": "steering_crg/steering_diffmean_charge/charge_contrast.json",
    "instability": "steering_crg/steering_diffmean_instability/instability_contrast.json",
}


# --------------------------------------------------------------------------- P/N sets

def heldout_pn(contrast: dict) -> Tuple[List[str], List[str]]:
    """The stored held-out starts as a P/N pair: high-score vs low-score.

    `heldout_high` is the top quartile (the 'down' direction's starts) and `heldout` is the
    bottom quartile (the 'up' direction's). They are drawn from opposite quartiles of the
    same pool, so they are a clean binary contrast on the property -- the same contrast the
    vector encodes, on sequences the vector never saw.
    """
    pos = [e["sequence"] for e in contrast.get("heldout_high", [])]
    neg = [e["sequence"] for e in contrast.get("heldout", [])]
    return pos, neg


def heldin_pn(contrast: dict, prop_key: str, n_raw_seqs: int,
              pool_cache: Dict[Tuple, list]) -> Tuple[List[str], List[str]]:
    """Re-derive the 100+100 that built the vector, gated on an exact identity check.

    Raises RuntimeError if the re-derived held-out sets do not match the JSON's stored
    ones string-for-string. That check binds only because the held-out and held-in sets
    come out of a single seeded draw (`build_contrast` splits one `rng.choice` result by
    position), so reproducing one proves the other.
    """
    # Bare import, matching run_steering.py:2949 -- `python scripts/x.py` puts scripts/ on
    # sys.path[0], and build_property_contrast's own `import _bootstrap` needs it there.
    from build_property_contrast import assemble_pool, build_contrast

    min_len = int(contrast["min_len"])
    max_len = int(contrast["max_len"])
    seed = int(contrast["seed"])
    n_per_set = int(contrast["n_high"])
    n_heldout = int(contrast["n_heldout"])
    n_heldout_high = int(contrast["n_heldout_high"])
    # Absent in the pre-generalization gravy schema; False is what that builder did.
    match_length = bool(contrast.get("match_length") or False)

    key = (n_raw_seqs, min_len, max_len, seed)
    if key not in pool_cache:
        print(f"[probe] streaming UniRef50 for the pool {key} "
              "(one reservoir pass over ~8.8 GB gz -- minutes, no download)")
        pool_cache[key] = assemble_pool(
            n_raw_seqs, min_len, max_len, seed,
            needed=n_per_set + max(n_heldout, n_heldout_high), tag="probe/pool")
    pool = pool_cache[key]

    if contrast.get("pool_size") is not None and len(pool) != int(contrast["pool_size"]):
        raise RuntimeError(
            f"[{prop_key}] re-derived pool has {len(pool)} sequences, the contrast JSON "
            f"records {contrast['pool_size']}. The draw cannot reproduce from a different "
            "pool -- --n-raw-seqs is not recorded in the JSON, so try another value.")

    sets = build_contrast(pool, prop_key, n_per_set, n_heldout, seed,
                          n_heldout_high=n_heldout_high, match_length=match_length)

    for name, derived, stored in (
            ("heldout", sets["heldout"], contrast.get("heldout", [])),
            ("heldout_high", sets["heldout_high"], contrast.get("heldout_high", []))):
        got = [s for s, _ in derived]
        want = [e["sequence"] for e in stored]
        if got != want:
            n_match = sum(a == b for a, b in zip(got, want))
            raise RuntimeError(
                f"[{prop_key}] identity check FAILED on '{name}': re-derived draw does not "
                f"reproduce the stored held-out sequences ({n_match}/{len(want)} positions "
                "match). The held-IN sets therefore cannot be trusted either; refusing to "
                "probe a lookalike set. Rerun with --probe-sets heldout, or find the "
                "--n-raw-seqs this contrast was built with.")

    print(f"[probe] {prop_key}: held-in sets re-derived and identity-checked against "
          f"{len(sets['heldout']) + len(sets['heldout_high'])} stored held-out sequences")
    return [s for s, _ in sets["high"]], [s for s, _ in sets["low_in"]]


# ------------------------------------------------------------------- representations

def layer_means(model_name: str, sequences: Sequence[str], layers: Sequence[int],
                batch_size: int, device: Optional[str],
                parity_layer: Optional[int] = None) -> Dict[int, np.ndarray]:
    """Whole-sequence mean activation per sequence, at every requested layer -> (n, d).

    Goes through `interplm.embedders.esm.ESM` (guardrail 1: never reimplement extraction).
    One forward pass per batch yields every layer, and the embedder already drops cls/eos
    per sequence -- it returns the batch flattened over sequences in input order with
    `shuffle=False`, so boundaries come back from the preprocessed sequence lengths.

    `parity_layer` asserts the result at that layer equals what `ActivationExtractor`
    (the wrapper the whole pipeline uses) returns for the same sequences, so a reshaping
    bug here cannot pass silently as a decodability result.
    """
    from interplm.embedders import get_embedder

    emb = get_embedder("esm", model_name=model_name, device=device)
    flat = emb.extract_embeddings_multiple_layers(
        list(sequences), list(layers), batch_size=batch_size, shuffle=False)

    # Boundaries: the embedder preprocesses each sequence before tokenizing, so the token
    # count per sequence is len(preprocess_sequence(seq)), not len(seq).
    lens = [len(emb.preprocess_sequence(s)) for s in sequences]
    bounds = np.cumsum([0] + lens)

    out: Dict[int, np.ndarray] = {}
    for layer in layers:
        arr = flat[layer].float().numpy()
        if arr.shape[0] != bounds[-1]:
            raise RuntimeError(
                f"layer {layer}: embedder returned {arr.shape[0]} tokens, the preprocessed "
                f"sequences account for {bounds[-1]}. Refusing to guess the boundaries "
                "(a truncated sequence would silently mix two proteins' residues).")
        out[layer] = np.stack([arr[bounds[i]:bounds[i + 1]].mean(axis=0)
                               for i in range(len(sequences))])

    if parity_layer is not None and parity_layer in out:
        from glp_plm.data.activation_extractor import ActivationExtractor
        ex = ActivationExtractor(model_name, parity_layer, device=device)
        # The tolerance is RELATIVE, and deliberately so. We batch with padding;
        # `extract_single` runs a batch of one, and fp32 reductions do not commute, so the
        # two differ by rounding that grows with depth: 11 of 12 cells agreed to 1e-4
        # absolute and 650M/layer-18 came in at 2.4e-3, which against ||h|| ~ 270 is ~1e-5
        # relative. The failure this check exists to catch -- wrong sequence boundaries,
        # i.e. averaging the wrong protein's residues -- is of order the activation scale
        # ITSELF, so a relative bar still refuses it by three orders of magnitude.
        worst = 0.0
        for i in (0, len(sequences) - 1):
            ref = ex.extract_single(sequences[i]).mean(axis=0)
            got = out[parity_layer][i]
            scale = float(np.abs(ref).mean()) or 1.0
            rel = float(np.abs(ref - got).max()) / scale
            cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got)))
            worst = max(worst, rel)
            if rel > 1e-3 or cos < 1 - 1e-6:
                raise RuntimeError(
                    f"hook parity: layer {parity_layer} sequence {i} disagrees with "
                    f"ActivationExtractor -- max |diff| / mean|ref| = {rel:.2e} "
                    f"(bar 1e-3), cosine = {cos:.9f}. A relative error this large is a "
                    "boundary/reshaping bug, not fp32 batching noise.")
        print(f"[probe] hook parity OK at layer {parity_layer} "
              f"(first and last sequence, worst relative diff {worst:.1e})")
    return out


# ------------------------------------------------------------------------- the probe

def composition_matrix(sequences: Sequence[str]) -> np.ndarray:
    """(n, 20) amino-acid frequency vectors — the control the whole probe needs.

    All three of our properties are closed-form functions of composition: GRAVY is exactly
    a mean of per-residue hydropathies, charge-per-residue is a composition sum plus two
    terminal terms, instability is a dipeptide sum (the only one with an order component).
    ESM-2 uses ROTARY position embeddings, so `hidden_states[0]` is a pure per-token
    embedding lookup and its mean over positions is sum_a freq(a)*e_a — an exact linear
    image of this matrix. A perfect probe at layer 0 is therefore an algebraic identity,
    not a measurement of ESM, and the peak layer must be read against this baseline rather
    than against chance.
    """
    aas = sorted(CANONICAL_AA)
    return np.stack([[s.count(a) / len(s) for a in aas] for s in sequences])


def composition_r2(x: np.ndarray, comp: np.ndarray) -> float:
    """R^2 of this layer's mean activations regressed on composition.

    1.0 means the layer carries nothing beyond composition (as a linear readout sees it);
    the fall with depth is where the representation starts being something else.
    """
    from sklearn.linear_model import LinearRegression
    return float(LinearRegression().fit(comp, x).score(comp, x))


def probe_layer(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray,
                seed: int) -> Tuple[float, float]:
    """(held-out accuracy on the fixed split, 5-fold stratified CV accuracy).

    The scaler is fit on TRAIN ONLY -- fitting it on P+N would leak the class means into
    the features, which at d=1280 and n=200 is enough to lift accuracy on its own. The CV
    arm refits scaler and model inside each fold for the same reason.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def pipe():
        return make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, random_state=seed))

    model = pipe().fit(x[train_idx], y[train_idx])
    val_acc = float(model.score(x[val_idx], y[val_idx]))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_acc = float(cross_val_score(pipe(), x, y, cv=cv, scoring="accuracy").mean())
    return val_acc, cv_acc


def run_host(host: str, model_name: str, hooked: int, pn: Dict[str, Tuple[List[str], List[str]]],
             batch_size: int, device: Optional[str], seed: int, val_frac: float) -> List[dict]:
    """Every (property, probe_set, layer) row for one host."""
    from sklearn.model_selection import train_test_split
    from transformers import AutoConfig

    n_layers = int(AutoConfig.from_pretrained(model_name).num_hidden_layers)
    # hidden_states is (embeddings, block_1, ..., block_n) -- layer 0 is the embedding
    # output, which is the honest left edge of a depth sweep and costs nothing to include.
    layers = list(range(n_layers + 1))
    print(f"[probe] {host}: {n_layers} blocks, probing layers 0..{n_layers}, hooked={hooked}")

    rows: List[dict] = []
    for (prop_key, probe_set), (pos, neg) in pn.items():
        seqs = list(pos) + list(neg)
        y = np.array([1] * len(pos) + [0] * len(neg))
        print(f"[probe] {host} / {prop_key} / {probe_set}: "
              f"{len(pos)} positive + {len(neg)} negative, {len(seqs)} forwards")

        acts = layer_means(model_name, seqs, layers, batch_size, device,
                           parity_layer=hooked)

        # ONE split, reused at every layer, so the layer comparison is within-sequence-set.
        tr, va = train_test_split(np.arange(len(seqs)), test_size=val_frac,
                                  stratify=y, random_state=seed)
        comp = composition_matrix(seqs)
        comp_val, comp_cv = probe_layer(comp, y, tr, va, seed)
        for layer in layers:
            val_acc, cv_acc = probe_layer(acts[layer], y, tr, va, seed)
            rows.append({
                "host": host, "property": prop_key, "layer": layer,
                "relative_depth": layer / n_layers, "val_acc": val_acc,
                "n_train": len(tr), "n_val": len(va), "probe_set": probe_set,
                "cv_acc": cv_acc, "is_hooked_layer": int(layer == hooked),
                "n_layers": n_layers,
                # The control, repeated per row so no reader can pick up val_acc without
                # it. comp_* are host- and layer-independent by construction.
                "comp_probe_val_acc": comp_val, "comp_probe_cv_acc": comp_cv,
                "comp_r2": composition_r2(acts[layer], comp),
            })
        del acts
    return rows


# ----------------------------------------------------------------------------- figure

def plot(rows: List[dict], out_png: Path, probe_set: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [r for r in rows if r["probe_set"] == probe_set]
    if not sel:
        print(f"[probe] no '{probe_set}' rows -- figure not drawn")
        return
    hosts = [h for h in HOSTS if any(r["host"] == h for r in sel)]
    props = [p for p in PROPERTY_KEYS if any(r["property"] == p for r in sel)]
    colors = dict(zip(PROPERTY_KEYS, ["#2b6cb0", "#c05621", "#2f855a"]))

    fig, axes = plt.subplots(2, len(hosts), figsize=(6.2 * len(hosts), 7.2),
                             squeeze=False, sharex="col")
    for ax, host in zip(axes[0], hosts):
        hooked = HOSTS[host][1]
        n_layers = next(r["n_layers"] for r in sel if r["host"] == host)
        for prop in props:
            pr = sorted((r for r in sel if r["host"] == host and r["property"] == prop),
                        key=lambda r: r["layer"])
            if not pr:
                continue
            ax.plot([r["relative_depth"] for r in pr], [r["val_acc"] for r in pr],
                    marker="o", ms=3.5, lw=1.6, color=colors[prop], label=prop)
            peak = max(pr, key=lambda r: r["val_acc"])
            ax.plot(peak["relative_depth"], peak["val_acc"], marker="*", ms=14,
                    color=colors[prop], mec="black", mew=0.6, zorder=5, ls="none")
        ax.axvline(hooked / n_layers, color="black", ls="--", lw=1.2, zorder=1)
        ax.annotate(f"hooked: layer {hooked}/{n_layers}\n(depth {hooked / n_layers:.2f})",
                    xy=(hooked / n_layers, 0.02), xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points", fontsize=8,
                    rotation=90, va="bottom", ha="left")
        # The composition control, as a band per property: a probe on the 20-dim
        # amino-acid frequency vector alone. Layer 0's mean activation is an exact linear
        # image of that vector, so any accuracy at or below this line is composition.
        for prop in props:
            pr = [r for r in sel if r["host"] == host and r["property"] == prop]
            if pr:
                ax.axhline(pr[0]["comp_probe_val_acc"], color=colors[prop], ls="-.",
                           lw=1.0, alpha=0.55)
        ax.axhline(0.5, color="grey", ls=":", lw=1.0)
        ax.set_title(f"{host} ({n_layers} blocks)")
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.25, lw=0.5)

    # Lower row: how much of each layer is still a linear function of composition.
    for ax, host in zip(axes[1], hosts):
        hooked = HOSTS[host][1]
        n_layers = next(r["n_layers"] for r in sel if r["host"] == host)
        for prop in props:
            pr = sorted((r for r in sel if r["host"] == host and r["property"] == prop),
                        key=lambda r: r["layer"])
            if pr:
                ax.plot([r["relative_depth"] for r in pr], [r["comp_r2"] for r in pr],
                        marker="o", ms=3.5, lw=1.6, color=colors[prop], label=prop)
        ax.axvline(hooked / n_layers, color="black", ls="--", lw=1.2, zorder=1)
        ax.set_xlabel("relative depth (layer / n_blocks)")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.5)

    axes[0][0].set_ylabel("linear-probe accuracy (held-out split)")
    axes[1][0].set_ylabel("R² of layer means on AA composition")
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower left")
    # The caption states what is plotted, not what it means (CLAUDE.md).
    fig.suptitle(
        "Linear decodability of each property from whole-sequence mean activations\n"
        f"probe set: {probe_set}  ·  star = peak layer  ·  dashed = hooked layer\n"
        "dash-dot = probe on AA composition alone  ·  lower row = R² of layer means on composition",
        fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    print(f"[probe] wrote {out_png}")


# ------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contrast-root", default=None,
                    help="dir holding the contrast JSONs (default: $GLP_RUNS_ROOT)")
    # The three steerable properties that HAVE a built contrast. PROPERTY_KEYS is wider
    # (it includes thermostability/solubility, §20's proxies), and those have no contrast
    # JSON at these paths.
    ap.add_argument("--properties", default=",".join(DEFAULT_CONTRASTS))
    ap.add_argument("--hosts", default=",".join(HOSTS))
    ap.add_argument("--probe-sets", default="heldin,heldout",
                    help="'heldin' needs one streaming pass over UniRef50; 'heldout' is "
                         "free. Default does both and the summary compares them.")
    ap.add_argument("--n-raw-seqs", type=int, default=20000,
                    help="reservoir size for the pool re-derivation; must match what the "
                         "contrast was built with (the JSON does not record it; 20000 is "
                         "build_property_contrast's default)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--out-csv", default="docs/data/layer_probe_accuracy.csv")
    ap.add_argument("--out-png", default="docs/figures/layer_probe_accuracy.png")
    ap.add_argument("--figure-set", default="heldin",
                    help="which probe_set the figure draws (falls back to the other if absent)")
    args = ap.parse_args()

    import os
    root = Path(args.contrast_root or os.environ.get("GLP_RUNS_ROOT", "runs"))
    props = [p.strip() for p in args.properties.split(",") if p.strip()]
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    want_sets = [s.strip() for s in args.probe_sets.split(",") if s.strip()]
    for h in hosts:
        if h not in HOSTS:
            raise SystemExit(f"unknown host {h!r}; known: {list(HOSTS)}")

    # --- assemble the probe sets once; both hosts probe the SAME sequences -------------
    pn: Dict[Tuple[str, str], Tuple[List[str], List[str]]] = {}
    pool_cache: Dict[Tuple, list] = {}
    failures: List[str] = []
    for prop in props:
        if prop not in DEFAULT_CONTRASTS:
            failures.append(f"{prop}: no contrast path registered (known: "
                            f"{list(DEFAULT_CONTRASTS)})")
            continue
        path = root / DEFAULT_CONTRASTS[prop]
        if not path.exists():
            failures.append(f"{prop}: no contrast JSON at {path}")
            continue
        contrast = json.loads(path.read_text())
        if "heldout" in want_sets:
            pos, neg = heldout_pn(contrast)
            if pos and neg:
                pn[(prop, "heldout")] = (pos, neg)
            else:
                failures.append(f"{prop}/heldout: JSON has no held-out starts")
        if "heldin" in want_sets:
            try:
                pn[(prop, "heldin")] = heldin_pn(contrast, prop, args.n_raw_seqs, pool_cache)
            except Exception as exc:  # noqa: BLE001 -- reported, not swallowed
                failures.append(f"{prop}/heldin: {exc}")
    if not pn:
        raise SystemExit("no probe sets could be assembled:\n  " + "\n  ".join(failures))

    rows: List[dict] = []
    for host in hosts:
        model_name, hooked = HOSTS[host]
        rows += run_host(host, model_name, hooked, pn, args.batch_size, args.device,
                         args.seed, args.val_frac)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["host", "property", "layer", "relative_depth", "val_acc", "n_train", "n_val",
            "probe_set", "cv_acc", "is_hooked_layer", "n_layers",
            "comp_probe_val_acc", "comp_probe_cv_acc", "comp_r2"]
    import csv
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[probe] wrote {out_csv} ({len(rows)} rows)")

    have = {r["probe_set"] for r in rows}
    fig_set = args.figure_set if args.figure_set in have else sorted(have)[0]
    plot(rows, Path(args.out_png), fig_set)

    # --- summary: peak layer per (host, property), and the gap to our hooked layer -----
    print("\n=== peak decodability vs the hooked layer "
          "(val_acc = fixed split; cv = 5-fold, the stabler basis) ===")
    hdr = (f"{'host':<11} {'property':<12} {'set':<8} {'peak':>5} {'depth':>6} "
           f"{'acc':>6} | {'hooked':>6} {'acc':>6} | {'gap':>6} {'cv gap':>7} | "
           f"{'comp':>5} {'R2@hook':>8}")
    print(hdr)
    print("-" * len(hdr))
    for host in hosts:
        for prop in props:
            for pset in sorted(have):
                pr = [r for r in rows if r["host"] == host and r["property"] == prop
                      and r["probe_set"] == pset]
                if not pr:
                    continue
                peak = max(pr, key=lambda r: r["val_acc"])
                peak_cv = max(pr, key=lambda r: r["cv_acc"])
                hook = next(r for r in pr if r["is_hooked_layer"])
                note = "" if peak["layer"] == peak_cv["layer"] else f"  (cv peaks at {peak_cv['layer']})"
                print(f"{host:<11} {prop:<12} {pset:<8} {peak['layer']:>5} "
                      f"{peak['relative_depth']:>6.2f} {peak['val_acc']:>6.3f} | "
                      f"{hook['layer']:>6} {hook['val_acc']:>6.3f} | "
                      f"{peak['val_acc'] - hook['val_acc']:>+6.3f} "
                      f"{peak_cv['cv_acc'] - hook['cv_acc']:>+7.3f} | "
                      f"{hook['comp_probe_val_acc']:>5.3f} {hook['comp_r2']:>8.3f}{note}")
    print("\n'comp' = a probe on the 20-dim AA composition vector alone; 'R2@hook' = how "
          "much of the\nhooked layer's means is still a linear function of composition. "
          "Any peak whose accuracy does\nnot exceed 'comp' is composition, not "
          "representation — and layer 0 is composition by algebra\n(ESM-2's rotary "
          "embeddings make hidden_states[0] a pure token lookup, so its mean over\n"
          "positions is an exact linear image of that vector).")
    if failures:
        print("\n=== probe sets NOT built ===")
        for f in failures:
            print(f"  {f}")


if __name__ == "__main__":
    main()
