"""The *published* DeepSol1 predictor, re-executed from its deposited weights.

Khurana et al. deposited their trained models, not just their data
(doi:10.5281/zenodo.1162886, `results/models/deepsol{1,2,3}`). Only **deepsol1** is
usable here: deepsol2 and deepsol3 take 57 "biological" features that come from a SCRATCH
secondary-structure/solvent-accessibility installation we do not have, while deepsol1 is
sequence-only.

Why bother, when `property_oracles.py` can train a fresh head: the retrain is *a* oracle,
this is *the* oracle the solubility literature reports. Having both separates "our head is
weak" from "the task is hard", and it is the only way to check our DeepSol numbers against
a published 0.771 without reimplementing their training.

The weights are Keras 2.0.4 / **Theano**, which no currently installable stack loads. We
therefore rebuild the graph in PyTorch from the architecture stored in the HDF5's own
`model_config` and copy the weights across. The architecture is small and fully specified
there: Embedding(23, 64) -> SpatialDropout1D -> 14 parallel Conv1D(valid, relu) with
kernels 2..15 (filters 64 x7 then 128 x7) -> GlobalMaxPool1D each -> concat(1344) ->
Dense(64, linear) -> Dropout -> ReLU -> Dense(2, sigmoid).

**Two things could silently produce a wrong-but-plausible predictor, so both are resolved
by measurement, not by assumption** (`verify()` / `scripts/run_published_deepsol.py`):

1. *Kernel flip.* Theano's conv is a true convolution (flipped kernel) where
   PyTorch's is a cross-correlation. Which convention Keras 2.0.4's Theano backend
   serialized is exactly the kind of detail that is wrong half the time, so we evaluate
   both and keep whichever reproduces the published accuracy.
2. *Token encoding.* Their integer encoding is not a fixed table: `preprocess_dsol1.py`
   fits a char-level Keras `Tokenizer` on `train_src`, which orders the vocabulary by
   DESCENDING FREQUENCY, then adds `index_from=3`.

Both choices are selected on the VALIDATION split and only then reported on test, so the
test figure is never the thing being tuned.

And one quirk of their pipeline that must be replicated rather than fixed, because the
deposited weights were trained with it: after `index_from=3` the amino-acid indices run
4..23, but `nb_words` is computed as the maximum index (23) and every token with
`w >= nb_words` is then overwritten with `oov_char=2`. So **the single rarest amino acid in
the training set is folded into the OOV token** and index 3 is never used -- which is why
the embedding has 23 rows rather than 24. Encoding without this step shifts nothing
visibly but feeds the model a token it never saw at that position.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Their fixed preprocessing constants (`scripts/preprocess_dsol1.py` argparse defaults).
PAD_IDX = 0
START_CHAR = 1
OOV_CHAR = 2
INDEX_FROM = 3
MAXLEN = 1200

#: Accuracy the DeepSol paper reports for the sequence-only model on this test split.
#: `verify()` compares against it; a port landing far from it is a broken port.
PUBLISHED_ACCURACY = 0.771


def deepsol_dir(root=None) -> Path:
    from glp_plm.eval.property_benchmarks import deepsol_dir as _d

    return _d(root)


def model_path(root=None, which: str = "deepsol1") -> Path:
    """Path to a deposited Keras model file inside the extracted archive."""
    data_dir = deepsol_dir(root)
    return data_dir.parent / "results" / "models" / which


# --------------------------------------------------------------------------- #
#  Encoding
# --------------------------------------------------------------------------- #
def build_vocab(train_src: Path, lower: bool = False) -> Dict[str, int]:
    """Reproduce the char-level Keras `Tokenizer` vocabulary fit on `train_src`.

    Keras's `Tokenizer.fit_on_texts` counts characters (char_level=True) and assigns
    `word_index` 1..N in order of DESCENDING count. Python's `sorted` is stable, so ties
    keep the order the counter first saw them in, which for `collections.Counter` is first
    appearance in the corpus -- the same tie-break Keras gets, since it builds its counts
    the same way.

    Returns {character: tokenizer index (1-based)}. `encode` applies `index_from` and the
    OOV fold on top; this function deliberately stops at the raw tokenizer index so the
    frequency ordering can be inspected and compared on its own.
    """
    counts: Counter = Counter()
    with Path(train_src).open() as fh:
        for line in fh:
            s = line.strip()
            if lower:
                s = s.lower()
            counts.update(s)
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return {ch: i + 1 for i, (ch, _) in enumerate(ranked)}


def encode(sequences: Sequence[str], vocab: Dict[str, int], *, maxlen: int = MAXLEN,
           nb_words: Optional[int] = None) -> np.ndarray:
    """Sequences -> (n, maxlen) int array, exactly as their pipeline produced it.

    Steps, in their order: tokenizer index; `+ index_from`; prepend `start_char`; fold
    every index `>= nb_words` (and anything unknown) to `oov_char`; pre-pad / pre-truncate
    to `maxlen` with 0. `nb_words` defaults to their own `max(max(x))`, i.e. the largest
    index any training sequence produced, which is what triggers the rarest-residue fold
    documented in this module's docstring.
    """
    if nb_words is None:
        nb_words = max(vocab.values()) + INDEX_FROM
    out = np.zeros((len(sequences), maxlen), dtype=np.int64)
    for row, raw in enumerate(sequences):
        seq = raw.strip()
        idxs = [START_CHAR]
        for ch in seq:
            w = vocab.get(ch)
            w = OOV_CHAR if w is None else w + INDEX_FROM
            idxs.append(OOV_CHAR if w >= nb_words else w)
        if len(idxs) > maxlen:          # truncating='pre': keep the TAIL
            idxs = idxs[-maxlen:]
        out[row, maxlen - len(idxs):] = idxs   # padding='pre'
    return out


# --------------------------------------------------------------------------- #
#  The model
# --------------------------------------------------------------------------- #
class DeepSol1:
    """DeepSol1 rebuilt in PyTorch from the deposited HDF5.

    `flip_kernels` selects the Theano-vs-PyTorch convolution convention; use
    `DeepSol1.load_best_on_validation` (or `scripts/run_published_deepsol.py`) rather than
    guessing it.
    """

    def __init__(self, weights: Dict[str, np.ndarray], order: List[str],
                 flip_kernels: bool, device: str = "cpu"):
        import torch

        self.device = device
        self.flip_kernels = flip_kernels
        self.order = order
        self._t = torch
        self.emb = torch.from_numpy(weights["embedding"]).float().to(device)
        self.convs: List[Tuple] = []
        for name in order:
            k = weights[f"{name}/kernel"]           # (kernel, in_ch, out_ch) Keras layout
            b = weights[f"{name}/bias"]
            w = np.transpose(k, (2, 1, 0))          # -> (out_ch, in_ch, kernel) for torch
            if flip_kernels:
                w = w[:, :, ::-1].copy()
            self.convs.append((torch.from_numpy(w).float().to(device),
                               torch.from_numpy(b).float().to(device)))
        self.w1 = torch.from_numpy(weights["dense_1/kernel"]).float().to(device)
        self.b1 = torch.from_numpy(weights["dense_1/bias"]).float().to(device)
        self.w2 = torch.from_numpy(weights["dense_2/kernel"]).float().to(device)
        self.b2 = torch.from_numpy(weights["dense_2/bias"]).float().to(device)

    # -- construction ------------------------------------------------------ #
    @staticmethod
    def read_h5(path) -> Tuple[Dict[str, np.ndarray], List[str]]:
        """Weights plus the concat order, both taken from the file itself.

        The concat order matters: `dense_1` expects the 14 pooled branches in the exact
        order the Concatenate layer received them (7x64 then 7x128 = 1344 columns). We read
        it from `model_config`'s inbound nodes instead of assuming conv1d_1..conv1d_14,
        because a mismatch here would not crash -- it would just quietly scramble the
        features and produce a plausible-looking ~50% accuracy.
        """
        import h5py

        with h5py.File(path, "r") as f:
            cfg = json.loads(f.attrs["model_config"])
            layers = {L["config"]["name"]: L for L in cfg["config"]["layers"]}

            def inbound(name: str) -> List[str]:
                nodes = layers[name].get("inbound_nodes") or []
                if not nodes:
                    return []
                return [entry[0] for entry in nodes[0]]

            def back_to_conv(name: str) -> str:
                """Walk inbound edges back to the nearest Conv1D.

                Keras 2.0.4 serialized this model as Conv1D -> MaxPooling1D(pool_size =
                the whole conv output) -> Flatten -> Merge(mode='concat'), which is
                arithmetically a global max pool per branch but is three layers, not one,
                and the merge is a `Merge` rather than today's `Concatenate`. Walking the
                graph keeps the port tied to whatever the file actually says instead of to
                either spelling.
                """
                seen = set()
                cur = name
                while cur not in seen:
                    seen.add(cur)
                    if layers[cur]["class_name"] == "Conv1D":
                        return cur
                    src = inbound(cur)
                    if not src:
                        break
                    cur = src[0]
                raise ValueError(f"no Conv1D upstream of merge input {name!r}")

            merge = next((L["config"]["name"] for L in cfg["config"]["layers"]
                          if L["class_name"] in ("Merge", "Concatenate")), None)
            if merge is None:
                raise ValueError(f"{path}: no Merge/Concatenate layer in model_config")
            order = [back_to_conv(src) for src in inbound(merge)]

            # Every branch pools over its ENTIRE conv output, so `max(dim=-1)` in
            # `predict_encoded` is exact rather than an approximation. Assert it, because a
            # file whose pool_size was smaller would need real pooling and would otherwise
            # be silently mis-evaluated.
            for L in cfg["config"]["layers"]:
                if L["class_name"] == "MaxPooling1D":
                    k = layers[back_to_conv(L["config"]["name"])]["config"]["kernel_size"][0]
                    pool = L["config"]["pool_size"][0]
                    expected = MAXLEN - k + 1
                    if pool != expected:
                        raise ValueError(
                            f"{L['config']['name']} pools {pool} of {expected} steps; this "
                            "port assumes whole-sequence pooling")

            w: Dict[str, np.ndarray] = {}
            g = f["model_weights"]
            for layer_name in g:
                sub = g[layer_name]
                names = sub.attrs.get("weight_names")
                if names is None:
                    continue
                for n in names:
                    key = n.decode() if isinstance(n, bytes) else n
                    arr = np.asarray(sub[key])
                    if key.endswith("/embeddings"):
                        w["embedding"] = arr
                    else:
                        w[key] = arr
        missing = [n for n in order if f"{n}/kernel" not in w]
        if missing or "embedding" not in w:
            raise ValueError(f"deposited model is missing weights for {missing or 'embedding'}")
        return w, order

    @classmethod
    def load(cls, path, flip_kernels: bool, device: str = "cpu") -> "DeepSol1":
        weights, order = cls.read_h5(path)
        return cls(weights, order, flip_kernels, device)

    # -- inference --------------------------------------------------------- #
    def predict_encoded(self, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """(n, maxlen) int array -> (n, 2) probabilities, their output convention.

        Dropout and SpatialDropout1D are identity at inference, so they are simply absent;
        `Dense(64)` is linear and the ReLU comes after the dropout, which is the order the
        deposited config specifies (Dense -> Dropout -> Activation).
        """
        torch = self._t
        import torch.nn.functional as F

        outs = []
        with torch.no_grad():
            for s in range(0, len(x), batch_size):
                ids = torch.from_numpy(x[s:s + batch_size]).to(self.device)
                h = self.emb[ids]                       # (B, L, 64)
                h = h.transpose(1, 2)                   # (B, 64, L)
                pooled = []
                for w, b in self.convs:
                    c = F.conv1d(h, w, b)               # 'valid'
                    c = F.relu(c)
                    pooled.append(c.max(dim=-1).values)  # GlobalMaxPooling1D
                z = torch.cat(pooled, dim=-1)           # (B, 1344)
                z = z @ self.w1 + self.b1
                z = F.relu(z)
                logits = z @ self.w2 + self.b2
                outs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 2), np.float32)

    def predict(self, sequences: Sequence[str], vocab: Dict[str, int],
                batch_size: int = 64) -> np.ndarray:
        """Soluble probability per sequence: column 1, matching their `argmax(axis=-1)`."""
        probs = self.predict_encoded(encode(sequences, vocab), batch_size=batch_size)
        return probs[:, 1]

    # -- the convention search --------------------------------------------- #
    @classmethod
    def load_best_on_validation(cls, path, val_seqs: Sequence[str], val_y: Sequence[float],
                                vocab: Dict[str, int], device: str = "cpu",
                                verbose: bool = True) -> Tuple["DeepSol1", dict]:
        """Pick `flip_kernels` by validation accuracy, never by test.

        Returns (model, report). The report carries both options' validation accuracy, so
        the decision is visible: a port whose two conventions score 0.77 and 0.50 is
        resolved, whereas two values near 0.5 mean the encoding is wrong and neither
        convention should be trusted.
        """
        from sklearn.metrics import accuracy_score

        y = np.asarray(val_y, dtype=int)
        x = encode(val_seqs, vocab)
        results = {}
        best, best_acc = None, -1.0
        for flip in (False, True):
            m = cls.load(path, flip_kernels=flip, device=device)
            pred = m.predict_encoded(x).argmax(axis=-1)
            acc = float(accuracy_score(y, pred))
            results[f"flip_{flip}"] = acc
            if verbose:
                print(f"  flip_kernels={flip}: validation accuracy {acc:.4f}")
            if acc > best_acc:
                best, best_acc = m, acc
        report = {"validation_accuracy": results, "chosen_flip_kernels": best.flip_kernels,
                  "chosen_validation_accuracy": best_acc}
        return best, report
