"""Learned property oracles: frozen ESM-2 650M mean-pooled features + an MLP head.

This replicates the oracle recipe of Zhang et al., *Off-Manifold Collapse in Guided
Protein Language Models* (arXiv:2608.18597, App. A "Oracles"), which is itself a retrain
of the published predictors because neither original checkpoint is public:

    "Both property predictors are our own retrains of the published recipe, a frozen
     ESM-2 650M mean-pooled feature extractor with an MLP head... Solubility is trained
     on DeepSol and reaches test accuracy 0.651; thermostability is trained on Meltome
     median Tm and reaches test Spearman 0.687."

Why we need them rather than the compositional proxies in `steering_properties.py`: an
oracle whose input is a learned representation is **not the formula we steer**. Scoring
a compositionally-steered generation with a compositional score is circular — it reports
a large effect whether or not the protein got more soluble — and the proxy benchmark in
docs/steering_history.md §20 showed the solubility proxy is indistinguishable from
`len(seq)` on measured data, so that circularity is not hypothetical.

**The oracle is not a referee of success, and that is the whole lesson of the paper we
are replicating.** Zhang et al.'s central result is that a steered generation can collapse
to a glycine homopolymer that the solubility oracle rates 0.99 while ESMFold pLDDT falls
to 0.35: "the property score alone is not a reliable indicator of successful steering"
(§3), and for solubility the oracle "can actively reward" the collapse. So an oracle
number must never be reported alone. It is reported jointly with a structural referee
(pLDDT/pTM), composition (the degeneracy gate), and an activation-typicality statistic —
and under predictor-gradient guidance, where the same oracle supplies the gradient, its
own increase is not evidence at all.

Known deviations from the paper's recipe, declared because they bound comparability:

1. **Readout layer.** The paper says "mean-pooled" without naming the layer for the
   oracles (layer 17 is specified only for the Mahalanobis statistic). We default to the
   final representation, the usual meaning of a frozen feature extractor, and expose
   `--layer` so the choice is a parameter rather than an assumption.
2. **Head size and schedule** are not given in the paper; ours are in `OracleConfig`.
   Our job is to land in the same accuracy band (~0.65 solubility, ~0.69 Spearman), not
   to claim a reproduction of their exact checkpoint.
3. **Redundancy reduction.** The paper notes their Tm oracle "was trained without
   redundancy reduction, so its held-out figure is if anything optimistic". We train on
   FLIP's `mixed_split`, whose train/test boundary follows MMseqs2 clusters at 20%
   identity, so our Spearman should be *lower* than theirs and is the more honest number.
   A figure beating 0.687 here would be a reason to suspect leakage, not to celebrate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: ESM-2 650M, the model Zhang et al. use throughout. NOT the NVIDIA `nv_esm`
#: repackaging (CLAUDE.md guardrail 3).
ORACLE_MODEL = "facebook/esm2_t33_650M_UR50D"

#: Final transformer block of esm2_t33 -- `hidden_states[33]`. The extractor indexes
#: `hidden_states`, so 33 is the last block's output, not an off-by-one.
ORACLE_LAYER = 33

#: ESM-2's positional limit including <cls>/<eos>. Longer sequences are truncated, which
#: affects a small tail of the meltome (the FLIP set contains full-length eukaryotic
#: proteins); the training script reports how many it truncated.
MAX_TOKENS = 1022

#: What the papers report, for reading our held-out numbers against. `zhang_retrain` is
#: the figure we are trying to land near; `published` is the original paper's own model,
#: which used features we do not have (DeepSol adds predicted secondary structure and
#: solvent accessibility).
REFERENCE_NUMBERS = {
    "solubility": {"metric": "accuracy", "zhang_retrain": 0.651, "published": 0.771,
                   "published_note": "DeepSol paper Table 2; uses predicted-structure "
                                     "features we do not replicate"},
    "thermostability": {"metric": "spearman", "zhang_retrain": 0.687, "published": 0.76,
                        "published_note": "figure Zhang et al. cite for the original"},
}


@dataclass
class OracleConfig:
    """Everything that defines a trained oracle, stored next to its weights.

    Written into the checkpoint so a score can always be traced to the exact feature
    extractor and head that produced it -- an oracle silently retrained with a different
    layer would make two steering runs incomparable while both looked fine.
    """
    task: str                      # "solubility" (binary) or "thermostability" (regression)
    model_name: str = ORACLE_MODEL
    layer: int = ORACLE_LAYER
    hidden: Tuple[int, ...] = (512, 128)
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 20             # early stopping on the dataset's own validation split
    seed: int = 0
    standardize_features: bool = True
    #: Filled in at training time.
    feature_dim: Optional[int] = None
    target_mean: float = 0.0       # regression only; targets are standardized for training
    target_std: float = 1.0
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def is_binary(self) -> bool:
        return self.task == "solubility"


# --------------------------------------------------------------------------- #
#  Features
# --------------------------------------------------------------------------- #
def embed_mean_pooled(sequences: Sequence[str], *, model_name: str = ORACLE_MODEL,
                      layer: int = ORACLE_LAYER, device=None, batch_tokens: int = 16384,
                      max_tokens: int = MAX_TOKENS, progress_every: int = 20,
                      ) -> Tuple[np.ndarray, int]:
    """Mean-over-residues activation per sequence -> ((n, d), n_truncated).

    Goes through `ActivationExtractor`, i.e. InterPLM's `ESM` embedder, which is the one
    sanctioned path to activations in this repo (CLAUDE.md guardrail 1) and which already
    drops <cls>/<eos>. Mean pooling is therefore over real residues only -- pooling with
    the terminal tokens still in would make these features a different quantity from
    everything else here.

    Batched by TOKEN budget rather than sequence count, and in length-sorted order: these
    datasets mix 30-residue peptides with 2,000-residue proteins, so a fixed sequence
    count either wastes most of the batch on padding or runs out of memory on the long
    tail. Results are returned in the caller's original order.
    """
    from glp_plm.data.activation_extractor import ActivationExtractor

    seqs = [s.strip().upper() for s in sequences]
    n_trunc = sum(1 for s in seqs if len(s) > max_tokens)
    seqs = [s[:max_tokens] for s in seqs]

    extractor = ActivationExtractor(model_name, layer, device=device)

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out: Optional[np.ndarray] = None
    done = 0
    batch: List[int] = []

    def flush(idxs: List[int]) -> None:
        nonlocal out, done
        if not idxs:
            return
        chunk = [seqs[i] for i in idxs]
        flat = np.asarray(extractor.extract_many(chunk, batch_size=len(chunk)))
        if out is None:
            out = np.empty((len(seqs), flat.shape[1]), dtype=np.float32)
        off = 0
        for i, s in zip(idxs, chunk):
            # extract_many concatenates residue rows in input order with cls/eos already
            # dropped, so each sequence owns exactly len(s) consecutive rows.
            out[i] = flat[off:off + len(s)].mean(axis=0)
            off += len(s)
        if off != flat.shape[0]:
            raise RuntimeError(f"token accounting mismatch: consumed {off} of "
                               f"{flat.shape[0]} rows -- cls/eos handling changed?")
        done += len(idxs)

    for i in order:
        batch.append(i)
        longest = len(seqs[batch[-1]])
        if longest * len(batch) >= batch_tokens:
            flush(batch)
            batch = []
            if progress_every and (done // max(progress_every, 1)) != ((done - 1) // max(progress_every, 1)):
                print(f"  embedded {done}/{len(seqs)}", flush=True)
    flush(batch)

    assert out is not None or not seqs
    return (out if out is not None else np.zeros((0, 0), dtype=np.float32)), n_trunc


# --------------------------------------------------------------------------- #
#  Head
# --------------------------------------------------------------------------- #
def build_head(feature_dim: int, cfg: OracleConfig):
    import torch.nn as nn

    layers: List[nn.Module] = []
    d = feature_dim
    for h in cfg.hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class PropertyOracle:
    """A trained oracle: standardizer + head, with `score(sequences) -> np.ndarray`.

    `score` returns a soluble probability in [0, 1] for solubility, or a melting
    temperature in C for thermostability (de-standardized back into physical units, so a
    number is readable without the checkpoint's statistics).
    """

    def __init__(self, cfg: OracleConfig, head, feat_mean: np.ndarray, feat_std: np.ndarray,
                 device: str = "cpu"):
        self.cfg = cfg
        self.head = head
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.device = device
        self._extractor = None

    # -- persistence ------------------------------------------------------- #
    def save(self, path) -> Path:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "head": self.head.state_dict(),
                    "feat_mean": self.feat_mean, "feat_std": self.feat_std}, path)
        path.with_suffix(".json").write_text(json.dumps(asdict(self.cfg), indent=2))
        return path

    @classmethod
    def load(cls, path, device: str = "cpu") -> "PropertyOracle":
        import torch

        blob = torch.load(path, map_location=device, weights_only=False)
        cfg_fields = {f: v for f, v in blob["config"].items()}
        cfg_fields["hidden"] = tuple(cfg_fields["hidden"])
        cfg = OracleConfig(**cfg_fields)
        head = build_head(int(cfg.feature_dim), cfg)
        head.load_state_dict(blob["head"])
        head.to(device).eval()
        return cls(cfg, head, blob["feat_mean"], blob["feat_std"], device)

    # -- inference --------------------------------------------------------- #
    def predict_features(self, feats: np.ndarray) -> np.ndarray:
        import torch

        x = np.asarray(feats, dtype=np.float32)
        if self.cfg.standardize_features:
            x = (x - self.feat_mean) / np.maximum(self.feat_std, 1e-6)
        self.head.eval()
        with torch.no_grad():
            raw = self.head(torch.from_numpy(x).to(self.device)).squeeze(-1)
            if self.cfg.is_binary:
                return torch.sigmoid(raw).cpu().numpy()
            return (raw.cpu().numpy() * self.cfg.target_std) + self.cfg.target_mean

    def score(self, sequences: Sequence[str], *, batch_tokens: int = 16384) -> np.ndarray:
        """Embed and score raw sequences. The feature extractor is loaded once and reused."""
        feats, _ = embed_mean_pooled(sequences, model_name=self.cfg.model_name,
                                     layer=self.cfg.layer, device=self.device,
                                     batch_tokens=batch_tokens, progress_every=0)
        return self.predict_features(feats)


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def train_oracle(train_feats: np.ndarray, train_y: np.ndarray,
                 val_feats: np.ndarray, val_y: np.ndarray,
                 cfg: OracleConfig, device: str = "cpu", verbose: bool = True
                 ) -> PropertyOracle:
    """Fit the head on precomputed features, early-stopping on the dataset's own val split.

    The validation split is the one the dataset ships (DeepSol's `val_*`, FLIP's
    `validation` column), not a cut of train we invent -- so "early stopped on validation"
    means the same thing here as in the papers, and the test split stays untouched by any
    decision made during training.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    xtr = np.asarray(train_feats, dtype=np.float32)
    xva = np.asarray(val_feats, dtype=np.float32)
    feat_mean = xtr.mean(0) if cfg.standardize_features else np.zeros(xtr.shape[1], np.float32)
    feat_std = xtr.std(0) if cfg.standardize_features else np.ones(xtr.shape[1], np.float32)
    if cfg.standardize_features:
        xtr = (xtr - feat_mean) / np.maximum(feat_std, 1e-6)
        xva = (xva - feat_mean) / np.maximum(feat_std, 1e-6)

    ytr = np.asarray(train_y, dtype=np.float32)
    yva = np.asarray(val_y, dtype=np.float32)
    if not cfg.is_binary:
        # Standardize the target for optimization only; `predict` undoes it, so every
        # reported Tm is in degrees C.
        cfg.target_mean, cfg.target_std = float(ytr.mean()), float(ytr.std() or 1.0)
        ytr = (ytr - cfg.target_mean) / cfg.target_std
        yva_opt = (yva - cfg.target_mean) / cfg.target_std
    else:
        yva_opt = yva

    cfg.feature_dim = int(xtr.shape[1])
    head = build_head(cfg.feature_dim, cfg).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss() if cfg.is_binary else nn.MSELoss()

    xtr_t = torch.from_numpy(xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    xva_t = torch.from_numpy(xva).to(device)
    yva_t = torch.from_numpy(np.asarray(yva_opt, dtype=np.float32)).to(device)

    best = float("inf")
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_epoch = -1
    n = len(xtr_t)

    for epoch in range(cfg.max_epochs):
        head.train()
        perm = rng.permutation(n)
        for s in range(0, n, cfg.batch_size):
            idx = torch.from_numpy(perm[s:s + cfg.batch_size]).to(device)
            opt.zero_grad()
            loss = loss_fn(head(xtr_t[idx]).squeeze(-1), ytr_t[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vloss = float(loss_fn(head(xva_t).squeeze(-1), yva_t))
        if vloss < best - 1e-6:
            best, best_epoch = vloss, epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (best {best_epoch}, val {best:.4f})")
            break
        if verbose and epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val_loss {vloss:.4f}  (best {best:.4f})", flush=True)

    head.load_state_dict(best_state)
    head.eval()
    cfg.metrics["val_loss"] = best
    cfg.metrics["best_epoch"] = float(best_epoch)
    return PropertyOracle(cfg, head, feat_mean, feat_std, device)


def evaluate_oracle(oracle: PropertyOracle, feats: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Held-out metrics, in the same currency the papers report.

    Binary: accuracy at the 0.5 threshold (what DeepSol and Zhang et al. quote) plus
    ROC-AUC, which is threshold-free and so comparable against the §20 proxy table.
    Regression: Spearman (the paper's figure) plus Pearson and RMSE in degrees C.
    """
    pred = oracle.predict_features(feats)
    y = np.asarray(y, dtype=float)
    out: Dict[str, float] = {"n": float(len(y))}
    if oracle.cfg.is_binary:
        from sklearn.metrics import accuracy_score, roc_auc_score

        out["accuracy"] = float(accuracy_score(y, (pred >= 0.5).astype(int)))
        if len(np.unique(y)) > 1:
            out["auc"] = float(roc_auc_score(y, pred))
        out["pred_positive_rate"] = float(np.mean(pred >= 0.5))
    else:
        from scipy.stats import pearsonr, spearmanr

        out["spearman"] = float(spearmanr(pred, y).statistic)
        out["pearson"] = float(pearsonr(pred, y).statistic)
        out["rmse"] = float(np.sqrt(np.mean((pred - y) ** 2)))
    return out
