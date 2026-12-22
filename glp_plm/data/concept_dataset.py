"""Per-residue (activation, concept labels) dataset over the Swiss-Prot training pool.

The build (`scripts/build_pool_concepts.py`) stores EVERY parsed column — ordinals,
`_any` unions, provenance families, single-instance tail — so that what a model trains
on is decided here, at load time, by a `ConceptSelection`, and changing it never needs
a rebuild. Column metadata (family, ordinal series, provenance) comes from
`aa_concepts.concept_table`, the one definition of what a column is.

Layout read (all under `<pool>/`, see `build_swissprot_pool.py` and
`extract_swissprot_pool_activations.py`):
  <model>/index.tsv                       accession, offset, length (row order)
  <model>/layer_<L>/activations.dat       fp16 (n_residues, d) memmap
  <model>/layer_<L>/{meta.json, rep_statistics.pt}
  concepts/{aa_concepts.npz, columns.txt, concept_counts.tsv}
  pool.tsv.gz                             sequences (only for return_tokens)

Row r of the label matrix and of every activation store is the same residue, so an
item is a pure row lookup.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy import sparse

from glp_plm.data.aa_concepts import concept_table
from glp_plm.diffusion.scaler import Scaler

AA_VOCAB = "ACDEFGHIKLMNPQRSTVWYXBZUO"   # token id = index; anything else -> X


@dataclass
class ConceptSelection:
    """Which stored columns become label channels, and how.

    Order of operations: drop by kind (`_any`, provenance) -> restrict families ->
    merge ordinal series -> threshold on the (merged) instance count -> drop `exclude`.
    `concepts`, if given, replaces the threshold with an explicit list of output names.
    The threshold is on instances because that is InterPLM's criterion for "is a
    concept" (`extract_annotations` min_required_instances); merging sums instances,
    which is exact since each UniProt entry lands in exactly one column.
    """
    min_instances: int = 100
    merge_ordinals: bool = True
    include_any: bool = False
    include_provenance: bool = False
    families: Optional[Sequence[str]] = None
    exclude: Sequence[str] = ()
    concepts: Optional[Sequence[str]] = None

    def resolve(self, table: List[Dict]) -> tuple[List[str], List[List[int]], List[int]]:
        """-> (output names, stored column ids per output, instances per output)."""
        groups: Dict[str, List[Dict]] = {}
        for r in table:
            if r["is_any"] and not self.include_any:
                continue
            if r["is_provenance"] and not self.include_provenance:
                continue
            if self.families is not None and r["family"] not in self.families:
                continue
            key = r["group"] if self.merge_ordinals else r["name"]
            groups.setdefault(key, []).append(r)
        inst = {k: sum(r["n_instances"] for r in rs) for k, rs in groups.items()}
        if self.concepts is not None:
            missing = [c for c in self.concepts if c not in groups]
            if missing:
                raise KeyError(f"not available under this selection: {missing[:10]}")
            keep = list(self.concepts)
        else:
            keep = sorted((k for k in groups if inst[k] >= self.min_instances),
                          key=lambda k: (-inst[k], k))
        excl = set(self.exclude)
        keep = [k for k in keep if k not in excl]
        return keep, [[r["col"] for r in groups[k]] for k in keep], [inst[k] for k in keep]


def load_concept_table(concepts_dir: str | Path) -> List[Dict]:
    d = Path(concepts_dir)
    names = (d / "columns.txt").read_text().splitlines()
    inst = {}
    with (d / "concept_counts.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            inst[row["concept"]] = int(row["n_instances"])
    return concept_table(names, [inst[n] for n in names])


def selected_label_matrix(concepts_dir: str | Path, selection: ConceptSelection):
    """-> (labels, names, stored columns per output, instances per output).

    `labels` is the (n_residues, n_out) uint8 CSR multi-hot: each output is the OR of
    its stored columns. Presence only — the stored values are per-column instance
    indices, which collide once ordinal columns are merged."""
    d = Path(concepts_dir)
    names, columns, n_instances = selection.resolve(load_concept_table(d))
    M = sparse.load_npz(d / "aa_concepts.npz").tocsr()
    S = sparse.csr_matrix(
        (np.ones(sum(map(len, columns)), np.float32),
         (np.concatenate(columns) if columns else np.zeros(0, np.int64),
          np.repeat(np.arange(len(columns)), list(map(len, columns))))),
        shape=(M.shape[1], len(columns)))
    M = sparse.csr_matrix((np.ones(M.nnz, np.float32), M.indices, M.indptr),
                          shape=M.shape)
    L = (M @ S).tocsr()
    L.data[:] = 1
    return L.astype(np.uint8), names, columns, n_instances


def protein_split(accessions: Sequence[str], val_fraction: float, seed: int = 0) -> np.ndarray:
    """Boolean mask, True = validation. Hash of (seed, accession): stable across runs
    and independent of row order, so adding proteins never reshuffles the split."""
    u = np.array([int.from_bytes(hashlib.md5(f"{seed}:{a}".encode()).digest()[:8], "little")
                  for a in accessions], dtype=np.uint64)
    return (u / np.float64(2 ** 64)) < val_fraction


class PoolConceptDataset(torch.utils.data.Dataset):
    """Residue-level items: activation(s), multi-hot labels over the selected concepts,
    position, protein index — and optionally the amino-acid token.

    Args:
      pool_dir: `$GLP_DATA_ROOT/swissprot/pool`.
      layers: one layer (act shape (d,)) or a list (act shape (len(layers), d)).
      selection: `ConceptSelection`; the resolved channels are `self.concepts`.
      split: "all" | "train" | "val" — protein-level, see `protein_split`.
      standardize: apply each layer's `rep_statistics.pt` (the extraction-time scaler).
      preload: read each layer into RAM sequentially (87 GB/layer fp16 at d=320;
        ~2 min/layer at the ~0.7 GB/s GPFS gives sequentially). Without it every batch
        is a random gather from GPFS: 4,096 random residues x 3 layers took 281 s
        cold, measured 2026-10-02 — fine for inspection, unusable for training.

    Batched access goes through `__getitems__`, which torch's DataLoader uses when
    `batch_size` is set — one sparse row-gather and one memmap gather per batch, not
    one per residue. For training use `preload=True` (see above).
    """

    def __init__(self, pool_dir: str | Path, layers: int | Sequence[int] = 4,
                 selection: Optional[ConceptSelection] = None,
                 split: str = "all", val_fraction: float = 0.0, seed: int = 0,
                 standardize: bool = False, return_tokens: bool = False,
                 preload: bool = False, model: str = "esm2_t6_8M"):
        selection = selection or ConceptSelection()
        pool = Path(pool_dir)
        self.single_layer = isinstance(layers, int)
        self.layers = [layers] if self.single_layer else list(layers)

        # --- proteins / rows
        acc, off, ln = [], [], []
        with (pool / model / "index.tsv").open() as f:
            next(f)
            for line in f:
                a, o, l = line.rstrip("\n").split("\t")
                acc.append(a), off.append(int(o)), ln.append(int(l))
        order = np.argsort(off)
        self.accessions = [acc[i] for i in order]
        self.offsets = np.asarray(off, dtype=np.int64)[order]
        self.lengths = np.asarray(ln, dtype=np.int64)[order]
        if split == "all":
            keep = np.ones(len(self.accessions), bool)
        elif split in ("train", "val"):
            is_val = protein_split(self.accessions, val_fraction, seed)
            keep = is_val if split == "val" else ~is_val
        else:
            raise ValueError(f"split must be all/train/val, got {split!r}")
        self.protein_ids = np.flatnonzero(keep)
        self.rows = (np.concatenate([np.arange(o, o + l, dtype=np.int64) for o, l in
                                     zip(self.offsets[keep], self.lengths[keep])])
                     if keep.any() else np.zeros(0, np.int64))

        # --- labels
        self.labels, self.concepts, self.columns, self.n_instances = \
            selected_label_matrix(pool / "concepts", selection)
        self.selection = selection

        # --- activations
        self.acts, self.scalers = [], []
        for layer in self.layers:
            d = pool / model / f"layer_{layer}"
            meta = json.loads((d / "meta.json").read_text())
            mm = np.memmap(d / "activations.dat", dtype=meta["dtype"], mode="r",
                           shape=(meta["n"], meta["d"]))
            if preload:
                buf = np.empty(mm.shape, mm.dtype)
                for s in range(0, mm.shape[0], 1 << 23):   # 8M rows ~ 5 GB per read
                    buf[s:s + (1 << 23)] = mm[s:s + (1 << 23)]
                mm = buf
            self.acts.append(mm)
            self.scalers.append(Scaler.load(d / "rep_statistics.pt") if standardize else None)
        if self.acts[0].shape[0] != self.labels.shape[0]:
            raise ValueError(f"activations have {self.acts[0].shape[0]:,} rows, "
                             f"labels {self.labels.shape[0]:,} — rebuild one of them")

        self.tokens = self._load_tokens(pool) if return_tokens else None

    def _load_tokens(self, pool: Path) -> np.ndarray:
        lut = np.full(256, AA_VOCAB.index("X"), np.uint8)
        for i, a in enumerate(AA_VOCAB):
            lut[ord(a)] = i
        start = dict(zip(self.accessions, self.offsets))
        tok = np.full(self.labels.shape[0], AA_VOCAB.index("X"), np.uint8)
        csv.field_size_limit(10 ** 9)
        with gzip.open(pool / "pool.tsv.gz", "rt") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                o = start[row["Entry"]]
                s = np.frombuffer(row["Sequence"].encode(), np.uint8)
                tok[o:o + len(s)] = lut[s]
        return tok

    def __len__(self) -> int:
        return len(self.rows)

    def __getitems__(self, idx: Sequence[int]) -> Dict[str, torch.Tensor]:
        rows = self.rows[np.asarray(idx, dtype=np.int64)]
        srt = np.argsort(rows, kind="stable")              # sequential-ish memmap reads
        inv = np.empty_like(srt)
        inv[srt] = np.arange(len(srt))
        r = rows[srt]
        acts = []
        for mm, sc in zip(self.acts, self.scalers):
            a = torch.from_numpy(np.asarray(mm[r], dtype=np.float32)[inv])
            acts.append(sc.standardize(a) if sc is not None else a)
        prot = np.searchsorted(self.offsets, rows, side="right") - 1
        out = dict(
            act=acts[0] if self.single_layer else torch.stack(acts, dim=1),
            labels=torch.from_numpy(self.labels[rows].toarray().astype(np.float32)),
            pos=torch.from_numpy(rows - self.offsets[prot]),
            protein=torch.from_numpy(prot),
            row=torch.from_numpy(rows),
        )
        if self.tokens is not None:
            out["token"] = torch.from_numpy(self.tokens[rows].astype(np.int64))
        return out

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {k: v[0] for k, v in self.__getitems__([i]).items()}


def collate_batch(batch):
    """DataLoader collate for `__getitems__` output (already a batch dict)."""
    return batch
