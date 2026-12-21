"""Paired activation + sparse-annotation dataset for CrossFM training.

Activations: fp16 memmap via ActivationStore (lazy — the POOL store is ~86 GB, far
above RAM; rows page in per batch). Row i of the store pairs with row i of the
annotation matrix; train_crossflow picks the store's layer_{data.layer} dir so
both sides come from the same layer.

Annotations: the POOL concept matrix (row i = active concept column indices for
activation row i, ~24K binary concept columns), plus a concept vocab that maps
annotation NAMES <-> integer column indices. Three on-disk shapes are accepted:

  - pool.tsv.gz   legacy text: one matrix row per line, tab-separated nonzero
                  entries `index` or `index:value` (values ignored — binary).
                  Parsed once into CSR sidecars (`<tsv>.indptr.npy` /
                  `<tsv>.indices.npy`), memmapped thereafter.
  - labels.npz    the POOL matrix as numpy arrays. Either CSR keys
                  (`indptr`/`indices`, scipy `save_npz`-style, optional `data`/
                  `shape`) or a single per-row object array (row i = list of
                  names or ints). String entries are tokenized through the vocab
                  AT LOAD into int32 CSR — the dataset only ever sees ints
                  (tokenizing once up front beats per-batch string lookups).
  - concepts.tsv  NOT annotations — the vocab: one concept per line,
                  `index <tab> name <tab> category <tab> ... <tab> alias;alias;`.
                  Col 1 (and every ';'-separated alias in the last col) maps to
                  col 0's integer index. SparseAnnotationStore.name_for_index()
                  is the inverse (index -> canonical name).

The first open of a TSV parses the gzip ONCE into CSR sidecars so the in-memory
footprint stays O(batch) and re-runs skip the parse. An .npz needs no sidecars
(it is already binary). Optional header line (non-integer fields) on a TSV: its
field count becomes n_concepts. An empty TSV line is a row with no concepts; in
an object-array .npz it is an empty list.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from glp_plm.data.activation_store import ActivationStore


def _to_str(u) -> str:
    """Annotation entries arrive as str, bytes, or numpy scalars — unify to str."""
    if isinstance(u, (bytes, np.bytes_)):
        return bytes(u).decode("utf-8", errors="replace")
    return str(u)


class ConceptVocab:
    """Concept tokenizer: annotation name <-> integer column index.

    Built from the concepts metadata TSV (one concept per line):
        index <tab> name <tab> category <tab> count <tab> total <tab> alias;alias
    The canonical name (col 1) AND every ';'-separated alias (last col) tokenize
    to the concept's integer index, so either spelling maps to the same column.
    """

    def __init__(self, name_to_idx: Dict[str, int], idx_to_name: Dict[int, str]):
        self.name_to_idx = name_to_idx
        self.idx_to_name = idx_to_name

    @classmethod
    def from_tsv(cls, path: str | Path) -> "ConceptVocab":
        name_to_idx: Dict[str, int] = {}
        idx_to_name: Dict[int, str] = {}
        with open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 2:
                    continue
                try:
                    idx = int(cols[0])
                except ValueError:
                    continue                            # header line
                name = cols[1].strip()
                if not name:
                    continue
                idx_to_name[idx] = name
                for alias in [name, *cols[-1].split(";")]:
                    alias = alias.strip()
                    if alias:
                        name_to_idx.setdefault(alias, idx)
        if not idx_to_name:
            raise ValueError(f"no concepts parsed from metadata tsv: {path}")
        return cls(name_to_idx, idx_to_name)

    @property
    def n_concepts(self) -> int:
        return max(self.idx_to_name) + 1

    def tokenize(self, names: np.ndarray) -> np.ndarray:
        """Vectorized name -> index; unknown names map to -1 (caller drops them).

        Entries may be str, bytes ('S' arrays, as scipy/pandas save them), or a
        mixed object array — all are normalized to str BEFORE lookup (and before
        np.unique, which can't sort mixed str/bytes). Without this, a bytes-vs-str
        type mismatch silently drops EVERY entry to -1.
        """
        if names.dtype.kind == "S":
            names = np.char.decode(names, "utf-8", errors="replace")
        elif names.dtype.kind == "O":
            names = np.array([_to_str(u) for u in names], dtype=str)
        uniq, inv = np.unique(names, return_inverse=True)
        mapped = np.fromiter(
            (self.name_to_idx.get(_to_str(u), -1) for u in uniq),
            dtype=np.int64, count=len(uniq))
        return mapped[inv]


class SparseAnnotationStore:
    """CSR view over the sparse concept matrix, memmapped after a one-time parse."""

    def __init__(self, tsv_path: str | Path, vocab: ConceptVocab | None = None):
        self.tsv_path = Path(tsv_path)
        self.vocab = vocab
        self.n_unknown = 0                     # names dropped (not in vocab), if any
        if not self.tsv_path.exists():
            raise FileNotFoundError(f"annotations not found: {self.tsv_path}")
        if self.tsv_path.suffix == ".npz":
            self._load_npz()
            return
        stem = self.tsv_path.with_suffix("")   # strip .gz
        self.indptr_path = stem.with_suffix(".indptr.npy")
        self.indices_path = stem.with_suffix(".indices.npy")
        self.meta_path = stem.with_suffix(".csr.json")
        if not self.meta_path.exists():
            self._build_cache()
        meta = json.loads(self.meta_path.read_text())
        self.n = meta["n"]
        self.n_concepts = meta["n_concepts"]
        self.indptr = np.load(self.indptr_path, mmap_mode="r")
        self.indices = np.load(self.indices_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n

    def name_for_index(self, i: int) -> str:
        """Inverse of tokenization: concept column index -> canonical name."""
        if self.vocab is not None:
            return self.vocab.idx_to_name.get(int(i), f"<concept {i}>")
        return str(i)

    # ---- npz (binary POOL matrix) ----
    def _load_npz(self) -> None:
        print(f"[annotations] loading {self.tsv_path} (npz)...", flush=True)
        with np.load(self.tsv_path, allow_pickle=True) as z:
            keys = set(z.files)
            if {"indptr", "indices"} <= keys:
                indptr = np.asarray(z["indptr"], dtype=np.int64)
                entries = z["indices"]
                data = z["data"] if "data" in keys else None
                n = indptr.shape[0] - 1
                n_concepts = int(z["shape"][1]) if "shape" in keys else None
            elif len(z.files) == 1:
                rows = z[z.files[0]]               # per-row object array
                n = rows.shape[0]
                counts = np.fromiter((len(r) for r in rows), dtype=np.int64, count=n)
                indptr = np.zeros(n + 1, dtype=np.int64)
                np.cumsum(counts, out=indptr[1:])
                if indptr[-1]:
                    entries = np.concatenate(
                        [np.asarray(r) for r in rows]).reshape(-1)
                else:
                    entries = np.empty(0, dtype=np.int64)
                data = None
                n_concepts = None
            else:
                raise ValueError(
                    f"unrecognized annotations npz {self.tsv_path}: keys={sorted(keys)} "
                    f"(expected CSR 'indptr'+'indices', or a single per-row array)")

        # String entries -> integer column indices through the vocab (one-time).
        if entries.dtype.kind in "USO":
            if self.vocab is None:
                raise ValueError(
                    f"{self.tsv_path} holds annotation NAMES but no vocab was given — "
                    f"set data.metadata_tsv (concepts tsv) in the config")
            preview = ", ".join(repr(e) for e in entries[:5])
            print(f"[annotations] raw label entries (dtype={entries.dtype}, "
                  f"first {min(5, len(entries))}: {preview})", flush=True)
            print(f"[annotations] vocab names: "
                  f"{[repr(k) for k in list(self.vocab.name_to_idx)[:5]]} ...", flush=True)
            indptr, entries = self._tokenize_entries(indptr, entries, n)
        self.n = n
        self.indices = entries.astype(np.int32, copy=False)
        if n_concepts is None:
            n_concepts = (self.vocab.n_concepts if self.vocab is not None
                          else int(self.indices.max()) + 1 if len(self.indices) else 0)
        self.n_concepts = n_concepts
        self.indptr = indptr
        counts = np.diff(indptr)
        print(f"[annotations] {self.n:,} rows x {self.n_concepts:,} concepts, "
              f"{len(self.indices):,} nnz (npz)", flush=True)
        print(f"[annotations] concepts/row: mean {counts.mean():.2f}, median "
              f"{int(np.median(counts))}, max {int(counts.max())}, p99 "
              f"{int(np.percentile(counts, 99))}; "
              f"{int((counts == 0).sum()):,}/{self.n:,} rows ({100.0 * (counts == 0).mean():.1f}%) "
              f"have NO concepts", flush=True)

    def _tokenize_entries(self, indptr: np.ndarray, entries: np.ndarray,
                          n: int) -> tuple[np.ndarray, np.ndarray]:
        tok = self.vocab.tokenize(entries)
        keep = tok >= 0
        self.n_unknown = int((~keep).sum())
        if self.n_unknown:
            print(f"[annotations] WARNING: {self.n_unknown:,}/{len(tok):,} entries "
                  f"not in vocab — dropped", flush=True)
        row_ids = np.repeat(np.arange(n), np.diff(indptr))
        counts = np.bincount(row_ids[keep], minlength=n)
        new_indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=new_indptr[1:])
        return new_indptr, tok[keep]

    # ---- one-time gzip -> CSR parse (two passes: row counts, then fill) ----
    def _is_header(self, line: str) -> bool:
        """First field is neither an integer column index nor a known concept name."""
        first = line.split("\t", 1)[0].strip().split(":", 1)[0].strip()
        if self.vocab is not None and first in self.vocab.name_to_idx:
            return False
        try:
            int(first)
            return False
        except ValueError:
            return True

    def _parse_line(self, line: str) -> List[int]:
        fields = line.split("\t")
        out = []
        for f in fields:
            f = f.strip()
            if not f:
                continue
            key = f.split(":", 1)[0].strip()      # accept "j" or "j:value"
            if self.vocab is not None and key in self.vocab.name_to_idx:
                out.append(self.vocab.name_to_idx[key])
                continue
            try:
                out.append(int(key))              # already-integer annotations
            except ValueError:
                if self.vocab is None:
                    raise
                self.n_unknown += 1               # known-format file, unknown name
        return out

    def _open_text(self):
        """Transparently decompress .gz (the POOL matrix ships as pool.tsv.gz)."""
        if self.tsv_path.suffix == ".gz":
            return gzip.open(self.tsv_path, "rt", encoding="utf-8", errors="replace")
        return open(self.tsv_path, "rt", encoding="utf-8", errors="replace")

    def _build_cache(self) -> None:
        print(f"[annotations] parsing {self.tsv_path} -> CSR sidecars (one-time)...", flush=True)
        # pass 1: per-row nnz counts
        counts = np.empty(1 << 20, dtype=np.int64)     # grow geometrically as needed
        n = 0
        n_concepts = None
        with self._open_text() as f:
            first = True
            for line in f:
                line = line.rstrip("\n")
                if first:
                    first = False
                    if self._is_header(line):
                        n_fields = len(line.split("\t"))
                        n_concepts = n_fields if n_fields > 1 else None
                        continue
                row = self._parse_line(line)
                if n == len(counts):
                    counts = np.resize(counts, len(counts) * 2)
                counts[n] = len(row)
                n += 1
        if n == 0:
            raise ValueError(f"{self.tsv_path} parsed to zero rows")
        if self.n_unknown:
            print(f"[annotations] WARNING: {self.n_unknown:,} entries not in vocab "
                  f"— dropped", flush=True)
        counts = counts[:n]
        indptr = np.empty(n + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        indices = np.empty(int(indptr[-1]), dtype=np.int32)

        # pass 2: fill column indices
        i = 0
        max_col = -1
        with self._open_text() as f:
            for line in f:
                line = line.rstrip("\n")
                if i == 0 and self._is_header(line):
                    continue                          # header is not a matrix row
                row = self._parse_line(line)
                s, e = indptr[i], indptr[i + 1]
                if e > s:
                    indices[s:e] = row
                    max_col = max(max_col, row[-1])
                i += 1

        if n_concepts is None:
            n_concepts = max_col + 1
        np.save(self.indptr_path, indptr)
        np.save(self.indices_path, indices)
        self.meta_path.write_text(json.dumps({"n": int(n), "n_concepts": int(n_concepts)}))
        print(f"[annotations] {n:,} rows x {n_concepts:,} concepts, "
              f"{int(indptr[-1]):,} nnz -> CSR sidecars done", flush=True)

    def rows(self, idx) -> List[np.ndarray]:
        """Batch of rows: list of np.int32 arrays of active concept column indices."""
        if torch.is_tensor(idx) or isinstance(idx, (list, tuple, np.ndarray)):
            idx_list = idx.tolist() if torch.is_tensor(idx) else list(idx)
        else:
            idx_list = [int(idx)]
        return [self.indices[self.indptr[i]:self.indptr[i + 1]] for i in idx_list]


class PairedDataset:
    """Row-aligned (activations, annotations) pair, both lazy.

    `dataset[idx]` with a 1-D LongTensor returns `(z, ann)` where z is the fp16
    (B, activation_dim) tensor (callers cast per batch — never materialize the
    whole store) and ann is a list of B np.int32 arrays (active concept ids per
    row), ready for tokenize_annotations.

    `skip_empty=True` drops rows with zero concepts from indexing/len (wholesale
    — the row's activation contributes nothing either), so the trainer's step
    count and shuffling cover only annotated rows.
    """

    def __init__(self, store_dir: str | Path, annotations_tsv: str | Path,
                 d: int, dtype: str = "float16", vocab: ConceptVocab | None = None,
                 skip_empty: bool = False):
        self.activations = ActivationStore(store_dir, d=d, dtype=dtype).load()
        self.annotations = SparseAnnotationStore(annotations_tsv, vocab=vocab)
        if len(self.activations) != len(self.annotations):
            raise ValueError(
                f"activation store ({len(self.activations):,} rows) and annotations "
                f"({len(self.annotations):,} rows) must be row-aligned")
        if skip_empty:
            counts = np.diff(self.annotations.indptr)
            self.keep: np.ndarray | None = np.flatnonzero(counts)
        else:
            self.keep = None

    def __len__(self) -> int:
        return len(self.keep) if self.keep is not None else len(self.activations)

    def __getitem__(self, idx):
        if self.keep is not None:
            idx = self.keep[idx.numpy() if torch.is_tensor(idx) else idx]
        z = self.activations[idx]                  # lazy memmap rows, fp16
        return z, self.annotations.rows(idx)

    @property
    def n_concepts(self) -> int:
        return self.annotations.n_concepts
