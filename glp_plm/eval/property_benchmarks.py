"""External measured-property benchmarks for the steerable-property registry.

Three of the five registered properties (`gravy`, `charge`, `instability`) are
*definitions*: Kyte-Doolittle mean, Henderson-Hasselbalch charge, the Guruprasad index.
There is nothing to validate — the number is the property, by construction.

The other two are **proxies for a measurable quantity**, and that is a different kind of
claim:

- `thermostability` = IVYWREL fraction, a stand-in for the melting temperature.
- `solubility` = hydrophobicity-orthogonalized SWI residual, a stand-in for whether the
  protein actually goes into solution.

A proxy can be wrong, and a steering experiment cannot detect it: steering a compositional
axis and then scoring with the same compositional formula is circular — it will report a
large effect whether or not the sequences got more thermostable. This module supplies the
non-circular half by loading two published, measured references:

- **Meltome Atlas** (Jarzab et al., Nat Methods 2020, doi:10.1038/s41592-020-0801-4) via
  the FLIP benchmark's `meltome` splits (Dallago et al. 2021), which ship the melting
  temperature as a regression target with train/test split by MMseqs2 clusters at 20%
  sequence identity — so a test-split correlation is not inflated by homology to train.
  We only ever read the test split here; nothing is fitted, so train is irrelevant to a
  parameter-free proxy, and reading it would only invite a sample-size-driven p-value.
- **DeepSol** (Khurana et al., Bioinformatics 2018, doi:10.1093/bioinformatics/bty166),
  whose `test_src`/`test_tgt` pair is the 1,999-sequence binary soluble/insoluble
  benchmark that the solubility-prediction literature reports against. DeepSol itself
  scores 0.771 accuracy / 0.779 AUC on it; that is the ceiling a one-number compositional
  proxy is being read against, not a target it should be expected to reach.

Both are fetched by `scripts/fetch_property_benchmarks.sh` into
`$GLP_DATA_ROOT/benchmarks/`, and both are **held-out data we never train on** — they
exist to tell us what a registry score is worth, not to tune it. If a proxy were ever
re-derived to maximize a number in here, that number would stop being a validation.

Sequence filtering, and why the dropped count is reported rather than silently handled:
the registry scores are defined on the 20 canonical residues only (`score_all` returns
{} otherwise), while both references contain `X`/`U`/`B`/`Z` and the meltome FASTA
explicitly warns about special characters. Dropping them is the only option, but a
*selective* drop would be a quiet bias (unknown residues are not uniformly distributed
over melting temperature), so every loader returns how many it dropped and the CLI prints
it.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from glp_plm.eval.steering_properties import CANONICAL_AA

#: Where `scripts/fetch_property_benchmarks.sh` puts the downloads. On scratch under
#: GLP_DATA_ROOT because they are large-ish and re-downloadable (cluster.env's own
#: criterion for that root), not on the quota-capped home or the group-capped projects.
BENCHMARK_SUBDIR = "benchmarks"


def benchmark_root(override: Optional[str] = None) -> Path:
    """Directory holding the fetched references."""
    if override:
        return Path(override)
    root = os.environ.get("GLP_DATA_ROOT")
    if not root:
        raise RuntimeError(
            "GLP_DATA_ROOT is not set and --benchmark-root was not given; "
            "source scripts/launchers/env_mn5.sh or pass the path explicitly")
    return Path(root) / BENCHMARK_SUBDIR


@dataclass(frozen=True)
class Benchmark:
    """A measured reference: sequences, their measured value, and what it is.

    `task` is "regression" (Spearman against a continuous measurement) or "binary"
    (ROC-AUC against a 0/1 label). `property_key` names the registry property this
    reference is the ground truth FOR — the one whose row in the results table is the
    claim being tested; every other property is a control.
    """
    name: str
    property_key: str
    task: str
    target_label: str
    sequences: Tuple[str, ...]
    targets: Tuple[float, ...]
    n_dropped_noncanonical: int
    n_dropped_duplicate: int
    citation: str

    def __len__(self) -> int:
        return len(self.sequences)


def _clean(pairs: Sequence[Tuple[str, float]], aggregate: str = "median"
           ) -> Tuple[List[str], List[float], int, int]:
    """Keep canonical-only sequences, collapse repeats of a sequence, report both losses.

    De-duplication is by sequence: the meltome measures the same protein in several runs,
    channels and cell lines, so one sequence can carry several melting points. Left in,
    those rows would inflate n (every significance statement treats rows as independent)
    and would weight whichever proteins happened to be assayed most.

    `aggregate` picks what the retained value is:

    - "median" (default): the median over that sequence's rows. This is the published
      recipe we are replicating -- Zhang et al. (arXiv:2608.18597 App. A) train their Tm
      oracle on "Meltome median Tm" -- and the median rather than the mean is what makes
      it robust to the occasional wild run the FLIP README warns about ("can be higher or
      lower due to experimental weirdness").
    - "first": keep the first occurrence, i.e. one actually-measured number rather than a
      statistic across experimental conditions that are not strictly comparable.

    Both are defensible and they differ only where a sequence repeats. On the meltome
    *test* split there are no repeats at all, so the choice does not touch the proxy
    benchmark in docs/steering_history.md §20 -- it matters for the training splits, which
    is where the oracle recipe needs it.
    """
    if aggregate not in ("median", "first"):
        raise ValueError(f"aggregate must be 'median' or 'first', got {aggregate!r}")
    order: List[str] = []
    groups: Dict[str, List[float]] = {}
    n_noncanon = 0
    n_dup = 0
    for raw, value in pairs:
        seq = (raw or "").strip().upper()
        if not seq or not set(seq) <= CANONICAL_AA:
            n_noncanon += 1
            continue
        if seq in groups:
            n_dup += 1
            groups[seq].append(float(value))
            continue
        order.append(seq)
        groups[seq] = [float(value)]

    targets: List[float] = []
    for seq in order:
        vals = groups[seq]
        if aggregate == "first" or len(vals) == 1:
            targets.append(vals[0])
        else:
            s = sorted(vals)
            mid = len(s) // 2
            targets.append(s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid]))
    return order, targets, n_noncanon, n_dup


# --------------------------------------------------------------------------- #
#  Meltome Atlas (via FLIP) — melting temperature
# --------------------------------------------------------------------------- #
MELTOME_CITATION = ("Jarzab et al., Meltome atlas, Nat Methods 17:495-503 (2020), "
                    "doi:10.1038/s41592-020-0801-4; splits from FLIP (Dallago et al. 2021)")


def meltome_csv(root: Optional[str] = None, split: str = "mixed_split") -> Path:
    return benchmark_root(root) / "meltome_raw" / "splits" / f"{split}.csv"


def load_meltome(root: Optional[str] = None, *, split: str = "mixed_split",
                 subset: str = "test", aggregate: str = "median") -> Benchmark:
    """FLIP's meltome split as (sequence, melting temperature in C).

    `subset` is FLIP's own `set` column ("test", "train", or "all"). Default "test": the
    clustered held-out side, where a correlation cannot be carried by near-duplicates of
    training proteins. Nothing here is fitted, so this is not a leakage guard so much as a
    guard against quoting a correlation whose effective sample size is much smaller than
    its row count.
    """
    path = meltome_csv(root, split)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run scripts/fetch_property_benchmarks.sh first")
    pairs: List[Tuple[str, float]] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if subset != "all" and (row.get("set") or "").strip() != subset:
                continue
            target = (row.get("target") or "").strip()
            if not target:
                continue
            pairs.append((row.get("sequence", ""), float(target)))
    seqs, targets, n_nc, n_dup = _clean(pairs, aggregate)
    return Benchmark(name=f"meltome/{split}:{subset}", property_key="thermostability",
                     task="regression", target_label="melting temperature (C)",
                     sequences=tuple(seqs), targets=tuple(targets),
                     n_dropped_noncanonical=n_nc, n_dropped_duplicate=n_dup,
                     citation=MELTOME_CITATION)


# --------------------------------------------------------------------------- #
#  DeepSol — binary solubility
# --------------------------------------------------------------------------- #
DEEPSOL_CITATION = ("Khurana et al., DeepSol, Bioinformatics 34(15):2605-2613 (2018), "
                    "doi:10.1093/bioinformatics/bty166; data from Zenodo 10.5281/zenodo.1162886")

#: Accuracy / AUC DeepSol's own best model reports on this test set (paper Table 2), for
#: reading the proxy's number against something other than 0.5. Not a target: DeepSol is a
#: trained CNN with predicted-structure features, the proxy is one number from composition.
DEEPSOL_PUBLISHED = {"accuracy": 0.771, "auc": 0.779}


def deepsol_dir(root: Optional[str] = None) -> Path:
    base = benchmark_root(root) / "deepsol_raw"
    hits = sorted(base.glob("*DSOL_rv0.2*/data"))
    return hits[0] if hits else base / "data"


def load_deepsol(root: Optional[str] = None, *, subset: str = "test",
                 aggregate: str = "median") -> Benchmark:
    """DeepSol's `<subset>_src`/`<subset>_tgt` pair as (sequence, soluble 0/1).

    One sequence per line in `_src`, one label per line in `_tgt`, aligned by line number;
    a length mismatch means a truncated download and raises rather than silently zipping
    to the shorter of the two.
    """
    d = deepsol_dir(root)
    src, tgt = d / f"{subset}_src", d / f"{subset}_tgt"
    for p in (src, tgt):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found — run scripts/fetch_property_benchmarks.sh first")
    seq_lines = [ln.strip() for ln in src.read_text().splitlines()]
    lab_lines = [ln.strip() for ln in tgt.read_text().splitlines()]
    if len(seq_lines) != len(lab_lines):
        raise ValueError(f"{src.name} has {len(seq_lines)} rows but {tgt.name} has "
                         f"{len(lab_lines)} — refusing to align them by truncation")
    pairs = [(s, float(l)) for s, l in zip(seq_lines, lab_lines) if s and l]
    # A repeated sequence with conflicting 0/1 labels medians to 0.5, which is not a
    # label; drop those rather than rounding a contradiction into a class.
    seqs, targets, n_nc, n_dup = _clean(pairs, aggregate)
    keep = [i for i, t in enumerate(targets) if t in (0.0, 1.0)]
    n_dup += len(targets) - len(keep)
    seqs = [seqs[i] for i in keep]
    targets = [targets[i] for i in keep]
    return Benchmark(name=f"deepsol:{subset}", property_key="solubility",
                     task="binary", target_label="soluble (1) vs insoluble (0)",
                     sequences=tuple(seqs), targets=tuple(targets),
                     n_dropped_noncanonical=n_nc, n_dropped_duplicate=n_dup,
                     citation=DEEPSOL_CITATION)


LOADERS = {"meltome": load_meltome, "deepsol": load_deepsol}
