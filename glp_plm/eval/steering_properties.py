"""The whole-sequence properties Exp B (diff-of-means) can steer.

Banerjee et al. steer three biochemical properties — hydrophobicity, charge and
instability. This module is the single place that says what each one *is*, so the
contrast builder, the generation loop, and every analysis script agree.

Three design decisions live here, and they are the ones a reviewer would push on:

1. **Selection scores are length-normalized; reported scores are the same quantity.**
   GRAVY is already a per-residue mean. Net charge is a *sum*, so ranking proteins by
   it ranks them substantially by length, and a diff-of-means vector built on that
   contrast would encode "long" as much as "cationic". We therefore steer and report
   charge *per residue* at pH 7. The instability index is already length-normalized
   (10/L times a dipeptide sum). `score_all` still records net charge alongside, and
   since masked-Gibbs never changes length, the two are proportional within an
   init sequence — the pairing every effect estimate uses.

2. **Every generated sequence is scored on every property, not just the steered one.**
   That is what makes an off-target/specificity matrix possible: steering charge
   should move charge and leave the others where the natural covariance between them
   would put it. Without the off-target columns there is no way to tell a concept
   direction from a generic "make this protein weirder" direction.

   Measured on a 5,790-sequence UniRef50 pool, that covariance is GRAVY x instability
   -0.348, charge x instability +0.160, and GRAVY x charge only -0.030 — the last is
   worth knowing because the obvious intuition (charged residues are hydrophilic) is
   wrong for *net* charge: a protein rich in both Lys and Glu is hydrophilic with
   near-zero net charge. Hydrophobicity and charge are therefore near-orthogonal axes.

3. **Each property carries its own exact decomposition.** GRAVY and charge are linear
   in amino-acid composition, so a change in them decomposes exactly into per-residue
   contributions; the instability index is a sum over *dipeptides* and does not. That
   asymmetry is the point of including instability: it is the one target that a purely
   compositional artifact (such as the SDEdit correction's own Leu/Val drift, see
   docs/steering_history.md §13) cannot trivially produce, and the decomposition is
   how we check whether a measured gain came from a broad shift or from stacking a
   handful of high-weight dipeptides.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")

#: pH at which charge is evaluated. Banerjee et al. use modlAMP's charge at pH 7;
#: BioPython's `charge_at_pH` is the same Henderson-Hasselbalch quantity and needs no
#: extra dependency (MN5 is offline, and modlAMP is not in the project venv).
CHARGE_PH = 7.0


def _pa(seq: str):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    return ProteinAnalysis(seq)


# --------------------------------------------------------------------------- #
#  Scores
# --------------------------------------------------------------------------- #
def gravy_score(seq: str) -> float:
    """Kyte-Doolittle mean hydropathy. Higher = more hydrophobic."""
    return float(_pa(seq).gravy())


def charge_score(seq: str) -> float:
    """Net charge at pH 7 divided by length. Higher = more cationic.

    Per residue, not net: see this module's docstring, point 1. Not *perfectly*
    length-invariant — `charge_at_pH` adds a fixed N- and C-terminal term that does not
    scale with length, worth ~0.005 charge/residue at 100 aa and half that at 200 aa. That
    residual is ~10% of the natural spread, an order of magnitude smaller than the length
    dependence of net charge, and the contrast builder's length-gap diagnostic covers what
    is left.
    """
    return float(_pa(seq).charge_at_pH(CHARGE_PH)) / max(len(seq), 1)


def net_charge(seq: str) -> float:
    return float(_pa(seq).charge_at_pH(CHARGE_PH))


def instability_score(seq: str) -> float:
    """Guruprasad instability index. >40 predicts an unstable protein in vivo."""
    return float(_pa(seq).instability_index())


def thermostability_score(seq: str) -> float:
    """IVYWREL fraction (Zeldovich et al.). Higher = more thermophile-like.

    Already per residue, so length-invariant by construction. Distinct from
    `instability_score`: that one predicts in-vivo half-life from dipeptides, this one
    tracks the optimal *growth temperature* of the source organism from composition.
    """
    n = sum(1 for c in seq if c in CANONICAL_AA)
    return sum(1 for c in seq if c in IVYWREL) / max(n, 1)


def solubility_score(seq: str) -> float:
    """Mean hydrophobicity-orthogonalized SWI weight. Higher = more soluble.

    See `_solubility_beta` for why this is the residual rather than the published SWI.
    """
    w = solubility_weights()
    vals = [w[c] for c in seq if c in w]
    return sum(vals) / max(len(vals), 1)


# --------------------------------------------------------------------------- #
#  Per-substitution weights — "what would THIS residue swap do?"
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def substitution_weights(key: str) -> Dict[str, float]:
    """Relative per-residue weight `w(a)` of a **compositional** property, up to an
    additive constant, derived from the registry's own `score` rather than tabulated.

    For a compositional property `score(s) = sum_a f(a) w(a)` (the `compositional` flag,
    which is what this requires), so substituting one residue of a length-L sequence from
    `b` to `a` changes the score by exactly `(w(a) - w(b)) / L`. Differences are all that
    is ever needed, so an additive constant is harmless and this returns `w(a) - w(G)`.

    **Derived, not hardcoded, and that is the point** (CLAUDE.md: one definition per
    thing). A second copy of the Kyte-Doolittle table in the decoder could drift from the
    one `gravy_score` uses — which is BioPython's — and the symptom would be a steering
    term that disagrees with the metric it is scored against, i.e. exactly the failure mode
    that made the degeneracy gate's seven copies dangerous. Probing the registry function
    costs 21 calls, once per process.

    It also makes length- and terminal-correction terms cancel instead of needing to be
    modelled: `charge_score` adds a fixed N/C-terminal term that does not scale with
    length (see its docstring), and since that term is identical for the two probe
    sequences it drops out of the difference exactly.

    Raises for a non-compositional property. `instability` is the one in the registry:
    it is a sum over *dipeptides*, so a substitution's effect depends on its two
    neighbours and no per-residue weight exists. That is not an approximation to make
    quietly — §14's instability mechanism analysis exists precisely because dipeptide
    order is a different mechanism from composition.
    """
    prop = get_property(key)
    if not prop.compositional:
        raise ValueError(
            f"{key!r} is not compositional, so no per-residue substitution weight exists "
            "(it is a dipeptide sum; see substitution_weights' docstring)")
    n = 64  # long enough that a per-sequence constant is small; it cancels regardless
    mid = n // 2
    ref = "G" * n
    base = prop.score(ref)
    out: Dict[str, float] = {}
    for a in sorted(CANONICAL_AA):
        # Probe an INTERIOR position. Substituting at index 0 instead contaminates the
        # weight with the N-terminal pKa, which BioPython keys on the terminal residue's
        # identity: `charge` then came back with P +0.198 and T -0.362 — weights for two
        # uncharged residues — and the delta check caught it at 5e-3 where the other
        # properties sit at 1e-16. Left as a comment because the symptom was plausible
        # enough to ship.
        probe = ref[:mid] + a + ref[mid + 1:]
        out[a] = float(n * (prop.score(probe) - base))
    return out


def substitution_delta_check(key: str, seqs: Sequence[str], n_probe: int = 8,
                             seed: int = 0) -> float:
    """Max absolute error of `substitution_weights(key)`'s predicted delta against the
    registry score recomputed on the mutated sequence. Verification, not a formality:
    the whole value of deriving the weights is that this can be checked, so it is, and
    the caller is expected to assert on it (GPS-S's identity smoke, §53)."""
    import random as _random

    w = substitution_weights(key)
    prop = get_property(key)
    rng = _random.Random(seed)
    aas = sorted(CANONICAL_AA)
    worst = 0.0
    for s in seqs:
        if len(s) < 2:
            continue
        for _ in range(n_probe):
            k = rng.randrange(len(s))
            a = aas[rng.randrange(len(aas))]
            if s[k] not in w:
                continue
            pred = (w[a] - w[s[k]]) / len(s)
            got = prop.score(s[:k] + a + s[k + 1:]) - prop.score(s)
            worst = max(worst, abs(pred - got))
    return worst


# --------------------------------------------------------------------------- #
#  Exact decompositions — "where did the change come from?"
# --------------------------------------------------------------------------- #
def _aa_frequencies(seqs: Sequence[str]) -> Dict[str, float]:
    """Mean over sequences of each sequence's own residue frequency.

    Each sequence weighted EQUALLY, not each residue. The decomposition has to reconstruct
    the mean of a per-sequence score, and

        mean_i GRAVY(s_i) = mean_i sum_a f_i(a) w(a) = sum_a [mean_i f_i(a)] w(a),

    which is this quantity. Pooling all residues into one bag instead would weight long
    proteins more and the components would no longer sum to the effect they explain — a
    silent error, since it only shows up when the sequences differ in length (ours span
    100-200 aa).
    """
    if not seqs:
        return {a: 0.0 for a in sorted(CANONICAL_AA)}
    acc = {a: 0.0 for a in sorted(CANONICAL_AA)}
    for s in seqs:
        c = Counter(s)
        for a in acc:
            acc[a] += c.get(a, 0) / max(len(s), 1)
    return {a: v / len(seqs) for a, v in acc.items()}


def _kd_table() -> Dict[str, float]:
    from Bio.SeqUtils import ProtParamData

    return dict(ProtParamData.kd)


def _charge_table() -> Dict[str, float]:
    """Per-residue partial charge at CHARGE_PH, from BioPython's own pK tables.

    `IsoelectricPoint.charge_at_pH` is a sum of these over residue counts plus two
    terminal terms, so composition explains it exactly up to the termini.
    """
    from Bio.SeqUtils import IsoelectricPoint as IP

    q = {a: 0.0 for a in sorted(CANONICAL_AA)}
    for aa, pK in IP.positive_pKs.items():
        if aa in q:
            q[aa] += 1.0 / (10 ** (CHARGE_PH - pK) + 1.0)
    for aa, pK in IP.negative_pKs.items():
        if aa in q:
            q[aa] -= 1.0 / (10 ** (pK - CHARGE_PH) + 1.0)
    return q


#: Per-residue Solubility-Weighted Index values (Bhandari, Gardner & Lim,
#: Bioinformatics 2020, 36(18):4691-4698, doi:10.1093/bioinformatics/btaa578), as
#: published by the authors' own SoDoPE FAQ (https://tisigner.otago.ac.nz/sodope/faq).
#: SWI is the arithmetic *mean* of these over the sequence, so it already has the
#: `sum_a f(a)*w(a)` form `_composition_decomposition` needs — unlike the instability
#: index, it decomposes exactly. The authors additionally map that mean to a solubility
#: probability with a logistic (A=81.0581, B=-62.7775); we steer and report the mean
#: itself, which is monotone in that probability and does not compress both tails.
SWI_WEIGHTS: Dict[str, float] = {
    "A": 0.84, "R": 0.77, "N": 0.86, "D": 0.91, "C": 0.52,
    "Q": 0.79, "E": 0.99, "G": 0.80, "H": 0.89, "I": 0.68,
    "L": 0.66, "K": 0.93, "M": 0.63, "F": 0.58, "P": 0.82,
    "S": 0.74, "T": 0.81, "W": 0.64, "Y": 0.61, "V": 0.74,
}

#: The seven residues whose summed frequency tracks prokaryotic optimal growth
#: temperature at R=0.93 (Zeldovich, Berezovsky & Shakhnovich, arXiv:q-bio/0607004;
#: PLoS Comput Biol 2007 3(3):e52). Preferred over the aliphatic index (Ikai 1980)
#: because the latter's weight vector correlates +0.70 with Kyte-Doolittle across the 20
#: residues — i.e. it is largely GRAVY relabelled — against IVYWREL's +0.21. Measured on
#: 80 natural UniRef50 proteins the resulting score correlates +0.22 with GRAVY, +0.30
#: with charge and +0.45 with the instability index, and -0.04 with length: a genuinely
#: new axis rather than a fourth view of hydrophobicity.
IVYWREL: frozenset = frozenset("IVYWREL")


def _solubility_beta() -> float:
    """OLS slope of the SWI weights on the Kyte-Doolittle weights, over the 20 residues.

    Raw SWI is largely hydrophobicity with the sign flipped: on 80 natural UniRef50
    proteins r(SWI, GRAVY) = -0.855, so diff-of-means built on raw-SWI quartiles would
    mostly re-steer GRAVY and the specificity matrix would have no interpretable
    solubility row at all. Subtracting this slope's worth of KD removes the component of
    SWI that hydrophobicity already explains, leaving *solubility beyond hydrophobicity*;
    on the same 80 proteins the residual correlates only -0.096 with GRAVY.

    Fitted in WEIGHT space (20 residues, no sequence data) rather than on a sequence
    sample, so the property's definition cannot shift with which proteins were drawn.
    That costs nothing: fitting on those 80 sequences instead gives -0.0298 against this
    -0.0281, so the data-free projection and the empirical one agree to ~5%.

    The consequence to keep in mind when reading results: this is NOT the published SWI,
    and its absolute value is not a solubility probability. It is an axis, reported in
    its own units, whose sign still means "more soluble".
    """
    kd = _kd_table()
    aa = sorted(CANONICAL_AA)
    xs = [kd[a] for a in aa]
    ys = [SWI_WEIGHTS[a] for a in aa]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    return sxy / sxx


@lru_cache(maxsize=1)
def solubility_weights() -> Dict[str, float]:
    """SWI weights with the hydrophobicity-parallel component removed. Do not mutate."""
    kd = _kd_table()
    beta = _solubility_beta()
    return {a: SWI_WEIGHTS[a] - beta * kd[a] for a in sorted(CANONICAL_AA)}


@lru_cache(maxsize=1)
def _thermostability_weights() -> Dict[str, float]:
    return {a: (1.0 if a in IVYWREL else 0.0) for a in sorted(CANONICAL_AA)}


def _composition_decomposition(before: Sequence[str], after: Sequence[str],
                               weights: Dict[str, float]) -> List[Tuple[str, float]]:
    """For a score of the form sum_a f(a)*w(a): each residue's contribution to the change."""
    f0, f1 = _aa_frequencies(before), _aa_frequencies(after)
    return sorted(((a, (f1[a] - f0[a]) * weights.get(a, 0.0)) for a in sorted(CANONICAL_AA)),
                  key=lambda t: -abs(t[1]))


def gravy_decomposition(before: Sequence[str], after: Sequence[str]) -> List[Tuple[str, float]]:
    return _composition_decomposition(before, after, _kd_table())


def charge_decomposition(before: Sequence[str], after: Sequence[str]) -> List[Tuple[str, float]]:
    return _composition_decomposition(before, after, _charge_table())


def thermostability_decomposition(before: Sequence[str], after: Sequence[str]
                                  ) -> List[Tuple[str, float]]:
    return _composition_decomposition(before, after, _thermostability_weights())


def solubility_decomposition(before: Sequence[str], after: Sequence[str]
                             ) -> List[Tuple[str, float]]:
    return _composition_decomposition(before, after, solubility_weights())


def instability_decomposition(before: Sequence[str], after: Sequence[str],
                              top_k: Optional[int] = None) -> List[Tuple[str, float]]:
    """Per-DIPEPTIDE contributions, largest absolute change first.

    The instability index is 10/L * sum over adjacent pairs of DIWV, so it is *not* a
    function of composition alone; the components here are dipeptides, and there are up to
    400 of them. Returns all by default so the contributions sum to the actual change —
    callers truncate for display.
    """
    from Bio.SeqUtils import ProtParamData

    diwv = ProtParamData.DIWV

    def weighted(seqs: Sequence[str]) -> Dict[str, float]:
        acc: Dict[str, float] = {}
        n = 0
        for s in seqs:
            for i in range(len(s) - 1):
                d = s[i:i + 2]
                acc[d] = acc.get(d, 0.0) + 10.0 * diwv[s[i]][s[i + 1]] / len(s)
            n += 1
        return {d: v / max(n, 1) for d, v in acc.items()}

    w0, w1 = weighted(before), weighted(after)
    diffs = [(d, w1.get(d, 0.0) - w0.get(d, 0.0)) for d in sorted(set(w0) | set(w1))]
    ranked = sorted(diffs, key=lambda t: -abs(t[1]))
    return ranked[:top_k] if top_k else ranked


# --------------------------------------------------------------------------- #
#  The registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SteeringProperty:
    key: str
    leaf: str            # run-directory suffix: steering_diffmean_<leaf>
    label: str           # axis / prose label, e.g. "hydrophobicity (GRAVY)"
    unit: str            # short unit for a delta, e.g. "GRAVY"
    score: Callable[[str], float]
    high_name: str       # what the top quartile is, e.g. "hydrophobic"
    low_name: str        # what the bottom quartile is, e.g. "hydrophilic"
    #: (before, after) -> [(component, contribution)], most-changed first
    decompose: Callable[[Sequence[str], Sequence[str]], List[Tuple[str, float]]]
    #: True when `score` is exactly sum_a frequency(a) * weight(a)
    compositional: bool
    fmt: str = "+.3f"

    @property
    def delta_label(self) -> str:
        return f"Δ{self.unit}"


PROPERTIES: Dict[str, SteeringProperty] = {
    "gravy": SteeringProperty(
        key="gravy", leaf="hydro", label="hydrophobicity (GRAVY)", unit="GRAVY",
        score=gravy_score, high_name="hydrophobic", low_name="hydrophilic",
        decompose=gravy_decomposition, compositional=True, fmt="+.3f"),
    "charge": SteeringProperty(
        key="charge", leaf="charge", label=f"net charge per residue (pH {CHARGE_PH:g})",
        unit="charge/residue", score=charge_score,
        high_name="cationic", low_name="anionic",
        decompose=charge_decomposition, compositional=True, fmt="+.4f"),
    "instability": SteeringProperty(
        key="instability", leaf="instability", label="instability index (Guruprasad)",
        unit="instability index", score=instability_score,
        high_name="unstable", low_name="stable",
        decompose=instability_decomposition, compositional=False, fmt="+.2f"),
    "thermostability": SteeringProperty(
        key="thermostability", leaf="thermo", label="thermostability (IVYWREL fraction)",
        unit="IVYWREL fraction", score=thermostability_score,
        high_name="thermophile-like", low_name="mesophile-like",
        decompose=thermostability_decomposition, compositional=True, fmt="+.4f"),
    "solubility": SteeringProperty(
        key="solubility", leaf="solub",
        label="solubility (SWI, hydrophobicity-orthogonalized)", unit="SWI residual",
        score=solubility_score, high_name="soluble", low_name="aggregation-prone",
        decompose=solubility_decomposition, compositional=True, fmt="+.4f"),
}

#: Order used for CSV columns and the specificity matrix.
PROPERTY_KEYS: List[str] = ["gravy", "charge", "instability",
                            "thermostability", "solubility"]

#: The three properties EVERY run since the all-property generalization records. Runs
#: predating thermostability/solubility carry only these, so analyses that need to read
#: an existing run must require this subset and treat the rest as optional — see
#: `measured_property_keys`.
LEGACY_PROPERTY_KEYS: List[str] = ["gravy", "charge", "instability"]


def get_property(key: str) -> SteeringProperty:
    if key not in PROPERTIES:
        raise KeyError(f"unknown steering property {key!r}; choose from {sorted(PROPERTIES)}")
    return PROPERTIES[key]


def score_all(seq: str) -> Dict[str, float]:
    """Every steerable property plus net charge, for one sequence.

    Computed on every generation regardless of which property was steered — the
    off-target columns are what turn three separate experiments into a specificity
    matrix. Returns {} for sequences with non-canonical residues (the scales are
    undefined there); the generation loop only ever emits canonical residues, so this
    only guards externally-supplied sequences.
    """
    seq = seq.strip().upper()
    if not seq or not set(seq) <= CANONICAL_AA:
        return {}
    pa = _pa(seq)
    q = float(pa.charge_at_pH(CHARGE_PH))
    return {"gravy": float(pa.gravy()),
            "charge": q / len(seq),
            "instability": float(pa.instability_index()),
            "thermostability": thermostability_score(seq),
            "solubility": solubility_score(seq),
            "net_charge": q}


#: Column names `score_all` fills, in CSV order.
SCORE_ALL_KEYS: List[str] = PROPERTY_KEYS + ["net_charge"]


def measured_property_keys(row: Optional[dict]) -> List[str]:
    """Which registered properties a run CSV actually recorded, in `PROPERTY_KEYS` order.

    Adding a property to the registry must not retro-invalidate finished runs: every Exp
    B run before thermostability/solubility existed has only the three
    `LEGACY_PROPERTY_KEYS` delta columns, and those runs are the paper's measured
    results. Analyses therefore read their columns from the CSV instead of assuming the
    registry, and the specificity matrix they build is as wide as the data — not as wide
    as the registry, which would silently fill a fifth of it with None.
    """
    if not row:
        return list(PROPERTY_KEYS)
    return [k for k in PROPERTY_KEYS if f"delta_{k}" in row]


# --------------------------------------------------------------------------- #
#  Reading a finished run — shared by every analysis/plot script
# --------------------------------------------------------------------------- #
#: Exp B run CSVs before the generalization were always `expB_diffmean_gravy.csv` and
#: carried `delta_gravy` as the steered effect; both are still read transparently.
LEGACY_CSV = "expB_diffmean_gravy.csv"


def find_run_csv(run_dir) -> Path:
    """The one `expB_diffmean_<property>.csv` in `run_dir` (Exp A's CSV as a fallback)."""
    run_dir = Path(run_dir)
    hits = sorted(run_dir.glob("expB_diffmean_*.csv"))
    if len(hits) > 1:
        raise ValueError(f"{run_dir} holds {len(hits)} Exp B CSVs ({[h.name for h in hits]}); "
                         "a run steers one property — point --run-dir at a single run")
    if hits:
        return hits[0]
    for name in (LEGACY_CSV, "expA_sae_zincfinger.csv"):
        if (run_dir / name).exists():
            return run_dir / name
    raise FileNotFoundError(f"no steering CSV in {run_dir}")


def find_contrast_json(run_dir, prop_key: Optional[str] = None) -> Optional[Path]:
    """`<property>_contrast.json` in `run_dir`, or the legacy `gravy_contrast.json`."""
    run_dir = Path(run_dir)
    if prop_key:
        p = run_dir / f"{prop_key}_contrast.json"
        if p.exists():
            return p
    hits = sorted(run_dir.glob("*_contrast.json"))
    return hits[0] if hits else None


def run_property(rows: Sequence[dict], csv_path=None) -> SteeringProperty:
    """Which property a finished run steered.

    Prefers the `property` column, falls back to the CSV filename, and finally to GRAVY —
    which is right for every run written before the other two properties existed.
    """
    for r in rows:
        key = (r.get("property") or "").strip()
        if key:
            return get_property(key)
    if csv_path is not None:
        stem = str(csv_path).rsplit("expB_diffmean_", 1)
        if len(stem) == 2:
            key = stem[1].rsplit(".csv", 1)[0]
            if key in PROPERTIES:
                return get_property(key)
    return get_property("gravy")


# --------------------------------------------------------------------------- #
#  The degeneracy gate — ONE definition
# --------------------------------------------------------------------------- #
#: Thresholds for `is_degenerate_sequence`. These are load-bearing: the gate, not any
#: naturalness metric, is what keeps non-proteins out of every effect estimate (both
#: pLDDT and pseudo-perplexity rate poly-Leu/Val junk ABOVE our own clean output —
#: docs/steering_history.md §13.3). They are calibrated against real proteins: applied to
#: the 80 natural held-out UniRef50 starts the runs begin from, they reject 3.8%, against
#: 2.9% of our own generations, so the gate is not tuned to target our failure mode.
#:
#: `min_homopolymer_run` is 12 rather than 8 because 8 rejected an otherwise ordinary
#: natural protein with a run of 9; natural runs here have median 3 and p95 5.1.
#:
#: Do NOT tighten this on local complexity: complexity is affected by the treatment, so a
#: complexity cut removes the successfully-steered sequences (§13.4).
GATE_MIN_UNIQUE_AA = 8
GATE_MIN_HOMOPOLYMER_RUN = 12
GATE_MAX_SINGLE_AA_FRACTION = 0.30


def max_homopolymer_run(seq: str) -> int:
    best = run = 1 if seq else 0
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, run)
    return best


def is_degenerate_sequence(seq: str) -> bool:
    """Does this generation collapse into low-complexity repeats?

    Sequence-only, so it works on a raw string, a run CSV row, or a natural protein
    without any of them having to agree on column names. `is_degenerate_row` is the
    thin wrapper for CSV rows, which carry the two counts precomputed.
    """
    if not seq:
        return True
    if max(Counter(seq).values()) / len(seq) >= GATE_MAX_SINGLE_AA_FRACTION:
        return True
    return (len(set(seq)) <= GATE_MIN_UNIQUE_AA
            or max_homopolymer_run(seq) >= GATE_MIN_HOMOPOLYMER_RUN)


def is_degenerate_row(row: dict) -> bool:
    """`is_degenerate_sequence` for a run CSV row, using its precomputed counts when
    present so a large analysis does not re-scan every sequence.

    Every analysis script must go through this. The gate had seven independent copies at
    one point and one of them had drifted to `min_homopolymer_run=8`, so that script
    silently analysed a smaller row set than the summary.json numbers it printed beside.
    """
    seq = row.get("sequence") or ""
    if seq and max(Counter(seq).values()) / len(seq) >= GATE_MAX_SINGLE_AA_FRACTION:
        return True
    uniq = row.get("unique_aa_count")
    hom = row.get("max_homopolymer_run")
    if uniq in (None, "") or hom in (None, ""):
        return is_degenerate_sequence(seq)
    return (int(float(uniq)) <= GATE_MIN_UNIQUE_AA
            or int(float(hom)) >= GATE_MIN_HOMOPOLYMER_RUN)


def resolve_contrast(run_dir, prop_key: str, override: Optional[str] = None) -> dict:
    """The contrast a run used, wherever it lives.

    A multi-property build writes one shared contrast per property OUTSIDE any single run
    dir, and the runs are pointed at it with `--contrast`, so globbing the run dir finds
    nothing. Resolution order: explicit override, the path the run recorded in its own
    summary.json, then the run dir (single-property runs that built it inline).

    Returns {} rather than raising, so a caller that only needs the optional parts of a
    contrast (a natural-sequence reference, say) can degrade instead of dying.
    """
    import json

    run_dir = Path(run_dir)
    if override:
        return json.loads(Path(override).read_text())
    summary = run_dir / "metrics" / "summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())
        recorded = s.get("contrast_path")
        if recorded and Path(recorded).exists():
            return json.loads(Path(recorded).read_text())
        if s.get("contrast_pool_property_stats"):
            return {"pool_property_stats": s["contrast_pool_property_stats"],
                    "natural_correlations": s.get("contrast_natural_correlations")}
    local = find_contrast_json(run_dir, prop_key)
    return json.loads(local.read_text()) if local else {}


def row_delta(row: dict) -> float:
    """The steered property's change for one generated sequence.

    `delta_prop` is the generic column; `delta_gravy` is what pre-generalization runs
    wrote, where it was the steered delta by construction.
    """
    v = row.get("delta_prop")
    if v is None or v == "":
        v = row["delta_gravy"]
    return float(v)


# ---------------------------------------------------------------------------------------
# Per-arm readers for Exp B run directories. Moved here from
# scripts/adhoc_property_axis_hre.py (2026-12-21) because eleven plots and three analyses
# import them; one definition per thing.
# ---------------------------------------------------------------------------------------

#: (property key, out-dir infix, CSV suffix). The leaf infix is NOT the property key for
#: gravy -- its runs are named `hydro` -- which is why this mapping is explicit.
PROPS = [("gravy", "hydro", "gravy"),
         ("charge", "charge", "charge"),
         ("instability", "instability", "instability")]


def load_prop(run_dir: str, csv_suffix: str, corrected: bool,
              gate: bool = True):
    """One run's rows for one arm, folding joined on sample_id; None if the CSV is absent.

    `gate=False` keeps the degenerate rows. It exists because §13 finding 6 requires
    effects to be quoted gated AND ungated; it is not a way to analyse ungated output
    silently. The gate itself still comes from `is_degenerate_row` and nowhere else.
    """
    import os
    import pandas as pd
    csv = f"{run_dir}/expB_diffmean_{csv_suffix}.csv"
    if not os.path.exists(csv):
        return None
    d = pd.read_csv(csv)
    fold = f"{run_dir}/fold_confidence.csv"
    if os.path.exists(fold):
        f = pd.read_csv(fold)[["sample_id", "plddt", "ptm"]]
        d = (d.drop(columns=[c for c in ("plddt", "ptm") if c in d.columns])
              .merge(f, on="sample_id", how="left"))
    if gate:
        d = d[~d.apply(is_degenerate_row, axis=1)]
    return d[d["corrected"] == corrected]


def per_init_prop(d):
    """Per (direction, init): signed attributable property gain + absolute pLDDT/pTM.

    `delta_prop` rather than `delta_gravy`, so the same code reads all three properties.
    Efficacy is alpha=5 minus that init's own alpha=0 row, signed by direction.
    """
    import pandas as pd
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        a5 = s[s["alpha"] == 5.0].set_index("init_sequence_id")
        a0 = s[s["alpha"] == 0.0].set_index("init_sequence_id")
        for init in a5.index.intersection(a0.index):
            out.append({"init": f"{direction}:{init}",
                        "eff": sign * (a5.loc[init, "delta_prop"]
                                       - a0.loc[init, "delta_prop"]),
                        "plddt": a5.loc[init, "plddt"],
                        "ptm": a5.loc[init, "ptm"]})
    return pd.DataFrame(out).set_index("init")
