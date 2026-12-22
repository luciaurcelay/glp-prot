"""SparseAnnotationStore / ConceptVocab: npz + tsv inputs, vocab tokenization."""

import numpy as np
import pytest
import torch

from glp_plm.data.paired_dataset import ConceptVocab, SparseAnnotationStore


CONCEPTS_TSV = (
    "index\tname\tcategory\tcount\ttotal\taliases\n"
    "407\tDomain_LDL-receptor class A\tDomain\t308\t12000\tDomain_LDL-receptor class A;Domain_LDL A 1\n"
    "411\tBinding site_Fe-coproporphyrin III\tBinding site\t305\t370\t\n"
)


@pytest.fixture()
def vocab(tmp_path):
    p = tmp_path / "concepts.tsv"
    p.write_text(CONCEPTS_TSV)
    return ConceptVocab.from_tsv(p)


# ---- vocab -----------------------------------------------------------------

def test_vocab_maps_names_and_aliases(vocab):
    assert vocab.name_to_idx["Domain_LDL-receptor class A"] == 407
    assert vocab.name_to_idx["Domain_LDL A 1"] == 407      # alias -> same index
    assert vocab.name_to_idx["Binding site_Fe-coproporphyrin III"] == 411


def test_vocab_inverse(vocab):
    assert vocab.idx_to_name[407] == "Domain_LDL-receptor class A"
    assert vocab.n_concepts == 412


def test_vocab_skips_header_and_blank_lines(tmp_path):
    p = tmp_path / "concepts.tsv"
    p.write_text(CONCEPTS_TSV + "\n")
    v = ConceptVocab.from_tsv(p)
    assert v.name_to_idx["Binding site_Fe-coproporphyrin III"] == 411


# ---- npz inputs -------------------------------------------------------------

def _csr_npz(path, indptr, indices):
    np.savez(path, indptr=np.asarray(indptr, dtype=np.int64),
             indices=np.asarray(indices, dtype=np.int32))


def test_npz_integer_csr(vocab, tmp_path):
    p = tmp_path / "labels.npz"
    _csr_npz(p, [0, 2, 3], [407, 411, 407])
    s = SparseAnnotationStore(p, vocab=vocab)
    assert len(s) == 2
    assert s.n_concepts == 412               # from vocab (no shape key)
    assert [r.tolist() for r in s.rows([0, 1])] == [[407, 411], [407]]


def test_npz_string_csr_tokenized_and_inverse(vocab, tmp_path):
    p = tmp_path / "labels.npz"
    np.savez(p, indptr=np.array([0, 2, 2, 3], dtype=np.int64),
             indices=np.array(["Domain_LDL-receptor class A",
                               "No such concept",
                               "Domain_LDL A 1"], dtype=object))
    s = SparseAnnotationStore(p, vocab=vocab)
    assert len(s) == 3
    assert s.rows([0])[0].tolist() == [407]          # unknown name dropped
    assert s.rows([1])[0].tolist() == []             # row became empty
    assert s.rows([2])[0].tolist() == [407]          # alias tokenizes to 407
    assert s.n_unknown == 1
    assert s.name_for_index(411) == "Binding site_Fe-coproporphyrin III"
    assert s.name_for_index(999) == "<concept 999>"


def test_npz_per_row_object_array(vocab, tmp_path):
    p = tmp_path / "labels.npz"
    np.savez(p, labels=np.array([
        np.array(["Binding site_Fe-coproporphyrin III"]),
        np.array([], dtype=object),
        np.array(["Domain_LDL A 1", "Domain_LDL-receptor class A"]),
    ], dtype=object))
    s = SparseAnnotationStore(p, vocab=vocab)
    assert len(s) == 3
    assert s.rows([0])[0].tolist() == [411]
    assert s.rows([1])[0].tolist() == []
    assert s.rows([2])[0].tolist() == [407, 407]     # alias + canonical, both kept


def test_npz_strings_without_vocab_raise(tmp_path):
    p = tmp_path / "labels.npz"
    np.savez(p, indptr=np.array([0, 1], dtype=np.int64),
             indices=np.array(["some name"], dtype=object))
    with pytest.raises(ValueError, match="no vocab was given"):
        SparseAnnotationStore(p)


def test_npz_unrecognized_keys_raise(tmp_path):
    p = tmp_path / "labels.npz"
    np.savez(p, a=np.arange(3), b=np.arange(3))
    with pytest.raises(ValueError, match="unrecognized annotations npz"):
        SparseAnnotationStore(p)


# ---- tsv inputs -------------------------------------------------------------

def test_tsv_with_names_and_header(vocab, tmp_path):
    p = tmp_path / "pool.tsv"
    name407 = vocab.idx_to_name[407]      # "Domain_LDL-receptor class A"
    name411 = vocab.idx_to_name[411]      # "Binding site_Fe-coproporphyrin III"
    p.write_text(
        "name\tcategory\n"
        f"{name407}\t{name411}\n"
        "\n"                                            # empty row = no concepts
        "Domain_LDL A 1\n"                    # alias of 407 (from concepts tsv)
    )
    s = SparseAnnotationStore(p, vocab=vocab)
    assert len(s) == 3
    assert s.rows([0])[0].tolist() == [407, 411]
    assert s.rows([1])[0].tolist() == []
    assert s.rows([2])[0].tolist() == [407]
    # sidecars written, so a second open skips the parse
    assert s.meta_path.exists()
    s2 = SparseAnnotationStore(p, vocab=vocab)
    assert len(s2) == 3


def test_tsv_legacy_integer_format_still_works(tmp_path):
    p = tmp_path / "pool.tsv"
    p.write_text("12\t407\n88\t91\t1024:1\n")
    s = SparseAnnotationStore(p)                       # no vocab
    assert s.rows([0])[0].tolist() == [12, 407]
    assert s.rows([1])[0].tolist() == [88, 91, 1024]
    assert s.n_concepts == 1025
    assert s.name_for_index(407) == "407"              # no vocab: identity fallback


# ---- tokenize_annotations (mask-token padding) ------------------------------

from glp_plm.train.crossfm_trainer import tokenize_annotations  # noqa: E402


def test_tokenize_pads_ragged_rows_with_mask_token():
    rows = [np.array([43, 4, 129], dtype=np.int32),          # 3 concepts
            np.array([99, 91, 1, 43, 29, 21, 299, 2, 73], dtype=np.int32),  # 9
            np.array([], dtype=np.int32)]                     # none
    toks = tokenize_annotations(rows, context_len=4, mask_token_id=1000)
    assert toks.dtype == torch.long
    assert toks.tolist() == [[43, 4, 129, 1000],
                             [99, 91, 1, 43],                  # truncated to context_len
                             [1000, 1000, 1000, 1000]]         # all-mask row


def test_tokenize_dummy_strings_become_all_mask_rows():
    toks = tokenize_annotations(["none", "none"], context_len=3, mask_token_id=7)
    assert toks.tolist() == [[7, 7, 7], [7, 7, 7]]


def test_tokenize_tensor_passes_through():
    t = torch.zeros((2, 5), dtype=torch.long)
    out = tokenize_annotations(t, context_len=5, mask_token_id=7)
    assert torch.is_tensor(out) and out.shape == (2, 5)


def test_npz_bytes_strings_are_decoded_and_matched(vocab, tmp_path):
    # scipy/pandas save string arrays as dtype 'S' (bytes) — the vocab keys are
    # str, so without a decode step every lookup would silently miss.
    p = tmp_path / "labels.npz"
    np.savez(p, indptr=np.array([0, 2, 3], dtype=np.int64),
             indices=np.array([b"Domain_LDL-receptor class A",
                               b"Binding site_Fe-coproporphyrin III",
                               b"Domain_LDL A 1"]))
    s = SparseAnnotationStore(p, vocab=vocab)
    assert s.rows([0])[0].tolist() == [407, 411]
    assert s.rows([1])[0].tolist() == [407]
    assert s.n_unknown == 0


def test_tokenize_mixed_object_array(vocab):
    names = np.array(["Domain_LDL A 1", b"Binding site_Fe-coproporphyrin III"],
                     dtype=object)
    tok = vocab.tokenize(names)
    assert tok.tolist() == [407, 411]


# ---- skip_empty_annotations filter ------------------------------------------

from glp_plm.data.activation_store import ActivationStore  # noqa: E402
from glp_plm.data.paired_dataset import PairedDataset  # noqa: E402


@pytest.fixture()
def paired(tmp_path, vocab):
    store = ActivationStore(tmp_path / "store", d=4, dtype="float16")
    store.write([np.arange(12, dtype=np.float32).reshape(3, 4)], max_rows=3)
    np.savez(tmp_path / "labels.npz",
             indptr=np.array([0, 1, 1, 3], dtype=np.int64),
             indices=np.array([0, 1, 1], dtype=np.int32))   # rows 0, (empty), 2
    return tmp_path


def test_paired_keep_all_rows(paired):
    ds = PairedDataset(paired / "store", paired / "labels.npz", d=4, vocab=None)
    assert len(ds) == 3
    assert ds[1][1][0].tolist() == []          # row 1 is empty (kept by default)


def test_paired_skip_empty_rows(paired):
    ds = PairedDataset(paired / "store", paired / "labels.npz", d=4, vocab=None,
                       skip_empty=True)
    assert len(ds) == 2                        # empty row dropped
    z, ann = ds[torch.tensor([0, 1])]
    assert z.shape == (2, 4)
    assert [a.tolist() for a in ann] == [[0], [1, 1]]  # rows 0 and 2, remapped
    assert ds.keep.tolist() == [0, 2]
