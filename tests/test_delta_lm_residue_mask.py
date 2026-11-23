"""Delta LM Loss replaces residue rows only: never CLS, EOS or padding."""
import torch

from glp_plm.eval.loss_recovered import residue_mask


def test_residue_mask_excludes_special_and_padding():
    # lengths 5 and 3 (incl. CLS+EOS), padded to 6
    attn = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
    m = residue_mask(attn)
    assert m.tolist() == [[False, True, True, True, False, False],
                          [False, True, False, False, False, False]]
