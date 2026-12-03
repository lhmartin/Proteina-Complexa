"""Resizing a CDR by splicing designed positions into the binder axis.

Origin-1 varies HCDR3 over 8-26 residues and LCDR3 over 8-10 as part of its
design specifications.  Nothing in this model fixes a loop length -- the
framework axis is COMPACTED, so designed positions are just binder positions
where framework_residue_mask is False, and their count is ours to choose.
These tests pin the invariants that make that true, using a synthetic batch
so they run without the dataset.
"""

import numpy as np
import pytest
import torch

from script_utils.origin1.cdr_length import BINDER_AXIS, loop_span, set_cdr_length


def make_batch(n_h=20, n_l=18, h3=(12, 5), l3=(8, 4)):
    """A minimal paired-Fv conditioning batch: H then L on the binder axis.

    h3/l3 are (start within chain, length) for the CDR3 of each chain; every
    other position is framework.
    """
    n = n_h + n_l
    cdr = np.zeros(n, dtype=np.int64)
    ch = np.zeros(n, dtype=np.int64)
    ch[n_h:] = 1
    cdr[h3[0]:h3[0] + h3[1]] = 3
    cdr[n_h + l3[0]: n_h + l3[0] + l3[1]] = 3
    fw = cdr == 0
    idx = np.concatenate([np.arange(1, n_h + 1), np.arange(501, 501 + n_l)])

    b = {
        "framework_cdr_id": torch.tensor(cdr)[None],
        "framework_chain_full": torch.tensor(ch)[None],
        "framework_residue_mask": torch.tensor(fw)[None],
        "framework_is_antibody": torch.ones(1, n, dtype=torch.bool),
        "chains": torch.tensor(ch)[None],
        "mask": torch.ones(1, n, dtype=torch.bool),
        "residue_pdb_idx": torch.tensor(idx)[None],
        "residue_type": torch.arange(n)[None] % 20,
        "coords_nm": torch.randn(1, n, 37, 3),
        "coords": torch.randn(1, n, 37, 3),
        "coord_mask": torch.ones(1, n, 37, dtype=torch.bool),
        "rotations_gt": torch.eye(3).repeat(1, n, 1, 1),
        "seq_pos": torch.arange(n)[None, :, None],
        "contact": torch.zeros(1, n, 4),
        "contact_mask": torch.zeros(1, n, dtype=torch.bool),
        "hotspot_mask": torch.zeros(1, n),
        "chain_breaks_per_residue": torch.zeros(1, n, dtype=torch.bool),
        "nres": n,
        "binder_residue_count": torch.tensor([n]),
        # the compacted framework axis: unchanged by any CDR resize
        "seq_framework": torch.zeros(1, int(fw.sum()), dtype=torch.long),
        "framework_chain": torch.zeros(1, int(fw.sum()), dtype=torch.long),
        "n_framework": int(fw.sum()),
    }
    return b


def test_loop_span_finds_the_cdr():
    b = make_batch()
    assert loop_span(b, "H3") == (12, 17)
    assert loop_span(b, "L3") == (28, 32)


@pytest.mark.parametrize("new_len", [8, 11, 12, 13, 20, 26])
def test_h3_resizes_to_the_requested_length(new_len):
    b = make_batch()
    out = set_cdr_length(b, "H3", new_len)
    lo, hi = loop_span(out, "H3")
    assert hi - lo == new_len


def test_framework_axis_is_untouched_by_a_resize():
    # The whole premise: the framework is compacted, so inserting DESIGNED
    # positions cannot change it.  If this fails, seq_framework and the
    # binder axis disagree and the conditioning is silently corrupt.
    b = make_batch()
    out = set_cdr_length(b, "H3", 26)
    assert out["seq_framework"].shape == b["seq_framework"].shape
    assert out["n_framework"] == b["n_framework"]
    assert int(out["framework_residue_mask"].sum()) == int(b["framework_residue_mask"].sum())


def test_every_binder_axis_tensor_keeps_a_consistent_length():
    b = make_batch()
    lo0, hi0 = loop_span(b, "H3")
    out = set_cdr_length(b, "H3", 19)
    n = out["mask"].shape[1]
    assert n == b["mask"].shape[1] + (19 - (hi0 - lo0))
    for k in BINDER_AXIS:
        if k in out and torch.is_tensor(out[k]):
            assert out[k].shape[1] == n, f"{k} has length {out[k].shape[1]}, expected {n}"
    assert out["nres"] == n
    assert int(out["binder_residue_count"][0]) == n


def test_residue_numbering_stays_consecutive_per_chain():
    # rel_seq_sep bins residue_pdb_idx[i] - residue_pdb_idx[j] with no chain
    # term, so a gap or duplicate here silently changes the loop's internal
    # geometry -- and the per-chain offset must survive.
    b = make_batch()
    out = set_cdr_length(b, "H3", 22)
    idx = out["residue_pdb_idx"][0].numpy()
    ch = out["chains"][0].numpy()
    for c in np.unique(ch):
        sub = idx[ch == c]
        assert (np.diff(sub) == 1).all(), f"chain {c} numbering not consecutive: {sub}"
    assert idx[ch == 0].min() == 1       # H keeps its base
    assert idx[ch == 1].min() == 501     # L keeps ChainIndexOffsetTransform's offset


def test_spliced_positions_are_designed_not_framework():
    b = make_batch()
    out = set_cdr_length(b, "H3", 20)
    lo, hi = loop_span(out, "H3")
    assert not out["framework_residue_mask"][0, lo:hi].any()
    assert (out["framework_cdr_id"][0, lo:hi] == 3).all()
    assert (out["framework_chain_full"][0, lo:hi] == 0).all()
    assert out["mask"][0, lo:hi].all()


def test_shrinking_keeps_the_other_loop_intact():
    b = make_batch()
    lo0, hi0 = loop_span(b, "H3")
    out = set_cdr_length(b, "H3", 8)
    assert loop_span(out, "H3") == (12, 20)
    lo, hi = loop_span(out, "L3")
    assert hi - lo == 4          # L3 unchanged in length
    assert out["mask"].shape[1] == b["mask"].shape[1] + (8 - (hi0 - lo0))


def test_resizing_is_idempotent_at_the_current_length():
    b = make_batch()
    out = set_cdr_length(b, "H3", 5)
    assert out["mask"].shape[1] == b["mask"].shape[1]
    assert loop_span(out, "H3") == loop_span(b, "H3")


def test_l3_resize_does_not_disturb_h3():
    b = make_batch()
    out = set_cdr_length(b, "L3", 10)
    assert loop_span(out, "H3") == loop_span(b, "H3")
    lo, hi = loop_span(out, "L3")
    assert hi - lo == 10


def test_missing_loop_raises():
    b = make_batch()
    with pytest.raises(ValueError):
        set_cdr_length(b, "L1", 10)
