"""`DropNonStandardTargetResiduesTransform`: keep the antigen inside the alphabet.

The target sequence feature one-hots `seq_target` into 20 classes, so a UNK
(21) or an atomize token (`<A>` = 32, `<G>` = 33) in the antigen takes the run
down with a device-side assert that names no field, no value and no example.

The reason this is a transform rather than a pre-flight check is the reason
the first two scans missed it: the antigen crop is random, so whether such a
token lands in the crop changes every epoch.  All 125 training examples
scanned clean by index, and training died at step 42 on a 60-residue crop
holding one `<A>`.

    pytest tests/test_drop_nonstandard_target.py -v
"""

from __future__ import annotations

import pytest
import torch

from proteinfoundation.datasets.transforms import Data
from proteinfoundation.datasets.antibody_transforms import (  # noqa: E402
    DropNonStandardTargetResiduesTransform,
)

ATOMIZE = 32  # '<A>' in the loader's encoding
UNK = 21


def make_target(seq, n_extra_binder=7):
    """A graph with target arrays of matching length, plus binder arrays."""
    n = len(seq)
    seq = torch.tensor(seq, dtype=torch.long)
    return Data(
        seq_target=seq,
        seq_target_mask=torch.ones(n, dtype=torch.bool),
        x_target=torch.arange(n * 37 * 3, dtype=torch.float32).reshape(n, 37, 3),
        target_mask=torch.ones(n, 37, dtype=torch.bool),
        target_chains=torch.zeros(n, dtype=torch.long),
        target_pdb_idx=torch.arange(1, n + 1, dtype=torch.long),
        target_hotspot_mask=torch.zeros(n, dtype=torch.bool),
        target_residue_count=torch.tensor(n),
        # Binder-side arrays must survive untouched.
        residue_type=torch.zeros(n_extra_binder, dtype=torch.long),
        chains=torch.zeros(n_extra_binder, dtype=torch.long),
    )


def test_a_clean_antigen_is_untouched():
    g = make_target([0, 5, 19, 3])
    out = DropNonStandardTargetResiduesTransform()(g)
    assert out.seq_target.tolist() == [0, 5, 19, 3]
    assert out.x_target.shape[0] == 4


def test_the_atomize_token_is_dropped():
    # The real failure: one <A> among otherwise valid residues.
    g = make_target([0, 5, ATOMIZE, 19])
    out = DropNonStandardTargetResiduesTransform(warn=False)(g)
    assert out.seq_target.tolist() == [0, 5, 19]
    assert int(out.seq_target.max()) <= 19


def test_unk_is_dropped_too():
    g = make_target([1, UNK, 2])
    out = DropNonStandardTargetResiduesTransform(warn=False)(g)
    assert out.seq_target.tolist() == [1, 2]


def test_every_target_array_is_subset_consistently():
    # A mismatch here would misalign the antigen's coordinates from its
    # sequence, which no metric would catch and every antigen number would
    # silently be wrong.
    g = make_target([0, ATOMIZE, 7, UNK, 11])
    before_x = g.x_target.clone()
    out = DropNonStandardTargetResiduesTransform(warn=False)(g)
    keep = [0, 2, 4]
    assert out.seq_target.tolist() == [0, 7, 11]
    for name in ("x_target", "target_mask", "target_chains", "target_pdb_idx",
                 "target_hotspot_mask", "seq_target_mask"):
        assert getattr(out, name).shape[0] == 3, name
    assert torch.equal(out.x_target, before_x[keep])
    assert out.target_pdb_idx.tolist() == [1, 3, 5]


def test_the_count_is_updated():
    g = make_target([0, ATOMIZE, 7])
    out = DropNonStandardTargetResiduesTransform(warn=False)(g)
    assert int(out.target_residue_count) == 2


def test_binder_arrays_are_not_touched():
    # Binder arrays can share the antigen's length by coincidence; only
    # target-named arrays may be subset.
    g = make_target([0, ATOMIZE, 7, 9, 11, 2, 4], n_extra_binder=7)
    out = DropNonStandardTargetResiduesTransform(warn=False)(g)
    assert out.residue_type.shape[0] == 7
    assert out.chains.shape[0] == 7
    assert out.seq_target.shape[0] == 6


def test_an_entirely_non_standard_antigen_raises():
    # Silently emptying the conditioning would train the model on no antigen
    # at all while still reporting antigen metrics.
    g = make_target([ATOMIZE, UNK])
    with pytest.raises(ValueError, match="alphabet"):
        DropNonStandardTargetResiduesTransform(warn=False)(g)


def test_a_graph_with_no_target_passes_through():
    g = Data(residue_type=torch.zeros(3, dtype=torch.long))
    assert DropNonStandardTargetResiduesTransform()(g) is g
