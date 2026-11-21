"""`ChainIndexOffsetTransform`: the chains must stop sharing residue indices.

Stage 6 writes every chain renumbered from 1, and `SequenceSeparationPairFeat`
(`pair_feats.py:67`) bins `residue_pdb_idx[i] - residue_pdb_idx[j]` with no
chain term.  Without an offset the feature reports separation ZERO between VH
residue i and VL residue i -- the diagonal bin, "these are the same residue".
Measured on 1a2y, 8 seeds per arm: no offset gives cent_d 1.3 A with 107
clashing CA pairs; offset 500 gives 3.4 A with 1.

The failure this file guards is silent in both directions.  A transform that
quietly does nothing (a missing attribute, a chain encoding it does not
understand) leaves the collision in place and the run looks normal.  An offset
below the saturation point puts inter-chain pairs in a *real* bin, which is
worse than the collision: it asserts a specific, false separation.

    pytest tests/test_chain_index_offset.py -v
"""

from __future__ import annotations

import pytest
import torch
from proteinfoundation.datasets.transforms import Data

from proteinfoundation.datasets.antibody_transforms import ChainIndexOffsetTransform  # noqa: E402

# The shipped feature has seq_sep_dim: 127, so it saturates at +-62 and any
# offset of 63 or more lands every inter-chain pair in the end bin.
SATURATION = 62


def make_graph(res_idx, chains):
    return Data(
        residue_pdb_idx=torch.tensor(res_idx, dtype=torch.long),
        chains=torch.tensor(chains, dtype=torch.long),
    )


def test_each_chain_moves_into_its_own_band():
    # Three chains, each renumbered from 1 as stage 6 writes them.
    g = make_graph([1, 2, 3, 1, 2, 1, 2, 3, 4], [0, 0, 0, 1, 1, 5, 5, 5, 5])
    out = ChainIndexOffsetTransform(offset=500)(g)
    assert out.residue_pdb_idx.tolist() == [1, 2, 3, 501, 502, 1001, 1002, 1003, 1004]


def test_within_chain_separation_is_untouched():
    # The offset must not disturb the signal the feature is actually for.
    res = [1, 2, 3, 10, 1, 2, 3, 10]
    chains = [0, 0, 0, 0, 1, 1, 1, 1]
    out = ChainIndexOffsetTransform(offset=500)(make_graph(res, chains))
    idx = out.residue_pdb_idx
    for lo, hi in ((0, 4), (4, 8)):
        before = torch.tensor(res[lo:hi])
        after = idx[lo:hi]
        assert torch.equal(after - after[0], before - before[0])


def test_inter_chain_pairs_all_saturate():
    # The point of the transform: no inter-chain pair may land in a real bin.
    g = make_graph(list(range(1, 121)) + list(range(1, 111)), [0] * 120 + [1] * 110)
    idx = ChainIndexOffsetTransform(offset=500)(g).residue_pdb_idx
    sep = (idx[:, None] - idx[None, :]).abs()
    cross = sep[:120, 120:]
    assert int(cross.min()) > SATURATION, "an inter-chain pair reads as a genuine separation"


def test_non_contiguous_chain_encoding_uses_a_dense_rank():
    # chains can carry arbitrary ids after a crop; a gap must not scale the
    # offset into a different band than the chain count implies.
    g = make_graph([1, 2, 1, 2], [3, 3, 9, 9])
    out = ChainIndexOffsetTransform(offset=500)(g)
    assert out.residue_pdb_idx.tolist() == [1, 2, 501, 502]


def test_single_chain_is_a_no_op():
    # VHH examples are one chain; the transform must leave them alone.
    g = make_graph([1, 2, 3], [0, 0, 0])
    assert ChainIndexOffsetTransform(offset=500)(g).residue_pdb_idx.tolist() == [1, 2, 3]


def test_offset_below_saturation_is_rejected_at_construction():
    # Caught in __init__ rather than silently applied, so a bad config fails
    # before the run starts instead of training on a false separation.
    with pytest.raises(ValueError, match="saturation"):
        ChainIndexOffsetTransform(offset=10)
    with pytest.raises(ValueError, match="saturation"):
        ChainIndexOffsetTransform(offset=SATURATION)
    ChainIndexOffsetTransform(offset=SATURATION + 1)  # the boundary is allowed


@pytest.mark.parametrize("missing", ["residue_pdb_idx", "chains"])
def test_missing_inputs_raise_rather_than_pass_through(missing):
    # A pass-through here is the exact silent failure: the collision stays and
    # nothing in the logs says the transform did not run.
    kw = {
        "residue_pdb_idx": torch.tensor([1, 2, 3]),
        "chains": torch.tensor([0, 0, 1]),
    }
    del kw[missing]
    with pytest.raises(ValueError, match=missing):
        ChainIndexOffsetTransform(offset=500)(Data(**kw))


def test_dtype_is_preserved():
    g = make_graph([1, 2, 1], [0, 0, 1])
    g.residue_pdb_idx = g.residue_pdb_idx.to(torch.int32)
    assert ChainIndexOffsetTransform(offset=500)(g).residue_pdb_idx.dtype == torch.int32
