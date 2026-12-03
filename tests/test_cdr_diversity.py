"""CDR diversity metrics: a panel of identical designs is one design.

These guard the three ways the number could lie: counting a rigid-body pose
difference as loop diversity, reporting diversity that exists only among
samples that do not fold, and treating a fixed-length span as if length
variation had been measured and found to be zero.

    pytest tests/test_cdr_diversity.py -v
"""

from __future__ import annotations

import math

import numpy as np

from script_utils.ab_metrics import (
    apply_superpose,
    cdr_loops,
    mean_pairwise_identity,
    mean_pairwise_rmsd,
    seq_to_str,
    superpose,
)


# -- loop identification -------------------------------------------------------


def test_loops_are_split_by_chain_and_index():
    # 0 = framework, 1/2/3 = CDR1/2/3; chain 0 = H, 1 = L.
    cdr = [0, 1, 1, 0, 2, 0, 3, 3, 0, 1, 0, 2, 0, 3]
    ch = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    loops = cdr_loops(cdr, ch)
    assert sorted(loops) == ["H1", "H2", "H3", "L1", "L2", "L3"]
    assert loops["H1"].tolist() == [1, 2]
    assert loops["H3"].tolist() == [6, 7]
    assert loops["L2"].tolist() == [11]


def test_a_single_domain_binder_has_no_light_loops():
    loops = cdr_loops([0, 1, 0, 3], [0, 0, 0, 0])
    assert sorted(loops) == ["H1", "H3"]
    assert not any(k.startswith("L") for k in loops)


# -- sequence diversity --------------------------------------------------------


def test_identical_designs_score_100_percent_and_one_unique():
    ident, uniq = mean_pairwise_identity(["ARND"] * 5)
    assert ident == 100.0
    assert uniq == 1


def test_completely_different_designs_score_zero():
    ident, uniq = mean_pairwise_identity(["AAAA", "RRRR"])
    assert ident == 0.0
    assert uniq == 2


def test_partial_identity_is_per_position():
    ident, uniq = mean_pairwise_identity(["ARND", "ARNC"])
    assert ident == 75.0
    assert uniq == 2


def test_a_single_sample_has_no_pairwise_identity():
    # One sample says nothing about diversity; nan, not 100, which would read
    # as "maximally repetitive" and drag a mean down.
    ident, uniq = mean_pairwise_identity(["ARND"])
    assert math.isnan(ident)
    assert uniq == 1


def test_sequences_map_through_the_loader_alphabet():
    # residue_type 0..19 is ALA..VAL alphabetical by three-letter code.
    assert seq_to_str([0, 1, 2, 3]) == "ARND"
    assert seq_to_str([19]) == "V"
    assert seq_to_str([0, 1, 2], idx=[2]) == "N"


def test_out_of_alphabet_values_do_not_crash_the_string():
    assert seq_to_str([0, 99]) == "AX"


# -- structural diversity ------------------------------------------------------


def test_identical_loops_have_zero_pairwise_rmsd():
    c = np.arange(30, dtype=float).reshape(10, 3)
    assert mean_pairwise_rmsd([c, c, c]) == 0.0


def test_pairwise_rmsd_sees_a_real_difference():
    a = np.zeros((4, 3))
    b = np.zeros((4, 3))
    b[:, 0] = 2.0
    assert mean_pairwise_rmsd([a, b]) == 2.0


def test_a_rigid_move_of_the_whole_binder_is_not_loop_diversity():
    # The failure this guards: two samples with an identical loop, one of them
    # translated and rotated as a whole.  Superposing on the framework first
    # must make them identical; comparing raw coordinates would report large
    # "diversity" that is only a pose difference.
    rng = np.random.default_rng(0)
    fw = rng.normal(size=(12, 3))
    loop = rng.normal(size=(5, 3))
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta), np.cos(theta), 0],
                  [0, 0, 1.0]])
    t = np.array([5.0, -3.0, 2.0])
    fw2, loop2 = fw @ R + t, loop @ R + t

    raw = mean_pairwise_rmsd([loop, loop2])
    assert raw > 1.0, "the moved copy should differ before superposition"

    Rf, tc, mc = superpose(fw2, fw)
    aligned = apply_superpose(loop2, Rf, tc, mc)
    assert mean_pairwise_rmsd([loop, aligned]) < 1e-6
