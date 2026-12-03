"""The Origin-1-comparable metrics, against their published definitions.

These exist because a metric that shares a NAME with a paper's metric but not
its definition is worse than a missing one: it invites a comparison that is
not valid.  Each test pins one definitional choice.
"""

import numpy as np
import pytest

from script_utils.ab_metrics import (
    aggregate_targets,
    cdr_recovery,
    comparable_group_key,
    conserved_fw_rmsd,
    levenshtein,
    mean_pairwise_pss,
    mean_pairwise_rmsd_self_aligned,
    per_loop_rmsd,
    pss,
    success_fraction,
)


def test_levenshtein_known_pair():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_pss_denominator_is_max_length():
    # Origin-1 normalises by max(|s_i|, |s_j|), not by the alignment length.
    # 'ARDY' -> 'ARDYWWW' is 3 insertions over a max length of 7.
    assert pss("ARDY", "ARDYWWW") == pytest.approx(1 - 3 / 7)
    assert pss("ARDYW", "ARDYW") == 1.0


def test_pss_tolerates_length_difference_where_identity_cannot():
    # The whole reason to carry PSS beside our positional identity: a design
    # one residue longer is near-identical by PSS and undefined by position.
    assert pss("ARDYWG", "ARDYWGG") > 0.85


def test_frac_unique_is_a_fraction_not_a_count():
    # Their "Frac Unique" is 0.49 / 1.00 -- a ratio.  Reporting a count here
    # would read as a 2-of-4 result being better than a 4-of-10 one.
    _, frac = mean_pairwise_pss(["AA", "AA", "AB", "AC"])
    assert frac == pytest.approx(3 / 4)


def test_pss_is_one_for_identical_set():
    v, frac = mean_pairwise_pss(["ARDY"] * 5)
    assert v == pytest.approx(1.0)
    assert frac == pytest.approx(0.2)


def test_antigen_aligned_rmsd_applies_no_superposition():
    # The point of the antigen-aligned frame: a pure translation IS the error.
    ref = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    gen = ref + np.array([5.0, 0, 0])
    loops = {"H3": np.arange(4)}
    assert per_loop_rmsd(gen, ref, loops, mode="antigen")["H3"] == pytest.approx(5.0)
    # ...and the self-aligned frame removes exactly that.
    assert per_loop_rmsd(gen, ref, loops, mode="self")["H3"] == pytest.approx(0.0, abs=1e-6)


def test_cdr_recovery_is_per_loop_percentage():
    aat = np.array([0, 1, 2, 3, 4, 5])
    true = np.array([0, 1, 9, 9, 4, 5])
    rec = cdr_recovery(aat, true, {"H3": np.array([0, 1, 2, 3]), "L1": np.array([4, 5])})
    assert rec["H3"] == pytest.approx(50.0)
    assert rec["L1"] == pytest.approx(100.0)


def test_conserved_fw_rmsd_uses_only_masked_positions():
    ref = np.zeros((6, 3))
    gen = ref.copy()
    gen[3:] += 10.0          # moved residues are outside the mask
    mask = np.array([True, True, True, False, False, False])
    assert conserved_fw_rmsd(gen, ref, mask) == pytest.approx(0.0)
    assert np.isnan(conserved_fw_rmsd(gen, ref, np.array([True, False, False, False, False, False])))


def test_aggregate_targets_weights_targets_equally():
    # Their recipe: reduce within a target, then average across targets.  A
    # pooled median would be dragged to the target with more samples.
    per_target = {"a": [{"x": 1.0}], "b": [{"x": 5.0}] * 99}
    assert aggregate_targets(per_target, ["x"], "median")["x"] == pytest.approx(3.0)


def test_aggregate_targets_min_is_best_sample_per_target():
    per_target = {"a": [{"x": 1.0}, {"x": 9.0}], "b": [{"x": 3.0}, {"x": 7.0}]}
    assert aggregate_targets(per_target, ["x"], "min")["x"] == pytest.approx(2.0)
    assert aggregate_targets(per_target, ["x"], "max")["x"] == pytest.approx(8.0)


def test_aggregate_targets_skips_nan_without_dropping_the_target():
    per_target = {"a": [{"x": float("nan")}, {"x": 4.0}], "b": [{"x": 2.0}]}
    assert aggregate_targets(per_target, ["x"], "median")["x"] == pytest.approx(3.0)


def test_success_fraction_counts_targets_not_samples():
    # Origin-1's 95.5% is over 44 targets.  Counting samples would let one
    # target with many good seeds carry the number.
    per_target = {"a": [{"d": 0.9}, {"d": 0.0}, {"d": 0.0}],
                  "b": [{"d": 0.1}], "c": [{"d": 0.1}], "d": [{"d": 0.1}]}
    pct, hits, tot = success_fraction(per_target, "d", 0.23, how="max")
    assert (hits, tot) == (1, 4)
    assert pct == pytest.approx(25.0)


def test_self_aligned_pairwise_rmsd_is_a_diversity_measure():
    # Identical loops are zero-diversity; rotated copies of one loop are too,
    # because self-alignment is meant to remove orientation.
    loop = np.array([[0.0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]])
    rot = loop @ np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert mean_pairwise_rmsd_self_aligned([loop, rot]) == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(mean_pairwise_rmsd_self_aligned([loop]))


def test_comparable_group_key_separates_different_loop_lengths():
    a = comparable_group_key({"H3": np.arange(12), "L3": np.arange(9)}, 160)
    b = comparable_group_key({"H3": np.arange(13), "L3": np.arange(9)}, 160)
    same = comparable_group_key({"L3": np.arange(9), "H3": np.arange(12)}, 160)
    assert a != b
    assert a == same      # key order must not matter


# -- DockQ ---------------------------------------------------------------------

import os  # noqa: E402

_D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "script_utils", "framework_cond", "out", "overfit_5ex_ag2", "11ho_D_E")


@pytest.mark.skipif(not os.path.exists(os.path.join(_D, "real_complex.pdb")),
                    reason="needs a previous eval's written complexes")
def test_dockq_self_comparison_is_perfect():
    # The only DockQ assertion that is a fact rather than a result: a complex
    # scored against itself must be 1.0.  If --no_align or the chain mapping
    # were wrong this would not be 1.0, which is what makes it a useful guard.
    from script_utils.ab_metrics import dockq

    r = dockq(os.path.join(_D, "real_complex.pdb"), os.path.join(_D, "real_complex.pdb"))
    assert r["DockQ"] == pytest.approx(1.0)
    assert r["fnat"] == pytest.approx(1.0)
    assert r["iRMSD"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.skipif(not os.path.exists(os.path.join(_D, "before_seed0_complex.pdb")),
                    reason="needs a previous eval's written complexes")
def test_dockq_separates_trained_from_untrained():
    from script_utils.ab_metrics import dockq

    untrained = dockq(os.path.join(_D, "before_seed0_complex.pdb"),
                      os.path.join(_D, "real_complex.pdb"))["DockQ"]
    assert untrained < 0.23      # Origin-1's "acceptable" bar


def test_dockq_returns_nan_for_a_missing_file(tmp_path):
    from script_utils.ab_metrics import dockq

    r = dockq(str(tmp_path / "nope.pdb"), str(tmp_path / "also_nope.pdb"))
    assert all(v != v for v in r.values())
