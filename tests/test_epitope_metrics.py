"""Epitope recall/precision: the metric that catches a right-sized wrong pose.

`ag_ct` counts binder-to-antigen contacts and cannot distinguish a correct
pose from a wrong one.  Measured on 1bj1_H_L in the 5-complex overfit, two of
three seeds matched the real contact count to within 2 (37 and 38 against a
real 36) while sharing ZERO epitope residues with the real complex: a
correctly sized interface on the opposite face of the antigen.  `ag_ct` alone
scored those two as the best samples in the run.

The regression guarded here is therefore specific: a design that touches the
right NUMBER of antigen residues must not score as having found the epitope.

    pytest tests/test_epitope_metrics.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from script_utils.overfit_complexes import epitope_of, epitope_overlap


def dist_matrix(n_binder, n_antigen, close):
    """A (binder, antigen) distance matrix where only `close` pairs are in contact."""
    d = np.full((n_binder, n_antigen), 50.0)
    for b, a in close:
        d[b, a] = 4.0
    return d


# -- epitope_of ----------------------------------------------------------------


def test_only_antigen_residues_in_contact_are_returned():
    d = dist_matrix(5, 10, [(0, 2), (1, 2), (3, 7)])
    assert epitope_of(d) == {2, 7}


def test_the_cutoff_is_exclusive_and_configurable():
    d = np.array([[8.0, 7.9]])
    assert epitope_of(d) == {1}, "a pair exactly at the cutoff is not a contact"
    assert epitope_of(d, cut=9.0) == {0, 1}


def test_no_contact_gives_an_empty_epitope():
    assert epitope_of(np.full((4, 6), 30.0)) == set()


# -- epitope_overlap -----------------------------------------------------------


def test_the_real_epitope_scores_perfectly_against_itself():
    ep = {10, 11, 12}
    rec, pre = epitope_overlap(ep, ep)
    assert (rec, pre) == (100.0, 100.0)


def test_right_contact_count_wrong_face_scores_zero():
    # The 1bj1 failure: 11 antigen residues touched against a real epitope of
    # 11, so ag_ct and ep_n both look right, and not one residue is shared.
    real = set(range(0, 11))
    wrong = set(range(50, 61))
    assert len(wrong) == len(real)
    rec, pre = epitope_overlap(wrong, real)
    assert rec == 0.0 and pre == 0.0


def test_right_face_engaged_shallowly_is_precise_but_not_complete():
    # The 12id/11ho failure, which is a different thing and must read
    # differently: every residue touched is genuinely in the epitope.
    real = set(range(16))
    shallow = {0, 1, 2, 3, 4, 5, 6}
    rec, pre = epitope_overlap(shallow, real)
    assert pre == 100.0
    assert rec == pytest.approx(7 / 16 * 100)


def test_overshooting_lowers_precision_but_not_recall():
    real = {1, 2, 3}
    greedy = {1, 2, 3, 40, 41, 42}
    rec, pre = epitope_overlap(greedy, real)
    assert rec == 100.0
    assert pre == 50.0


def test_an_unknown_real_epitope_is_nan_not_zero():
    # A zero would be indistinguishable from a genuine total miss, and would
    # drag a median down as if it were a measurement.
    for true_ep in (None, set()):
        rec, pre = epitope_overlap({1, 2}, true_ep)
        assert math.isnan(rec) and math.isnan(pre)


def test_touching_nothing_is_zero_recall_and_undefined_precision():
    # Recall is 0 because none of the epitope was found; precision has no
    # denominator, and reporting it as 0 would claim a measured miss.
    rec, pre = epitope_overlap(set(), {1, 2, 3})
    assert rec == 0.0
    assert math.isnan(pre)
