"""The two predicates that decide whether an example can be trained on.

Both failures they catch were found in `9c7f_C_D` and both are invisible until
they are expensive: a residue type above the model's alphabet surfaces as a
device-side assert from a scatter kernel with no example id attached, and an
extra binder chain never raises at all -- it just asks the model to generate
part of the antigen and makes cent_d meaningless.

    pytest tests/test_check_examples.py -v
"""

from __future__ import annotations

import torch

from script_utils.abdata.check_examples import (
    MAX_RESIDUE_TYPE,
    alphabet_problem,
    chain_count_problem,
)


# -- alphabet ------------------------------------------------------------------


def test_the_twenty_standard_residues_are_accepted():
    assert alphabet_problem(torch.arange(0, 20)) is None


def test_unk_is_rejected():
    # The real case: one UNK (21) among 229 otherwise valid residues, from a
    # PCA that the encoding could not map to a standard amino acid.
    rt = torch.cat([torch.arange(0, 20).repeat(11), torch.tensor([21])])
    why = alphabet_problem(rt)
    assert why is not None
    assert "21" in why and "1 of" in why


def test_the_boundary_is_inclusive():
    assert alphabet_problem(torch.tensor([MAX_RESIDUE_TYPE])) is None
    assert alphabet_problem(torch.tensor([MAX_RESIDUE_TYPE + 1])) is not None


def test_negative_residue_types_are_rejected():
    # -1 is the loader's padding value; it must never reach the feature, which
    # would index backwards into the one-hot rather than raise.
    assert alphabet_problem(torch.tensor([0, 5, -1])) is not None


def test_an_empty_example_is_rejected_rather_than_passed():
    assert alphabet_problem(torch.tensor([], dtype=torch.long)) is not None


def test_a_plain_list_works_like_a_tensor():
    assert alphabet_problem([0, 1, 2]) is None
    assert alphabet_problem([0, 21]) is not None


# -- chain count ---------------------------------------------------------------


def test_a_paired_fv_needs_exactly_two_chains():
    assert chain_count_problem("paired_fv", 2) is None
    for n in (1, 3):
        why = chain_count_problem("paired_fv", n)
        assert why is not None and "expected 2" in why


def test_a_vhh_needs_exactly_one():
    assert chain_count_problem("vhh", 1) is None
    assert chain_count_problem("vhh", 2) is not None


def test_scfv_is_not_constrained():
    # Deliberately unconstrained: the observed builds give two chains where the
    # linker is unresolved, and whether that should be one is a modelling
    # question rather than corruption.  Constraining it here would drop all
    # nine scfv examples.
    for n in (1, 2, 3):
        assert chain_count_problem("scfv", n) is None


def test_an_unknown_ig_type_is_not_constrained():
    assert chain_count_problem("something_new", 7) is None
