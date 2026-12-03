"""`choose_groups`: a hold-out must not share an antigen group with training.

The whole value of the test split is that no test antigen is a near-copy of a
training antigen.  That holds only if selection moves WHOLE homology groups,
so the property under test is structural, not statistical: whatever the seed
or the budget, a chosen group is chosen entirely.

    pytest tests/test_carve_test_split.py -v
"""

from __future__ import annotations

from script_utils.abdata.carve_test_split import choose_groups


def make_groups(n_groups=20, per_group=3, ig="paired_fv"):
    return {f"g{i}": [ig] * per_group for i in range(n_groups)}


def test_selection_is_whole_groups():
    groups = make_groups()
    picked = choose_groups(groups, 0.2, seed=0)
    assert picked, "nothing selected"
    for g in picked:
        assert g in groups  # ids, not examples: a group cannot be split


def test_budget_is_respected_to_within_one_group():
    groups = make_groups(n_groups=30, per_group=4)
    total = 30 * 4
    picked = choose_groups(groups, 0.1, seed=0)
    n = sum(len(groups[g]) for g in picked)
    # At or just over budget: a group is never split to hit it exactly.
    assert n >= round(0.1 * total)
    assert n <= round(0.1 * total) + 4


def test_the_same_seed_gives_the_same_split():
    groups = make_groups()
    assert choose_groups(groups, 0.2, seed=3) == choose_groups(groups, 0.2, seed=3)


def test_different_seeds_can_differ():
    groups = make_groups(n_groups=40)
    a = choose_groups(groups, 0.1, seed=1)
    b = choose_groups(groups, 0.1, seed=2)
    assert a != b, "selection ignores the seed"


def test_a_minimum_per_type_is_met_even_when_the_budget_would_miss_it():
    # 36 paired_fv in 12 groups, 3 vhh in 1 group.  A 10% budget is ~4
    # examples, so a shuffle will usually fill it with paired_fv alone and the
    # hold-out would contain no single-domain example at all.
    groups = {f"p{i}": ["paired_fv"] * 3 for i in range(12)}
    groups["v0"] = ["vhh"] * 3
    picked = choose_groups(groups, 0.1, seed=0, min_per_type={"vhh": 2})
    types = [t for g in picked for t in groups[g]]
    assert types.count("vhh") >= 2
    assert "v0" in picked


def test_a_minimum_that_cannot_be_met_does_not_hang_or_raise():
    # Only one vhh exists; asking for five must terminate and return what it
    # can rather than loop looking for groups that are not there.
    groups = {f"p{i}": ["paired_fv"] * 2 for i in range(10)}
    groups["v0"] = ["vhh"]
    picked = choose_groups(groups, 0.1, seed=0, min_per_type={"vhh": 5})
    types = [t for g in picked for t in groups[g]]
    assert types.count("vhh") == 1


def test_no_group_is_selected_twice():
    groups = {f"p{i}": ["paired_fv"] * 2 for i in range(10)}
    groups["v0"] = ["vhh"] * 2
    picked = choose_groups(groups, 0.3, seed=0, min_per_type={"vhh": 2, "paired_fv": 4})
    assert len(picked) == len(set(picked))


def test_a_single_group_is_still_selectable():
    assert choose_groups({"only": ["vhh"]}, 0.1, seed=0) == ["only"]


# -- pinned-flag coercion ------------------------------------------------------


def test_truthy_reads_the_string_forms_parquet_returns():
    # The bug this guards: is_pinned comes back as the STRINGS 'True'/'False',
    # and .astype(bool) on 'False' is True, which marked every train example
    # as pinned and left nothing eligible for the hold-out.
    import pandas as pd

    from script_utils.abdata.carve_test_split import truthy

    s = pd.Series(["False", "True", "false", "true", "0", "1"])
    assert list(truthy(s)) == [False, True, False, True, False, True]


def test_truthy_still_handles_real_bools():
    import pandas as pd

    from script_utils.abdata.carve_test_split import truthy

    assert list(truthy(pd.Series([True, False, True]))) == [True, False, True]


def test_truthy_treats_missing_as_not_pinned():
    import pandas as pd

    from script_utils.abdata.carve_test_split import truthy

    assert list(truthy(pd.Series([None, float("nan"), ""]))) == [False, False, False]
