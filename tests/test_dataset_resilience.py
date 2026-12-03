"""The dataset must survive a flaky parse, and must not lie about it.

Structure parsing in this stack is not reliably deterministic: an example that
loaded 60/60 times serially failed once under 4 dataloader workers, producing
an atomize token where the sidecar expected a residue.  At batch_size 1 one
such draw ends the run, and it cost a 7-hour job 6 minutes in.

Retrying is the fix; substituting is the fallback, and it is dangerous in
exactly one place -- evaluation, where scoring a different complex than the
one named is worse than failing outright.

    pytest tests/test_dataset_resilience.py -v
"""

from __future__ import annotations

import pandas as pd

from proteinfoundation.datasets.structure_data import StructureDataset


def make_ds(n=5, **kw):
    df = pd.DataFrame({"path": [f"/nonexistent/{i}.cif" for i in range(n)],
                       "example_id": [f"ex{i}" for i in range(n)]})
    return StructureDataset(metadata_df=df, id_column="example_id", **kw)


class Flaky(StructureDataset):
    """Fails `fail_times` loads of each index, then succeeds."""

    def __init__(self, *a, fail_times=0, always_fail=(), **kw):
        super().__init__(*a, **kw)
        self.fail_times = fail_times
        self.always_fail = set(always_fail)
        self.calls = {}

    def _load_one(self, idx):
        self.calls[idx] = self.calls.get(idx, 0) + 1
        if idx in self.always_fail:
            return None
        if self.calls[idx] <= self.fail_times:
            return None
        return {"idx": idx}


def test_a_transient_failure_is_retried_and_succeeds():
    ds = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
               fail_times=1, load_retries=2)
    assert ds[0] == {"idx": 0}
    assert ds.calls[0] == 2, "should have retried exactly once"


def test_retries_are_bounded():
    ds = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
               fail_times=99, load_retries=2, substitute_on_failure=False)
    assert ds[0] is None
    assert ds.calls[0] == 3, "load_retries=2 means three attempts in total"


def test_without_substitution_a_persistent_failure_returns_none():
    # Evaluation relies on this: a failed example must be skipped and named,
    # never silently replaced by a different one.
    ds = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
               always_fail={0}, load_retries=1, substitute_on_failure=False)
    assert ds[0] is None


def test_with_substitution_a_neighbour_is_used():
    ds = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
               always_fail={0}, load_retries=1, substitute_on_failure=True)
    out = ds[0]
    assert out is not None
    assert out["idx"] != 0, "should have substituted a different example"


def test_substitution_is_deterministic():
    # Neighbouring indices rather than random ones, so a run that substitutes
    # is still reproducible from its seed.
    a = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
              always_fail={2}, load_retries=0, substitute_on_failure=True)[2]
    b = Flaky(metadata_df=make_ds().metadata, id_column="example_id",
              always_fail={2}, load_retries=0, substitute_on_failure=True)[2]
    assert a == b


def test_substitution_gives_up_rather_than_looping_forever():
    ds = Flaky(metadata_df=make_ds(n=3).metadata, id_column="example_id",
               always_fail={0, 1, 2}, load_retries=0, substitute_on_failure=True)
    assert ds[0] is None


def test_retries_default_to_on_and_substitution_to_off():
    # The safe combination: never lose a run to a transient fault, never
    # silently score the wrong complex.
    ds = make_ds()
    assert ds.load_retries == 2
    assert ds.substitute_on_failure is False


# -- collate: skip vs raise ----------------------------------------------------


def test_collate_raises_on_a_dead_batch_by_default():
    # Training must not silently take a step on nothing.
    import pytest

    from proteinfoundation.datasets.structure_data import structure_collate_fn

    with pytest.raises(RuntimeError, match="All samples in batch failed"):
        structure_collate_fn([None])


def test_collate_can_skip_a_dead_batch_instead():
    # Validation does not substitute examples, so without this a single flaky
    # parse during validation ends the run -- which is what happened at
    # validation batch 43 of 100, seven hours of training away from useful.
    from proteinfoundation.datasets.structure_data import structure_collate_fn

    assert structure_collate_fn([None], skip_empty_batch=True) is None
    assert structure_collate_fn([None, None], skip_empty_batch=True) is None
