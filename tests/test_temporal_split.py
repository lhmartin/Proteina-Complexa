"""The temporal split has to be able to reproduce a published one.

Origin-1's AbData is defined on PDB *release* dates with a closed test window.
This build's own default is deposition and an open end, so both the date field
and the upper bound have to be real options rather than assumptions.
"""

from __future__ import annotations

import pandas as pd
import pytest

from script_utils.abdata.config import BuildConfig
from script_utils.abdata.s8_parquet import _temporal_split


def frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """(example_id, deposit_date, release_date)."""
    return pd.DataFrame({
        "example_id": [r[0] for r in rows],
        "deposit_date": [r[1] for r in rows],
        "release_date": [r[2] for r in rows],
        "resolution": [2.0] * len(rows),
        "antigen_group": [f"g{i}" for i in range(len(rows))],
    })


ORIGIN1 = dict(split_mode="temporal", temporal_date_field="release",
               temporal_val_from="2024-01-01", temporal_test_from="2024-10-01",
               temporal_test_to="2025-07-10")


def test_the_split_reads_the_field_it_is_told_to():
    """Same rows, two fields, two different answers -- so the field matters."""
    df = frame([("a", "2023-06-01", "2024-06-01")])
    by_deposit = _temporal_split(df, BuildConfig(**{**ORIGIN1,
                                                   "temporal_date_field": "deposit"}))
    by_release = _temporal_split(df, BuildConfig(**ORIGIN1))
    assert len(by_deposit["train"]) == 1 and len(by_deposit["val"]) == 0
    assert len(by_release["train"]) == 0 and len(by_release["val"]) == 1


def test_the_origin1_windows_place_each_example_once():
    df = frame([
        ("before", "2020-01-01", "2023-12-31"),
        ("val_lo", "2020-01-01", "2024-01-01"),
        ("val_hi", "2020-01-01", "2024-09-30"),
        ("test_lo", "2020-01-01", "2024-10-01"),
        ("test_hi", "2020-01-01", "2025-07-10"),
    ])
    out = _temporal_split(df, BuildConfig(**ORIGIN1))
    assert list(out["train"].example_id) == ["before"]
    assert list(out["val"].example_id) == ["val_lo", "val_hi"]
    assert list(out["test"].example_id) == ["test_lo", "test_hi"]


def test_anything_past_the_upper_bound_is_dropped_not_tested_on():
    """Without the bound every newer structure lands in test, which is the
    opposite of matching a published corpus."""
    df = frame([("inside", "2020-01-01", "2025-07-10"),
                ("outside", "2020-01-01", "2025-07-11")])
    out = _temporal_split(df, BuildConfig(**ORIGIN1))
    assert list(out["test"].example_id) == ["inside"]
    assert sum(len(p) for p in out.values()) == 1


def test_an_open_ended_window_keeps_everything_newer():
    df = frame([("inside", "2020-01-01", "2025-07-10"),
                ("outside", "2020-01-01", "2026-01-01")])
    out = _temporal_split(df, BuildConfig(**{**ORIGIN1, "temporal_test_to": ""}))
    assert set(out["test"].example_id) == {"inside", "outside"}


def test_an_undated_example_goes_to_train_not_to_a_hold_out():
    df = frame([("a", "2020-01-01", "")])
    out = _temporal_split(df, BuildConfig(**ORIGIN1))
    assert list(out["train"].example_id) == ["a"]


def test_overlapping_windows_are_refused():
    """The paper's own val and test windows overlap in September 2024.  A
    silent overlap would put the same structure in two splits, so the config
    that would express it is rejected rather than resolved arbitrarily."""
    df = frame([("a", "2020-01-01", "2024-05-01")])
    cfg = BuildConfig(**{**ORIGIN1, "temporal_test_from": "2024-09-01",
                         "temporal_val_from": "2024-10-01"})
    with pytest.raises(ValueError, match="overlap"):
        _temporal_split(df, cfg)


def test_an_unknown_date_field_is_refused():
    df = frame([("a", "2020-01-01", "2024-05-01")])
    with pytest.raises(ValueError, match="deposit.*release"):
        _temporal_split(df, BuildConfig(**{**ORIGIN1,
                                           "temporal_date_field": "collected"}))
