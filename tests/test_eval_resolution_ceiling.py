"""The held-out splits must stay strict when the training corpus is relaxed.

AbData admits low-resolution structures into training and keeps the tight
ceiling for evaluation.  `BuildConfig.eval_max_resolution` is that asymmetry,
and these tests pin the two properties it has to have: a coarse example can be
trained on, and no coarse example -- nor any antigen homologous to one -- can
reach val or test.
"""

from __future__ import annotations

import pandas as pd
import pytest

from script_utils.abdata.config import BuildConfig
from script_utils.abdata.s8_parquet import (
    _cap_heldout_resolution,
    _eval_eligible,
    _eval_eligible_groups,
    assemble,
)


def frame(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """(example_id, antigen_group, resolution) -> a stage-7 shaped table."""
    return pd.DataFrame({
        "example_id": [r[0] for r in rows],
        "pdb_id": [r[0].split("_")[0] for r in rows],
        "antigen_group": [r[1] for r in rows],
        "fv_cluster": [f"fv{i}" for i in range(len(rows))],
        "resolution": [r[2] for r in rows],
        "ig_type": ["paired_fv"] * len(rows),
        "deposit_date": ["2020-01-01"] * len(rows),
        "is_pinned": [False] * len(rows),
        "is_representative": [True] * len(rows),
        "n_residues_total": [400] * len(rows),
        "n_framework": [160] * len(rows),
        "path": [f"/tmp/{r[0]}.cif" for r in rows],
    })


def test_an_equal_ceiling_admits_everything():
    df = frame([("a_H_L", "g1", 3.5), ("b_H_L", "g2", 2.0)])
    cfg = BuildConfig(max_resolution=3.5, eval_max_resolution=3.5)
    assert _eval_eligible(df, cfg).all()
    assert _eval_eligible_groups(df, cfg) == {"g1", "g2"}


def test_a_coarse_example_is_not_eval_eligible():
    df = frame([("a_H_L", "g1", 6.0), ("b_H_L", "g2", 2.0)])
    cfg = BuildConfig(max_resolution=9.0, eval_max_resolution=3.5)
    assert list(_eval_eligible(df, cfg)) == [False, True]


def test_one_coarse_member_blocks_its_whole_group():
    """Group-level, because a group is never split across two splits.

    Dropping only the coarse member would put it in train while its homologues
    sat in val, which is exactly the leak the clustering stage exists to stop.
    """
    df = frame([("a_H_L", "g1", 6.0), ("b_H_L", "g1", 1.8),
                ("c_H_L", "g2", 2.4)])
    cfg = BuildConfig(max_resolution=9.0, eval_max_resolution=3.5)
    assert _eval_eligible_groups(df, cfg) == {"g2"}


def test_an_unknown_resolution_is_never_eval_eligible():
    df = frame([("a_H_L", "g1", 2.0)])
    df.loc[0, "resolution"] = None
    cfg = BuildConfig(max_resolution=9.0, eval_max_resolution=3.5)
    assert not _eval_eligible(df, cfg).any()


def test_the_non_cluster_modes_drop_rather_than_reassign():
    """A date-defined split cannot send a late example back to train."""
    splits = {
        "train": frame([("t_H_L", "g0", 2.0)]),
        "val": frame([("a_H_L", "g1", 6.0), ("b_H_L", "g2", 2.0)]),
        "test": frame([]),
    }
    cfg = BuildConfig(max_resolution=9.0, eval_max_resolution=3.5)
    out = _cap_heldout_resolution(splits, cfg)
    assert list(out["val"]["example_id"]) == ["b_H_L"]
    assert len(out["train"]) == 1, "the coarse example is dropped, not moved"


@pytest.fixture
def relaxed_build(tmp_path):
    """A stage-7 table where a third of the corpus is above the eval ceiling."""
    rows = []
    for i in range(60):
        coarse = i % 3 == 0
        rows.append((f"{i:04d}_H_L", f"g{i}", 6.0 if coarse else 2.0))
    cfg = BuildConfig(root=tmp_path, max_resolution=9.0,
                      eval_max_resolution=3.5, n_val=10, n_test=10,
                      max_split_fraction=0.5, slice_size=None)
    cfg.mkdirs()
    frame(rows).to_parquet(cfg.clusters_parquet, index=False)
    return cfg


def test_coarse_examples_reach_train_but_never_the_hold_outs(relaxed_build):
    splits = assemble(relaxed_build)
    train_res = pd.to_numeric(splits["train"]["resolution"])
    assert (train_res > 3.5).any(), "the relaxed corpus must reach training"
    for name in ("val", "test"):
        res = pd.to_numeric(splits[name]["resolution"])
        assert len(res) and (res <= 3.5).all()


def test_every_example_is_still_placed_exactly_once(relaxed_build):
    splits = assemble(relaxed_build)
    placed = pd.concat(splits.values())["example_id"]
    assert len(placed) == 60
    assert placed.is_unique
