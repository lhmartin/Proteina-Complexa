"""Gate for cluster-balanced sampling and the clustering stage's invariants.

The sampler tests are pure and always run.  The dataset tests skip when the
build has not been run, in the same way as `tests/test_antibody_dataset.py`.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from proteinfoundation.datasets.cluster_sampling import MetadataClusterSampler
from script_utils.abdata.config import BuildConfig

PARQUET_DIR = Path(os.environ.get("DATA_PATH", "data")) / "abdata" / "parquet"
CLUSTERS = Path(os.environ.get("DATA_PATH", "data")) / "abdata" / "cache" / "clusters.parquet"

requires_dataset = pytest.mark.skipif(
    not (PARQUET_DIR / "train.parquet").exists() or not CLUSTERS.exists(),
    reason="antibody dataset not built; run script_utils.abdata stages 1-8",
)

# Three clusters of very different sizes, which is the case the sampler exists
# for: "a" would otherwise supply 6 of 9 draws.
CLUSTER_IDS = ["a"] * 6 + ["b"] * 2 + ["c"]


# --------------------------------------------------------------------------- #
# the sampler
# --------------------------------------------------------------------------- #
def test_one_index_per_cluster_per_epoch():
    sampler = MetadataClusterSampler(CLUSTER_IDS, mode="cluster-random", seed=0)
    drawn = list(sampler)
    assert len(drawn) == 3 == len(sampler)
    # Exactly one index from each cluster.
    assert Counter(CLUSTER_IDS[i] for i in drawn) == {"a": 1, "b": 1, "c": 1}


def test_cluster_random_draws_different_members_across_epochs():
    sampler = MetadataClusterSampler(CLUSTER_IDS, mode="cluster-random", seed=0)
    seen: set[int] = set()
    for epoch in range(30):
        sampler.set_epoch(epoch)
        seen.update(i for i in sampler if CLUSTER_IDS[i] == "a")
    # All six members of cluster "a" must be reachable, or the large clusters
    # are permanently represented by one example and the rest is dead data.
    assert seen == {0, 1, 2, 3, 4, 5}, seen


def test_cluster_reps_is_deterministic_and_picks_the_first_member():
    sampler = MetadataClusterSampler(CLUSTER_IDS, mode="cluster-reps", shuffle=False)
    assert list(sampler) == [0, 6, 8]
    sampler.set_epoch(7)
    assert list(sampler) == [0, 6, 8]


def test_same_seed_and_epoch_reproduce_the_epoch():
    a = MetadataClusterSampler(CLUSTER_IDS, seed=5)
    b = MetadataClusterSampler(CLUSTER_IDS, seed=5)
    a.set_epoch(3)
    b.set_epoch(3)
    assert list(a) == list(b)


def test_different_epochs_change_the_cluster_order():
    sampler = MetadataClusterSampler(CLUSTER_IDS, seed=5)
    sampler.set_epoch(0)
    first = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != first


def test_rejects_an_unknown_mode_and_empty_input():
    with pytest.raises(ValueError, match="mode must be one of"):
        MetadataClusterSampler(CLUSTER_IDS, mode="cluster-everything")
    with pytest.raises(ValueError, match="empty"):
        MetadataClusterSampler([])


def test_rejects_a_missing_cluster_id():
    # A null cluster would otherwise become its own singleton cluster and be
    # over-sampled by exactly the factor this sampler exists to remove.
    with pytest.raises(ValueError, match="no cluster id"):
        MetadataClusterSampler(["a", None, "b"])
    with pytest.raises(ValueError, match="no cluster id"):
        MetadataClusterSampler(["a", float("nan"), "b"])


def test_ddp_ranks_agree_on_the_partition(monkeypatch):
    """Every cluster must go to exactly one rank in an epoch.

    The legacy `ClusterSampler` shuffles with the unseeded global `random`
    module before slicing `indices[rank::world]`, so ranks disagree about which
    cluster each stride position holds.  This is the test that would fail for
    it.
    """
    cluster_ids = [f"c{i // 2}" for i in range(40)]  # 20 clusters

    def sampler_for(rank: int, world: int) -> MetadataClusterSampler:
        s = MetadataClusterSampler(cluster_ids, seed=11, drop_last=False)
        monkeypatch.setattr(s, "_rank_and_world", lambda r=rank, w=world: (r, w))
        s.set_epoch(2)
        return s

    world = 4
    per_rank = [list(sampler_for(r, world)) for r in range(world)]
    for drawn in per_rank:
        assert len(drawn) == 5
    clusters = [cluster_ids[i] for drawn in per_rank for i in drawn]
    assert sorted(clusters) == sorted(set(cluster_ids)), (
        "the union over ranks must cover every cluster exactly once")


# --------------------------------------------------------------------------- #
# the clustering stage
# --------------------------------------------------------------------------- #
@requires_dataset
def test_no_antigen_group_spans_two_splits():
    """The invariant the clustering stage exists to establish."""
    seen: dict[str, str] = {}
    for name in ("train", "val", "test"):
        path = PARQUET_DIR / f"{name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if df.empty:
            continue
        assert "antigen_group" in df.columns, f"{name}.parquet has no antigen_group"
        for group in df["antigen_group"]:
            assert seen.get(group, name) == name, (
                f"antigen group {group} is in both {seen[group]} and {name}")
            seen[group] = name
    assert seen, "no splits carried any antigen group"


@requires_dataset
def test_one_example_per_cluster_pair_after_dedup():
    train = pd.read_parquet(PARQUET_DIR / "train.parquet")
    val = pd.read_parquet(PARQUET_DIR / "val.parquet")
    both = pd.concat([train, val], ignore_index=True)
    pinned = both["is_pinned"].astype(str).str.lower() == "true"
    counts = both[~pinned].groupby(["antigen_group", "fv_cluster"]).size()
    assert (counts == 1).all(), (
        f"{int((counts > 1).sum())} cluster-pairs kept more than one example:\n"
        f"{counts[counts > 1]}")


@requires_dataset
def test_cluster_column_is_present_and_usable_as_a_sampler_key():
    train = pd.read_parquet(PARQUET_DIR / "train.parquet")
    assert "cluster" in train.columns
    assert train["cluster"].notna().all()
    sampler = MetadataClusterSampler(train["cluster"].tolist(), seed=0)
    drawn = list(sampler)
    assert len(drawn) == train["cluster"].nunique()
    assert len(set(drawn)) == len(drawn), "an index was drawn twice in one epoch"


@requires_dataset
def test_dedup_actually_removed_redundancy():
    """The slice must contain real redundancy, or the stage proves nothing."""
    clusters = pd.read_parquet(CLUSTERS)
    assert clusters["is_redundant"].sum() > 0, (
        "no example was marked redundant; either the thresholds are wrong or "
        "the clustering silently assigned every sequence its own cluster")
    assert clusters["antigen_group"].nunique() < len(clusters)
    # Every example belongs to exactly one group, and groups are closed: two
    # examples sharing an antigen cluster must share a group.
    cluster_to_group: dict[str, str] = {}
    for row in clusters.itertuples(index=False):
        for antigen_cluster in str(row.antigen_clusters).split("|"):
            if not antigen_cluster:
                continue
            assert cluster_to_group.setdefault(
                antigen_cluster, row.antigen_group) == row.antigen_group, (
                f"antigen cluster {antigen_cluster} appears in two groups")


@requires_dataset
def test_interface_contacts_were_found_for_every_example():
    """A zero-contact example is an Fv that is not touching its antigen."""
    clusters = pd.read_parquet(CLUSTERS)
    bad = clusters[clusters["n_interface_contacts"] == 0]
    assert bad.empty, f"{len(bad)} examples have no Fv/antigen contact:\n{bad['example_id'].tolist()[:10]}"
    assert (clusters["n_epitope_residues"] >= 1).all()


# --------------------------------------------------------------------------- #
# the curation floors added after the first full-corpus build
# --------------------------------------------------------------------------- #
@requires_dataset
def test_every_domain_carries_a_usable_framework():
    """Framework conditioning needs a framework, so truncated domains are out.

    The first full build kept 49 examples whose framework was 41-67 tokens
    against a normal 80-88, all N-terminally truncated (median first IMGT
    position 16, against 1).  The sidecar is checked rather than the summary
    counts, because an example's total hides a truncated light chain behind an
    intact heavy one.
    """
    cfg = BuildConfig()
    sidecar = pd.read_parquet(cfg.sidecar_parquet)
    per_domain = sidecar.groupby(["example_id", "chain_id"]).agg(
        start=("imgt", "min"), framework=("is_framework", "sum"))

    late = per_domain[per_domain["start"] > cfg.max_domain_start_imgt]
    assert late.empty, (
        f"{len(late)} domains start after IMGT {cfg.max_domain_start_imgt}:\n"
        f"{late.head(10)}")

    short = per_domain[per_domain["framework"] < cfg.min_framework_residues_per_domain]
    assert short.empty, (
        f"{len(short)} domains carry under {cfg.min_framework_residues_per_domain} "
        f"framework residues:\n{short.head(10)}")


@requires_dataset
def test_every_kept_example_buries_enough_interface():
    """AbData's 500 A^2 floor, which a contact count alone does not enforce.

    A crystal-packing contact can show heavy atoms within 5 A and still bury
    almost nothing; 6 of the 191-example slice cleared the contact floor and
    failed this one.
    """
    cfg = BuildConfig()
    clusters = pd.read_parquet(CLUSTERS)
    assert "bsa_angstrom2" in clusters.columns, (
        "clusters.parquet has no bsa_angstrom2; re-run s7_cluster")
    bad = clusters[clusters["bsa_angstrom2"] < cfg.min_bsa_angstrom2]
    assert bad.empty, (
        f"{len(bad)} examples bury under {cfg.min_bsa_angstrom2:.0f} A^2:\n"
        f"{bad[['example_id', 'bsa_angstrom2']].head(10)}")


@requires_dataset
def test_no_kept_example_carries_an_unrepresentable_residue():
    """One residue outside the standard 20 is a device-side assert.

    The loader encodes anything it cannot map as UNK = 21 and the model
    one-hots 20 classes, so this is fatal rather than rare -- and it is fatal
    for a modified residue with a known parent (SEP, TPO, MSE) just as much as
    for UNK.  Caught at build time so the example never occupies a cluster-pair
    a usable one could have held.
    """
    cfg = BuildConfig()
    clusters = pd.read_parquet(CLUSTERS)
    assert "n_nonstandard_residues" in clusters.columns, (
        "clusters.parquet has no n_nonstandard_residues; re-run s7_cluster")
    bad = clusters[clusters["n_nonstandard_residues"] > cfg.max_nonstandard_residues]
    assert bad.empty, (
        f"{len(bad)} examples carry non-standard residues:\n"
        f"{bad[['example_id', 'nonstandard_residues']].head(10)}")


@requires_dataset
def test_splits_are_large_enough_to_measure_anything():
    """A val set over a handful of antigen groups measures those groups only.

    n_val was sized for the 193-example slice and left 20 examples over 11
    antigen groups once the corpus was built, which is 0.4% of it.
    """
    train = pd.read_parquet(PARQUET_DIR / "train.parquet")
    val = pd.read_parquet(PARQUET_DIR / "val.parquet")
    n = len(train) + len(val)

    # A share, not a floor: the same config builds the 161-example slice and
    # the 4,491-example corpus, and max_split_fraction caps val at 10% of
    # whichever was built.  An absolute floor would fail on the slice for
    # being correctly scaled.
    share = len(val) / n
    assert 0.01 <= share <= 0.25, (
        f"val is {share:.1%} of {n} examples; n_val is not scaled to this build")

    # The split draws whole antigen groups, so group coverage is the real
    # measure of whether a validation number means anything: 20 examples over
    # 11 groups scores generalisation to those 11 antigens and nothing else.
    groups = val["antigen_group"].nunique()
    assert groups >= min(10, len(val)), (
        f"val spans {groups} antigen groups over {len(val)} examples")
