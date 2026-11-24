"""Stage 8 - assemble the train / val / test metadata parquets.

`StructureDataModule` takes a parquet of metadata and a directory of structure
files it points at, and nothing else.  The columns that matter are `path` and
`example_id`, matching `path_column` / `id_column` in
`configs/dataset/unified/ted_dimers.yaml`.

Three files, two of which training consumes: `metadata_file` points at train
and `val_metadata_file` at val.  That path exists (`setup`,
`structure_data.py:810`) and is the only one that gives a deterministic split --
with `val_metadata_file` unset the module splits positionally on
`iloc[:n_train]`, so the split is whatever order the rows happen to be in.
`ted_dimers.yaml` relies on exactly that with `train_split: 0.99`, which is fine
for a million-row corpus and not fine for a few hundred antibody complexes.

There is no test dataloader: the module defines `train_dataloader` and
`val_dataloader` and nothing else, so `test.parquet` is not consumed by training
at all.  It is the input to the generation and evaluation path, which is why it
is written even though nothing in training reads it.

The split is drawn over **antigen homology groups**, not examples: stage 7
merges examples whose antigen chains cluster together at 40% identity, and a
group is assigned to exactly one split.  That is AbData's cross-split homology
exclusion (Origin-1 supplement S7.1, "we removed all entries containing an
antigen with greater than 40% sequence similarity to any antigen in the
relevant reference set") in the form that applies to a drawn rather than a
dated split.  Without it a validation antigen can be a near-copy of a training
antigen and the validation loss measures memorisation.

    python -m script_utils.abdata.s8_parquet
    python -m script_utils.abdata.s8_parquet --split-mode temporal
    python -m script_utils.abdata.s8_parquet --split-mode random   # leaks
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from script_utils.abdata.config import (
    BuildConfig,
    add_common_args,
    config_from_args,
    record_stage,
)


@functools.lru_cache(maxsize=4)
def _cdr_cysteine_examples(sidecar: Path) -> frozenset[str]:
    """Examples with a cysteine in any CDR, from the build's own sidecar.

    AbData excludes these from validation and test but not from training: a
    free cysteine in a CDR is a developability liability, so a hold-out
    without them measures the model on antibodies someone would actually make,
    while the structures are still real data to learn from.

    Read from the sidecar rather than from a sequence, because the sidecar is
    what defines which residues this build calls a CDR -- deriving it any
    other way could disagree with the mask the model is trained against.

    Cached on the path and filtered in Arrow rather than in Python: the
    sidecar is one row per residue (1.5 M for a 4.5 k-example build), and
    `_eval_eligible` is evaluated on three or four different frames per run,
    so the plain `to_pydict()` comprehension cost ~3 s and ~500 MB each time.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if not sidecar.exists():
        raise FileNotFoundError(
            f"{sidecar} missing; exclude_cdr_cysteines_from_eval needs "
            "stage 6's sidecar")
    t = pq.read_table(sidecar, columns=["example_id", "aa1", "cdr_id"])
    hit = pc.and_(pc.greater(t["cdr_id"], 0), pc.equal(t["aa1"], "C"))
    return frozenset(t.filter(hit)["example_id"].unique().to_pylist())


def _eval_eligible(df: pd.DataFrame, cfg: BuildConfig) -> pd.Series:
    """Per-example mask: may this example appear in a held-out split?

    AbData's resolution asymmetry.  With eval_max_resolution equal to
    max_resolution this is all-True and costs nothing; below it, the examples
    admitted by the relaxed corpus ceiling are train-only.  A missing or
    unparseable resolution is treated as ineligible: `require_resolution`
    normally makes that impossible, and if it is off, an unknown resolution is
    exactly what a hold-out should not be built on.
    """
    res = pd.to_numeric(df["resolution"], errors="coerce")
    ok = res.notna() & (res <= cfg.eval_max_resolution)
    if cfg.exclude_cdr_cysteines_from_eval:
        ok &= ~df["example_id"].isin(_cdr_cysteine_examples(cfg.sidecar_parquet))
    return ok


def _eval_eligible_groups(df: pd.DataFrame, cfg: BuildConfig) -> set[str]:
    """Antigen groups every one of whose examples clears the eval ceiling.

    Group-level rather than example-level because `_cluster_split` assigns
    whole antigen groups and the no-group-spans-two-splits invariant is what
    the homology exclusion rests on.  Dropping the coarse members of a drawn
    group would move them to train and put a training antigen in the same
    homology group as a validation one, which is the leak the whole stage
    exists to prevent.
    """
    ok = _eval_eligible(df, cfg)
    per_group = ok.groupby(df["antigen_group"]).all()
    return set(per_group[per_group].index)


def _cap_heldout_resolution(splits: dict[str, pd.DataFrame], cfg: BuildConfig
                            ) -> dict[str, pd.DataFrame]:
    """Drop over-ceiling examples from val and test, for the non-cluster modes.

    Dropped rather than moved to train: in "temporal" mode membership is
    defined by date, so moving a late example into train would leak across the
    date boundary, and in "random" mode the example simply leaves the hold-out.
    """
    for name in ("val", "test"):
        part = splits[name]
        if not len(part):
            continue
        ok = _eval_eligible(part, cfg)
        if not ok.all():
            logger.info(
                f"{name}: dropping {int((~ok).sum())} of {len(part)} examples "
                f"coarser than {cfg.eval_max_resolution} A (eval ceiling)")
            splits[name] = part[ok]
    return splits


def _random_split(df: pd.DataFrame, cfg: BuildConfig
                  ) -> dict[str, pd.DataFrame]:
    """Seeded random split, with the pinned entries forced into train.

    Pinned entries exist to connect the slice to the probe scripts, which means
    they have to be in the set the model actually trains on.
    """
    pinned = df[df["is_pinned"].astype(str).str.lower() == "true"]
    rest = df.drop(index=pinned.index)
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(rest))
    rest = rest.iloc[order].reset_index(drop=True)

    n_val = min(cfg.n_val, len(rest))
    n_test = min(cfg.n_test, max(0, len(rest) - n_val))
    val = rest.iloc[:n_val]
    test = rest.iloc[n_val:n_val + n_test]
    train = pd.concat([pinned, rest.iloc[n_val + n_test:]], ignore_index=True)
    return {"train": train, "val": val, "test": test}


def _temporal_split(df: pd.DataFrame, cfg: BuildConfig
                    ) -> dict[str, pd.DataFrame]:
    """Split on a PDB date, in three half-open windows.

    Which date is `cfg.temporal_date_field`.  Deposition is the leak-relevant
    one for a pretrained model -- a structure deposited before the pretraining
    cut-off may have been released after it, and the weights may still have
    seen a related entry -- so it stays this build's default.  Release is there
    to reproduce a published split defined on release dates; Origin-1's AbData
    is one ("complexes from PDB entries released before 2024-01-01 were
    included in training"), and re-splitting the same corpus on deposition
    would hold out different structures and void the comparison.

    `temporal_test_to` bounds the test window above.  Without it every
    structure newer than the published corpus lands in test, which is the
    opposite of matching it.
    """
    col = cfg.date_column
    if col not in df.columns:
        raise KeyError(
            f"temporal_date_field={cfg.temporal_date_field!r} needs a "
            f"{col!r} column")

    dates = pd.to_datetime(df[col], errors="coerce")
    undated = int(dates.isna().sum())
    if undated:
        logger.warning(f"{undated} examples have no {col} and go to train")
    val_from = pd.Timestamp(cfg.temporal_val_from)
    test_from = pd.Timestamp(cfg.temporal_test_from)
    test_to = pd.Timestamp(cfg.temporal_test_to) if cfg.temporal_test_to else None
    if test_from < val_from:
        raise ValueError(
            f"temporal_test_from ({test_from.date()}) precedes "
            f"temporal_val_from ({val_from.date()}): the windows would overlap")

    in_test = dates >= test_from
    if test_to is not None:
        beyond = int((dates > test_to).sum())
        if beyond:
            logger.info(
                f"{beyond} examples are dated after temporal_test_to "
                f"({test_to.date()}) and are dropped from every split")
        in_test &= dates <= test_to

    splits = {
        "train": df[dates.isna() | (dates < val_from)],
        "val": df[(dates >= val_from) & (dates < test_from)],
        "test": df[in_test],
    }
    for name, part in splits.items():
        logger.info(f"{name}: {len(part)} examples by {col}")
    return splits


def _split_budget(cfg: BuildConfig, want: int, n_examples: int, name: str) -> int:
    """Cap a split's size at a fraction of what was built.

    n_val is an absolute count sized for the corpus, and applying it unchanged
    to a small build starves training: 250 against the 161-example slice left
    6 training examples.  The cap keeps one config usable for both the proving
    slice and the full corpus.
    """
    if want <= 0:
        return 0
    cap = int(round(cfg.max_split_fraction * n_examples))
    if cap < want:
        logger.info(f"{name}: {want} requested but capped at {cap} "
                    f"({cfg.max_split_fraction:.0%} of {n_examples} examples)")
        return max(1, cap)
    return want


def _cluster_split(df: pd.DataFrame, cfg: BuildConfig
                   ) -> dict[str, pd.DataFrame]:
    """Draw whole antigen homology groups into val and test.

    Groups are drawn in a seeded random order, and a group is taken only when
    it fits the remaining budget.  Taking whatever came next instead lets one
    group swallow the whole split: the slice's largest antigen group holds 30
    of 163 examples, so a naive draw produced a 34-example validation set in
    which 30 shared a single antigen -- numerically the right size and useless
    as a validation set.  Skipping an oversized group costs nothing, because it
    simply stays in train.

    If nothing fits and the split is still empty, the smallest remaining group
    is taken anyway and the overshoot is reported: an empty validation set is
    worse than an oversized one.  Groups containing a pinned entry are never
    drawn.  A group is never split, which is the whole point of this mode.
    """
    pinned_groups = set(
        df.loc[df["is_pinned"].astype(str).str.lower() == "true", "antigen_group"])
    sizes = df.groupby("antigen_group").size()
    eligible = _eval_eligible_groups(df, cfg)
    drawable = [g for g in sizes.index
                if g not in pinned_groups and g in eligible]
    n_blocked = len(sizes) - len(pinned_groups) - len(drawable)
    if n_blocked > 0:
        blocked = int(sizes[[g for g in sizes.index
                             if g not in eligible]].sum())
        logger.info(
            f"{n_blocked} antigen groups ({blocked} examples) hold a structure "
            f"coarser than {cfg.eval_max_resolution} A and stay in train")

    rng = np.random.default_rng(cfg.seed)
    order = [drawable[i] for i in rng.permutation(len(drawable))]

    assignment: dict[str, str] = {g: "train" for g in sizes.index}
    budget = {"val": _split_budget(cfg, cfg.n_val, len(df), "val"),
              "test": _split_budget(cfg, cfg.n_test, len(df), "test")}
    for split in ("val", "test"):
        want = budget[split]
        if want <= 0:
            continue
        filled = 0
        remaining = []
        for g in order:
            size = int(sizes[g])
            if filled + size <= want:
                assignment[g] = split
                filled += size
            else:
                remaining.append(g)
        order = remaining
        if filled == 0 and order:
            g = min(order, key=lambda g: int(sizes[g]))
            order.remove(g)
            assignment[g] = split
            filled = int(sizes[g])
            logger.warning(
                f"{split}: no antigen group fits a budget of {want}; took "
                f"{g} with {filled} examples instead")
        if filled < want:
            logger.info(
                f"{split}: {filled} of {want} requested examples -- the "
                "remaining antigen groups are all too large to fit")

    assigned = df["antigen_group"].map(assignment)
    out = {name: df[assigned == name] for name in ("train", "val", "test")}
    for name, part in out.items():
        logger.info(f"{name}: {len(part)} examples over "
                    f"{part['antigen_group'].nunique()} antigen groups")
    return out


def _load(cfg: BuildConfig) -> tuple[pd.DataFrame, bool]:
    """Stage 7's table when it exists, else stage 6's.

    Clustering is required for split_mode="cluster" and for dedup; the other
    modes still run without it, which is what keeps a build reproducible when
    mmseqs is unavailable.
    """
    if cfg.clusters_parquet.exists():
        return pd.read_parquet(cfg.clusters_parquet), True
    src = cfg.cache / "written.parquet"
    if not src.exists():
        raise FileNotFoundError(f"{src} missing; run s6_write first")
    if cfg.split_mode == "cluster" or cfg.dedup_by_cluster:
        raise FileNotFoundError(
            f"{cfg.clusters_parquet} missing; run s7_cluster first, or pass "
            "--split-mode random --dedup-by-cluster false to skip clustering "
            "(which leaks homologous antigens across splits)")
    return pd.read_parquet(src), False


def assemble(cfg: BuildConfig) -> dict[str, pd.DataFrame]:
    df, clustered = _load(cfg)
    if df.empty:
        raise RuntimeError("nothing to assemble; stage 6 wrote no structures")

    # One row per example, ordered so the files are reproducible.
    df = df.drop_duplicates(subset=["example_id"]).sort_values(
        "example_id").reset_index(drop=True)

    n_before = len(df)
    if clustered and cfg.dedup_by_cluster:
        df = df[df["is_representative"]].reset_index(drop=True)
        logger.info(f"dedup by (antigen_group, fv_cluster): "
                    f"{n_before} -> {len(df)} examples")

    # The column the training sampler groups on.  Named `cluster` to match
    # `configs/dataset/unified/pdb_interfaces.yaml`, which already carries a
    # `cluster` column for the PDB interfaces corpus.
    if clustered:
        df["cluster"] = df["antigen_group"]

    if cfg.split_mode == "cluster":
        splits = _cluster_split(df, cfg)
    elif cfg.split_mode == "temporal":
        splits = _temporal_split(df, cfg)
    elif cfg.split_mode == "random":
        splits = _random_split(df, cfg)
    else:
        raise ValueError(f"unknown split_mode {cfg.split_mode!r}")
    # One site rather than one per branch: "cluster" mode is already a no-op
    # here (it admits only eligible groups in the first place), so a mode added
    # later gets the cap for free instead of tripping the assertion below.
    if cfg.split_mode != "cluster":
        splits = _cap_heldout_resolution(splits, cfg)

    # AbData applies its homology filter in one direction: filters defined on
    # the training set are applied to val and test.  For a dated split that
    # means dropping val/test examples homologous to a training example, which
    # is what this does.  The "cluster" mode cannot produce any.
    if clustered and cfg.split_mode != "cluster":
        train_groups = set(splits["train"]["antigen_group"])
        for name in ("val", "test"):
            part = splits[name]
            leaking = part["antigen_group"].isin(train_groups)
            if leaking.any():
                logger.warning(
                    f"{name}: dropping {int(leaking.sum())} of {len(part)} "
                    "examples whose antigen clusters with a training antigen")
                splits[name] = part[~leaking]
        val_groups = set(splits["val"]["antigen_group"])
        test = splits["test"]
        leaking = test["antigen_group"].isin(val_groups)
        if leaking.any():
            logger.warning(f"test: dropping {int(leaking.sum())} examples "
                           "homologous to a validation antigen")
            splits["test"] = test[~leaking]

    cfg.mkdirs()
    summary = {}
    for name, part in splits.items():
        part = part.reset_index(drop=True)
        dest = cfg.parquet / f"{name}.parquet"
        part.to_parquet(dest, index=False)
        summary[name] = {
            "n": len(part),
            "path": str(dest),
            "ig_type": part["ig_type"].value_counts().to_dict() if len(part) else {},
            "deposit_date_range": [str(part["deposit_date"].min()),
                                   str(part["deposit_date"].max())] if len(part) else [],
            "residues": {
                "min": int(part["n_residues_total"].min()),
                "median": int(part["n_residues_total"].median()),
                "max": int(part["n_residues_total"].max()),
            } if len(part) else {},
            "framework_tokens": {
                "min": int(part["n_framework"].min()),
                "median": int(part["n_framework"].median()),
                "max": int(part["n_framework"].max()),
            } if len(part) else {},
        }
        if len(part):
            res = pd.to_numeric(part["resolution"], errors="coerce")
            summary[name]["resolution"] = {
                "min": float(res.min()), "median": float(res.median()),
                "max": float(res.max()),
                "n_over_eval_ceiling": int((res > cfg.eval_max_resolution).sum()),
            }
        if clustered and len(part):
            summary[name]["n_antigen_groups"] = int(part["antigen_group"].nunique())
            summary[name]["n_fv_clusters"] = int(part["fv_cluster"].nunique())
        logger.info(f"{name}: {len(part)} examples -> {dest}")

    # No entry may appear in two splits: the split is by example, but an entry
    # contributes exactly one example after stage 5, so this is a cheap
    # assertion that stage 5's one-per-entry selection actually held.
    seen: dict[str, str] = {}
    for name, part in splits.items():
        for pdb_id in part["pdb_id"]:
            if pdb_id in seen and seen[pdb_id] != name:
                raise RuntimeError(
                    f"entry {pdb_id} appears in both {seen[pdb_id]} and {name}")
            seen[pdb_id] = name

    logger.info(f"no entry leaks across splits ({len(seen)} entries)")

    # The eval ceiling is the point of a relaxed training corpus, so it is
    # asserted rather than assumed: a held-out example above it would mean a
    # reported number came from a structure the build does not trust.
    for name in ("val", "test"):
        part = splits[name]
        if not len(part):
            continue
        bad = part[~_eval_eligible(part, cfg).values]
        if len(bad):
            raise RuntimeError(
                f"{name}: {len(bad)} examples are not eligible for a held-out "
                f"split (resolution ceiling {cfg.eval_max_resolution} A"
                + (", or a cysteine in a CDR"
                   if cfg.exclude_cdr_cysteines_from_eval else "")
                + f"); e.g. {bad['example_id'].iloc[0]}")
    logger.info(
        f"val/test are all <= {cfg.eval_max_resolution} A"
        + (" and free of CDR cysteines"
           if cfg.exclude_cdr_cysteines_from_eval else ""))

    # The homology assertion: no antigen group may span two splits.  This is
    # the invariant the whole clustering stage exists to establish, so it is
    # checked rather than assumed, for every split mode.
    if clustered:
        group_split: dict[str, str] = {}
        for name, part in splits.items():
            for group in part["antigen_group"]:
                if group in group_split and group_split[group] != name:
                    raise RuntimeError(
                        f"antigen group {group} appears in both "
                        f"{group_split[group]} and {name}: the splits leak "
                        "homologous antigens")
                group_split[group] = name
        logger.info(f"no antigen group spans two splits "
                    f"({len(group_split)} groups)")

    record_stage(cfg, "s8_parquet", {
        "split_mode": cfg.split_mode,
        "seed": cfg.seed,
        "clustered": clustered,
        "dedup_by_cluster": bool(clustered and cfg.dedup_by_cluster),
        "n_examples_before_dedup": n_before,
        "max_resolution": cfg.max_resolution,
        "eval_max_resolution": cfg.eval_max_resolution,
        "temporal_date_field": cfg.temporal_date_field,
        "exclude_cdr_cysteines_from_eval": cfg.exclude_cdr_cysteines_from_eval,
        "splits": summary,
        "n_entries": len(seen),
    })
    return splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    assemble(config_from_args(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
