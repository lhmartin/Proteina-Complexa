"""Carve a test split out of train, by whole antigen homology groups.

`test.parquet` is empty because `BuildConfig.n_test` defaults to 0, so there is
no untouched hold-out: val is the only held-out set, and val is what every
checkpoint decision reads.  Tuning on val and then reporting val is reporting
training performance with extra steps.

Rebuilding the splits through stage 8 would regenerate train and val as well,
discarding the current val and the `check_examples` exclusions.  The split
parquets already carry `antigen_group` -- stage 7's homology grouping, with
zero overlap between train and val -- so the hold-out can be carved directly,
and the property that matters is preserved: no antigen group spans two splits,
which is what stops a test antigen being a near-copy of a training one.

Groups containing a pinned example are never taken: `is_pinned` means the
builder forced that example into train deliberately.

    python -m script_utils.abdata.carve_test_split --dry-run
    python -m script_utils.abdata.carve_test_split
    python -m script_utils.abdata.carve_test_split --fraction 0.12 --seed 7
"""

from __future__ import annotations

import argparse
import os
import sys

GROUP_COL = "antigen_group"
# At least this many of each type, so the hold-out can say something about both
# the paired case and the single-domain case rather than whichever the shuffle
# favoured.  vhh is 31 of 144, so two is a low bar that random selection can
# still miss.
MIN_PER_TYPE = {"paired_fv": 6, "vhh": 2}


def truthy(series):
    """Boolean mask from a column that may hold real bools or their names.

    `is_pinned` comes back from parquet as the STRINGS 'True'/'False' in these
    builds, and `.astype(bool)` on a non-empty string is True -- which silently
    marked all 144 train examples as pinned and left nothing eligible for the
    hold-out.  A split that comes out empty for this reason looks like a
    configuration problem, not a bug, so it is worth coercing explicitly.
    """
    return series.map(
        lambda v: v is True if isinstance(v, bool)
        else str(v).strip().lower() in ("true", "1", "yes", "t"))


def choose_groups(groups, fraction, seed, min_per_type=None):
    """Whole groups to move to test, as a list of group ids.

    `groups` maps group id -> list of ig_type for its examples.  Selection is
    by whole group and deterministic given the seed.  The budget is a fraction
    of all examples, but a group is never split to hit it exactly, so the
    result lands at or just over the budget.
    """
    import random

    min_per_type = dict(min_per_type or {})
    total = sum(len(v) for v in groups.values())
    budget = max(1, int(round(fraction * total)))

    order = sorted(groups)  # deterministic before shuffling
    random.Random(seed).shuffle(order)

    picked, n, have = [], 0, {}
    # First pass: fill the budget.
    for g in order:
        if n >= budget:
            break
        picked.append(g)
        n += len(groups[g])
        for t in groups[g]:
            have[t] = have.get(t, 0) + 1
    # Second pass: top up any type the budget pass left short.  This can push
    # the split slightly over budget, which is the right trade -- a hold-out
    # with no vhh in it cannot measure the single-domain case at all.
    for t, want in min_per_type.items():
        for g in order:
            if have.get(t, 0) >= want:
                break
            if g in picked or t not in groups[g]:
                continue
            picked.append(g)
            n += len(groups[g])
            for tt in groups[g]:
                have[tt] = have.get(tt, 0) + 1
    return picked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fraction", type=float, default=0.1,
                    help="share of train to hold out (default 0.1, matching "
                         "BuildConfig.max_split_fraction)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--split-dir",
                    default=os.path.join(os.environ.get("DATA_PATH", "data"),
                                         "abdata", "parquet"))
    args = ap.parse_args(argv)

    import pandas as pd

    tr_p = os.path.join(args.split_dir, "train.parquet")
    te_p = os.path.join(args.split_dir, "test.parquet")
    va_p = os.path.join(args.split_dir, "val.parquet")
    train = pd.read_parquet(tr_p)
    val = pd.read_parquet(va_p) if os.path.exists(va_p) else None
    existing_test = pd.read_parquet(te_p) if os.path.exists(te_p) else None

    if GROUP_COL not in train.columns:
        print(f"train.parquet has no {GROUP_COL} column; "
              "rebuild through stage 8 instead of carving")
        return 2
    if existing_test is not None and len(existing_test):
        print(f"test.parquet already holds {len(existing_test)} examples; "
              "refusing to overwrite a hold-out that exists")
        return 1

    eligible = train[~truthy(train["is_pinned"])] if "is_pinned" in train.columns else train
    n_pinned = len(train) - len(eligible)

    groups = {}
    for g, sub in eligible.groupby(GROUP_COL):
        groups[g] = list(sub.ig_type) if "ig_type" in sub.columns else [None] * len(sub)

    picked = choose_groups(groups, args.fraction, args.seed, MIN_PER_TYPE)
    take = train[train[GROUP_COL].isin(picked)]
    keep = train[~train[GROUP_COL].isin(picked)]

    print(f"train: {len(train)} examples in {train[GROUP_COL].nunique()} antigen groups"
          + (f" ({n_pinned} pinned, never eligible)" if n_pinned else ""))
    print(f"test:  {len(take)} examples from {len(picked)} whole groups "
          f"({len(take) / len(train):.0%} of train)")
    if "ig_type" in train.columns:
        print(f"   test mix:  {take.ig_type.value_counts().to_dict()}")
        print(f"   train mix: {keep.ig_type.value_counts().to_dict()}")

    # The whole point of carving by group: verify it, rather than trust it.
    leak = set(keep[GROUP_COL]) & set(take[GROUP_COL])
    print(f"   antigen-group overlap train/test: {len(leak)}")
    if val is not None and GROUP_COL in val.columns:
        print(f"   antigen-group overlap val/test:   "
              f"{len(set(val[GROUP_COL]) & set(take[GROUP_COL]))}")
        print(f"   pdb_id overlap val/test:          "
              f"{len(set(val.pdb_id) & set(take.pdb_id))}")
    print(f"   pdb_id overlap train/test:        "
          f"{len(set(keep.pdb_id) & set(take.pdb_id))}")
    if leak:
        print("REFUSING: a group would span both splits")
        return 1

    if args.dry_run:
        print("\ndry run; nothing written")
        print("   would hold out: " + ", ".join(sorted(take.example_id)))
        return 0

    take.to_parquet(te_p, index=False)
    keep.to_parquet(tr_p, index=False)
    print(f"\nwrote {te_p} ({len(take)}) and rewrote {tr_p} ({len(keep)})")
    print("   held out: " + ", ".join(sorted(take.example_id)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
