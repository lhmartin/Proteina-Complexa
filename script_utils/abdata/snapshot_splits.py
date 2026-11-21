"""Freeze the splits and their structures so a rebuild cannot kill a live run.

This has now cost two runs.  Stage 6 rewrites every CIF in place and stage 8
rewrites the split parquets, and a training run reads structures lazily, one
per step -- so a rebuild that lands mid-run makes files briefly absent and
`structure_collate_fn` raises `All samples in batch failed to load` the moment
every sample in a batch misses.  At batch_size 1 that is any single miss.

It also cost a carved test split, which a stage-8 rerun silently replaced with
an empty one.

A snapshot copies the parquets and every structure they reference into one
directory and rewrites the `path` column to point inside it.  The live dataset
can then be rebuilt freely while a run is going, and the exact inputs stay
beside the run afterwards, which is what makes the result reproducible once
the corpus has moved on.  The corpus is ~80 MB, so this is cheap.

    python -m script_utils.abdata.snapshot_splits runs/20k
    python -m script_utils.abdata.snapshot_splits runs/20k --splits train,val

Point a run at it with:
    dataset.datamodule.metadata_file=<dir>/train.parquet
    dataset.datamodule.val_metadata_file=<dir>/val.parquet
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys


def snapshot(dest: str, split_dir: str, splits) -> int:
    import pandas as pd

    struct_dir = os.path.join(dest, "structures")
    os.makedirs(struct_dir, exist_ok=True)
    total_rows = total_files = 0

    for split in splits:
        src = os.path.join(split_dir, f"{split}.parquet")
        if not os.path.exists(src):
            print(f"  {split}: no parquet at {src}")
            continue
        df = pd.read_parquet(src)
        if df.empty:
            print(f"  {split}: empty, nothing to snapshot")
            df.to_parquet(os.path.join(dest, f"{split}.parquet"), index=False)
            continue
        missing = []
        for n, r in df.iterrows():
            p = r["path"]
            if not os.path.exists(p):
                # Recorded rather than skipped: a run against a snapshot that
                # silently lost examples would report a number for a split
                # that is not the split it names.
                missing.append(r["example_id"])
                continue
            dst = os.path.join(struct_dir, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
                total_files += 1
            df.at[n, "path"] = os.path.abspath(dst)
        if missing:
            print(f"  {split}: {len(missing)} structure(s) missing from the live "
                  f"corpus, e.g. {missing[:3]}")
            df = df[~df.example_id.isin(missing)]
        df.to_parquet(os.path.join(dest, f"{split}.parquet"), index=False)
        total_rows += len(df)
        print(f"  {split}: {len(df)} rows")

    return total_rows, total_files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dest", help="directory to write the snapshot into")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--split-dir",
                    default=os.path.join(os.environ.get("DATA_PATH", "data"),
                                         "abdata", "parquet"))
    args = ap.parse_args(argv)

    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2
    if os.path.exists(os.path.join(args.dest, "train.parquet")):
        print(f"{args.dest} already holds a snapshot; refusing to overwrite it "
              "(a run may be using it)")
        return 1

    os.makedirs(args.dest, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    print(f"snapshotting {', '.join(splits)} into {args.dest}")
    rows, files = snapshot(args.dest, args.split_dir, splits)
    print(f"{rows} rows, {files} structures copied")
    print(f"\npoint a run at it with:\n"
          f"  dataset.datamodule.metadata_file={os.path.abspath(args.dest)}/train.parquet\n"
          f"  dataset.datamodule.val_metadata_file={os.path.abspath(args.dest)}/val.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
