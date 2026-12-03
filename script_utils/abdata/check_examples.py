"""Reject examples the model cannot represent, before a run hits them.

Two failures were found this way, both in `9c7f_C_D`, and both of them reach
the GPU as something unreadable rather than as a message about data:

1. `residue_type` outside 0..19.  `ResidueTypeSeqFeat` does
   `F.one_hot(rtype, num_classes=20)` (`old_feature_factory.py:843`), and the
   loader encodes an unmappable residue as UNK = 21.  `one_hot` is a scatter,
   so the symptom is a device-side assert -- "index out of bounds" from
   ScatterGatherKernel.cu, with no example id, no field name, and a stack
   pointing at whatever CUDA call happened to synchronise next.  In 9c7f_C_D
   it is one PCA (pyroglutamate) residue out of 229.

2. An unexpected number of chains on the binder axis.  paired_fv must be
   exactly VH + VL and vhh exactly one domain.  9c7f_C_D has three, because a
   single antigen token stayed on the binder axis while the other seven went
   to the target: the model is asked to generate a residue that belongs to the
   antigen.  Nothing crashes -- it silently corrupts the example, and breaks
   `cent_d`, which needs exactly two domains to mean anything.

Neither is a model problem and neither should cost a training run.  At
batch_size 1 one bad example is fatal, since `structure_collate_fn` raises
once every sample in a batch fails.

    python -m script_utils.abdata.check_examples                  # report
    python -m script_utils.abdata.check_examples --drop           # and exclude
    python -m script_utils.abdata.check_examples --splits val

`--drop` rewrites the split parquet without the failing rows and writes those
rows to `<split>.excluded.parquet` with the reason, so an exclusion is a
record rather than a deletion.
"""

from __future__ import annotations

import argparse
import os
import sys

# The model's residue alphabet: 0=ALA .. 19=VAL, exactly the 20 standard amino
# acids.  The loader's encoding puts UNK at 21, which is why anything above 19
# is a residue the model has no slot for rather than a rare amino acid.
MAX_RESIDUE_TYPE = 19

# Chains expected on the binder axis per ig_type.  scfv is deliberately absent:
# the observed builds have two chains where the linker is unresolved, and
# whether that should be one chain is a modelling question, not corruption.
EXPECTED_CHAINS = {"paired_fv": 2, "vhh": 1}


def alphabet_problem(residue_type) -> str | None:
    """Reason this example's residue types are unusable, or None."""
    import torch

    rt = torch.as_tensor(residue_type)
    if rt.numel() == 0:
        return "no residues"
    hi = int(rt.max())
    if hi > MAX_RESIDUE_TYPE:
        n = int((rt > MAX_RESIDUE_TYPE).sum())
        return (f"residue_type {hi} > {MAX_RESIDUE_TYPE} at {n} of {rt.numel()} positions "
                f"(the model one-hots 20 classes, so this asserts on device)")
    if int(rt.min()) < 0:
        return f"residue_type {int(rt.min())} < 0"
    return None


def chain_count_problem(ig_type: str, n_chains: int) -> str | None:
    """Reason this example's chain count is wrong for its type, or None."""
    want = EXPECTED_CHAINS.get(ig_type)
    if want is None or n_chains == want:
        return None
    return (f"{n_chains} chains on the binder axis, expected {want} for {ig_type} "
            "(an extra chain means non-Fv tokens are being generated)")


def scan(parquet_path: str, config_name: str = "training_antibody_fv"):
    """[(example_id, reason)] for every example in a split that must be excluded."""
    import hydra
    import pandas as pd
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    meta = pd.read_parquet(parquet_path)
    if meta.empty:
        return [], 0

    with initialize_config_dir(version_base=None,
                               config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name=config_name)
    with open_dict(cfg):
        cfg.dataset.datamodule.metadata_file = parquet_path
        cfg.dataset.datamodule.val_metadata_file = parquet_path
        cfg.dataset.datamodule.batch_size = 1
        cfg.dataset.datamodule.num_workers = 0
        # Cluster sampling would visit examples by weight; every row must be
        # checked exactly once, so the dataset is indexed directly below.
        cfg.dataset.datamodule.cluster_column = None
    dm = hydra.utils.instantiate(cfg.dataset.datamodule)
    dm.setup("fit")
    ds = dm.train_dataset

    bad = []
    for k in range(len(ds)):
        eid = meta.example_id.iloc[k]
        ig = meta.ig_type.iloc[k] if "ig_type" in meta.columns else None
        try:
            g = ds[k]
        except Exception as exc:
            bad.append((eid, f"failed to load: {str(exc)[:120]}"))
            continue
        why = alphabet_problem(getattr(g, "residue_type", []))
        if why is None and ig is not None:
            n_ch = int(len(torch.unique(torch.as_tensor(g.chains))))
            why = chain_count_problem(ig, n_ch)
        if why:
            bad.append((eid, why))
    return bad, len(ds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--drop", action="store_true",
                    help="rewrite each split without the failing examples")
    ap.add_argument("--split-dir",
                    default=os.path.join(os.environ.get("DATA_PATH", "data"),
                                         "abdata", "parquet"))
    args = ap.parse_args(argv)

    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2

    import pandas as pd

    total_bad = 0
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        p = os.path.join(args.split_dir, f"{split}.parquet")
        if not os.path.exists(p):
            print(f"{split}: no parquet at {p}")
            continue
        bad, n = scan(p)
        total_bad += len(bad)
        if not bad:
            print(f"{split}: {n} examples, all usable")
            continue
        print(f"{split}: {n} examples, {len(bad)} unusable")
        for eid, why in bad:
            print(f"   {eid}: {why}")
        if not args.drop:
            continue
        meta = pd.read_parquet(p)
        drop_ids = {eid for eid, _ in bad}
        reasons = dict(bad)
        removed = meta[meta.example_id.isin(drop_ids)].copy()
        removed["excluded_reason"] = removed.example_id.map(reasons)
        kept = meta[~meta.example_id.isin(drop_ids)]
        # The removed rows are written first: if anything fails after this, the
        # record of what was dropped exists before the split shrinks.
        ex_path = os.path.join(args.split_dir, f"{split}.excluded.parquet")
        if os.path.exists(ex_path):
            prev = pd.read_parquet(ex_path)
            removed = pd.concat([prev, removed], ignore_index=True).drop_duplicates(
                subset=["example_id"], keep="last")
        removed.to_parquet(ex_path, index=False)
        kept.to_parquet(p, index=False)
        print(f"   dropped {len(bad)}: {split}.parquet now {len(kept)} rows; "
              f"the removed rows and reasons are in {os.path.basename(ex_path)}")

    if total_bad and not args.drop:
        print("\nnothing was changed; pass --drop to exclude these from the splits")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
