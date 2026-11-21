"""Does a real collated batch carry the framework conditioning we expect?

The config validator (validate_antibody_config.py) proves the MODEL is right.
This proves the DATA reaching it is right, which is the other half and the one
that fails silently: `structure_collate_fn` wraps every field in a try/except
and only logs a warning on failure (structure_data.py:679), so a mask that does
not survive collation disappears without stopping the run.

Checks:

1. `framework_residue_mask` arrives, as [b, n] over the binder axis, not
   compacted onto the framework token group's [b, k] axis.  The per-residue
   channel reads the binder-axis mask; the [k] gather is the concat arm.
2. Its per-sample count matches `n_framework` in the parquet, so the mask that
   arrives is the mask the build wrote.
3. It is a strict subset of the binder: CDR positions are left free.  A mask
   that covers everything is inverse folding wearing a framework's name.
4. The feature conditions on exactly those positions, through the real
   FeatureFactory rather than a hand-built call.
5. The supplied residue types agree with the structure's own sequence at those
   positions -- the property `verify_identity` is meant to guarantee.

Run from the repository root, with .env sourced (needs DATA_PATH):
    .venv/bin/python script_utils/validate_antibody_batch.py
"""

import os
import sys

import pandas as pd
import torch
from hydra import compose, initialize_config_dir

CONFIG_NAME = "training_antibody_fv"
ok = True


def check(label, passed, detail=""):
    global ok
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2

    cfg_dir = os.path.join(os.getcwd(), "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=CONFIG_NAME)

    import hydra

    print("building the datamodule")
    dm = hydra.utils.instantiate(cfg.dataset.datamodule)
    dm.setup("fit")
    loader = dm.train_dataloader()

    print("pulling one batch")
    batch = next(iter(loader))
    b = int(batch["nsamples"])
    n = int(batch["nres"])
    print(f"       batch of {b}, binder axis {n}, keys {len(batch)}")

    # ---- 0. the padding mask tells the truth ----
    # `mask` is built from Data.num_nodes, which is set at construction from the
    # whole structure and is not derived from the tensors, so a crop or a
    # target filter that forgets to update it leaves `mask` marking padding as
    # real residues.  Every feature multiplies by it, so those positions enter
    # the loss as residues to design.  `binder_residue_count` is written by
    # FilterTargetResiduesTransform from the tensors themselves.
    print("\n0. the binder padding mask matches the real residue count")
    mask0 = batch["mask"].bool()
    if "binder_residue_count" in batch:
        real = [int(x) for x in batch["binder_residue_count"]]
        got = mask0.sum(-1).tolist()
        check(f"mask counts {got} == binder_residue_count {real}", got == real)
        check(f"pad size {n} is not far above the largest sample ({max(real)})",
              n <= max(real) + 1, "" if n <= max(real) + 1 else "padding is mostly ghost residues")
    coords_len = batch["coords"].shape[1]
    check(f"coords second dim {coords_len} == pad size {n}", coords_len == n)

    # ---- 1. the mask arrives on the binder axis ----
    print("\n1. framework_residue_mask survives collation")
    present = "framework_residue_mask" in batch
    check("key present", present)
    if not present:
        print("       keys:", sorted(k for k in batch if isinstance(k, str))[:40])
        print("\nSOME CHECKS FAILED")
        return 1
    fw = batch["framework_residue_mask"]
    check(f"shape {tuple(fw.shape)} is [b, n] = [{b}, {n}]", tuple(fw.shape) == (b, n))

    # ---- 2. counts match the parquet ----
    print("\n2. counts match what the build wrote")
    meta = pd.read_parquet(cfg.dataset.datamodule.metadata_file).set_index("example_id")
    ids = batch.get("sample_id") or batch.get("example_id")
    counts = fw.bool().sum(-1).tolist()
    if ids is not None:
        ids = list(ids)
        expected = [int(meta.loc[i, "n_framework"]) if i in meta.index else None for i in ids]
        for i, got, want in zip(ids, counts, expected):
            if want is None:
                check(f"{i}: {got} framework positions", True, "(not in metadata, count unchecked)")
            else:
                check(f"{i}: {got} framework positions", got == want, "" if got == want else f"parquet says {want}")
    else:
        lo, hi = int(meta.n_framework.min()), int(meta.n_framework.max())
        for c in counts:
            check(f"{c} framework positions within the build's range {lo}-{hi}", lo <= c <= hi)

    # ---- 3. strict subset ----
    print("\n3. the mask is a strict subset of the binder")
    mask = batch["mask"].bool()
    for i in range(b):
        n_res = int(mask[i].sum())
        n_fw = int((fw[i].bool() & mask[i]).sum())
        free = n_res - n_fw
        check(f"sample {i}: {n_fw} of {n_res} supplied, {free} free", 0 < n_fw < n_res,
              "" if 0 < n_fw < n_res else "mask covers everything or nothing")
    outside = int((fw.bool() & ~mask).sum())
    check("no framework position in the padding", outside == 0, f"{outside}")

    # ---- 4. through the real feature factory ----
    print("\n4. the feature conditions on exactly those positions")
    from proteinfoundation.nn.feature_factory.seq_feats import OptionalResidueTypeSeqFeat
    from proteinfoundation.utils.training_handlers import handle_framework_cond

    batch = handle_framework_cond(batch, cfg.training)
    check("handler set use_framework_feature", batch.get("use_framework_feature") is True)

    feat = OptionalResidueTypeSeqFeat(framework_dropout_prob=cfg.nn.get("framework_dropout_prob", 0.0))
    feat.eval()
    out = feat(batch)
    supplied = out.sum(-1) > 0
    want = fw.bool() & mask
    check(f"feature output {tuple(out.shape)}", tuple(out.shape) == (b, n, 20))
    check("supplied positions == framework mask", bool(torch.equal(supplied, want)),
          "" if torch.equal(supplied, want) else
          f"{int((supplied ^ want).sum())} positions differ")
    check("no missing-mask fallback was triggered", not feat._has_logged_missing_mask)

    # ---- 5. the supplied identities are the structure's own ----
    print("\n5. supplied residue types agree with the structure")
    rt = batch["residue_type"]
    onehot_idx = out.argmax(-1)
    agree = (onehot_idx == rt) | ~want
    check("one-hot matches residue_type at every supplied position", bool(agree.all()),
          "" if agree.all() else f"{int((~agree).sum())} mismatches")
    in_range = ((rt >= 0) & (rt < 20)) | ~want
    check("every supplied residue type is a canonical 0-19", bool(in_range.all()))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
