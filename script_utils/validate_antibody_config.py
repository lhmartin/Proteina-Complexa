"""Does configs/training_antibody_fv.yaml build the model we think it does?

Checks, in order of how badly each would waste a training run:

1. The composed feature lists are IDENTICAL to the ones complexa.ckpt was
   trained with, read off the checkpoint's own hyper_parameters.cfg_exp.nn.  A
   single extra or missing feature changes an input dimension, and
   `_splice_pretrained_weights` resizes resizable linear_out* weights SILENTLY
   (zero-pad or truncate, train.py:231-247), so a mismatch costs a run rather
   than raising.

2. Every pretrained weight actually lands.  The splice drops non-resizable
   mismatches via load_state_dict(strict=False), which is also silent.  Any
   dropped or resized key is reported here.

3. LoRA replaces what we expect and nothing else: the adapter parameter count,
   that the frozen autoencoder is excluded, and that the adapters are the only
   trainable tensors.

4. The framework conditioning plumbs end to end: framework_dropout_prob reaches
   the feature, and a batch carrying a framework mask conditions on exactly the
   masked positions -- with `use_framework_feature`, not the inverse-folding
   flag.

Run from the repository root:
    .venv/bin/python script_utils/validate_antibody_config.py
"""

import os
import sys

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CKPT = "./ckpts/complexa.ckpt"
CONFIG_NAME = "training_antibody_fv"

ok = True


def check(label, passed, detail=""):
    global ok
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def main():
    print(f"composing configs/{CONFIG_NAME}.yaml")
    cfg_dir = os.path.join(os.getcwd(), "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=CONFIG_NAME)

    print(f"loading {CKPT}")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck_cfg = OmegaConf.create(ck["hyper_parameters"]["cfg_exp"])
    ck_nn = ck_cfg.get("nn")
    sd_ck = ck["state_dict"]

    # ---- 1. feature lists against the checkpoint's own ----
    print("\n1. feature lists vs the trained checkpoint")
    for key in ("feats_seq", "feats_cond_seq", "feats_pair_repr", "feats_pair_cond"):
        mine = list(cfg.nn.get(key) or [])
        theirs = list(ck_nn.get(key) or [])
        check(f"{key} ({len(mine)} entries)", mine == theirs,
              "" if mine == theirs else f"\n        config: {mine}\n        ckpt:   {theirs}")
    for key in ("token_dim", "nlayers", "nheads", "pair_repr_dim", "seq_sep_dim", "idx_emb_dim"):
        mine, theirs = cfg.nn.get(key), ck_nn.get(key)
        check(f"{key} = {mine}", mine == theirs, "" if mine == theirs else f"ckpt has {theirs}")
    # The checkpoint's config predates the ligand slot, so compare only the keys
    # it actually carries, then require every key it lacks to be disabled here --
    # an enabled slot the checkpoint never had would add an untrained projection.
    mine_concat = OmegaConf.to_container(cfg.nn.get("concat_features") or {})
    theirs_concat = OmegaConf.to_container(ck_nn.get("concat_features") or {})
    shared = {k: mine_concat.get(k) for k in theirs_concat}
    check("concat_features (keys the checkpoint has)", shared == theirs_concat,
          "" if shared == theirs_concat else f"\n        config: {shared}\n        ckpt:   {theirs_concat}")
    extra_on = {k: v for k, v in mine_concat.items() if k not in theirs_concat and v}
    check("no concat slot enabled that the checkpoint lacks", not extra_on,
          "" if not extra_on else f"{extra_on}")

    # ---- 2. build the model and splice the weights ----
    print("\n2. pretrained weights land")
    from proteinfoundation.proteina import Proteina
    from proteinfoundation.train import _splice_pretrained_weights

    model = Proteina(cfg)
    sd_model = model.state_dict()

    # Mirror what train.py does with this config, including the skip-prefix
    # override -- validating the default would validate a different run.
    skip = cfg.get("pretrain_splice_skip_prefixes", None)
    splice_kwargs = {"skip_prefixes": tuple(skip)} if skip is not None else {}
    print(f"       splice skip_prefixes = {splice_kwargs.get('skip_prefixes', '(default)')}")
    spliced = _splice_pretrained_weights(sd_model, sd_ck, **splice_kwargs)

    # Any checkpoint weight the splice drops is left at random init, and LoRA
    # then freezes it, so a dropped key whose shape MATCHES is a silent defect.
    droppable = tuple(splice_kwargs.get("skip_prefixes", ("nn.concat_pair_factory",)))
    shape_matched_drops = [
        k for k in sd_ck
        if k not in spliced and k in sd_model and sd_model[k].shape == sd_ck[k].shape
    ]
    check("no trained weight dropped that would have fit", not shape_matched_drops,
          "" if not shape_matched_drops else
          f"\n        {shape_matched_drops} would stay at random init AND frozen under LoRA"
          f"\n        (skip_prefixes={droppable})")

    resized, dropped = [], []
    for k, v in spliced.items():
        if k not in sd_model:
            dropped.append((k, tuple(v.shape), "absent from model"))
        elif sd_model[k].shape != v.shape:
            resized.append((k, tuple(v.shape), tuple(sd_model[k].shape)))
    missing = [k for k in sd_model if k not in spliced]

    check("no checkpoint key resized", not resized,
          "" if not resized else "\n        " + "\n        ".join(f"{k}: ckpt {a} -> model {b}" for k, a, b in resized))
    check("no checkpoint key dropped", not dropped,
          "" if not dropped else f"{len(dropped)} keys, first: {dropped[0]}")
    check("no model weight left uninitialised", not missing,
          "" if not missing else f"{len(missing)} keys, first: {missing[:3]}")

    out = model.load_state_dict(spliced, strict=False)
    check("load_state_dict reports nothing unexpected", not out.unexpected_keys,
          "" if not out.unexpected_keys else f"{len(out.unexpected_keys)}: {out.unexpected_keys[:3]}")

    # ---- 3. LoRA ----
    print("\n3. LoRA surface")
    import loralib as lora

    from proteinfoundation.utils.lora_utils import replace_lora_layers

    n_before = sum(p.numel() for p in model.parameters())
    replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                        cfg.lora.get("exclude_keys", ()))
    lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)

    added = sum(p.numel() for p in model.parameters()) - n_before
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ae_lora = sum(
        p.numel() for n, p in model.named_parameters() if "lora_" in n and n.startswith("autoencoder.")
    )
    non_lora_trainable = [
        n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n
    ]

    print(f"       flow model params {sum(p.numel() for n, p in model.named_parameters() if not n.startswith('autoencoder.') and 'lora_' not in n):,}")
    check(f"adapters added {added:,} params", added > 0)
    check("every trainable param is a LoRA param", not non_lora_trainable,
          "" if not non_lora_trainable else f"{len(non_lora_trainable)}: {non_lora_trainable[:3]}")
    check("trainable == added", trainable == added, f"trainable {trainable:,}")
    check("frozen autoencoder got no adapters", ae_lora == 0, f"{ae_lora:,}")

    # ---- 4. framework conditioning plumbing ----
    print("\n4. framework conditioning")
    feats = [m for m in model.modules() if type(m).__name__ == "OptionalResidueTypeSeqFeat"]
    check("OptionalResidueTypeSeqFeat present", len(feats) == 1, f"found {len(feats)}")
    if feats:
        f = feats[0]
        want = cfg.nn.get("framework_dropout_prob")
        check(f"framework_dropout_prob = {f.framework_dropout_prob}", f.framework_dropout_prob == want,
              "" if f.framework_dropout_prob == want else f"config says {want}")

        b, n = 2, 8
        fw = torch.zeros(b, n, dtype=torch.bool)
        fw[:, :5] = True
        batch = {
            "residue_type": torch.randint(0, 20, (b, n)),
            "mask": torch.ones(b, n, dtype=torch.bool),
            "framework_residue_mask": fw,
            "use_framework_feature": True,
        }
        f.eval()
        supplied = f(batch).sum(-1) > 0
        check("conditions on exactly the framework mask", bool(torch.equal(supplied, fw)))

        batch_inv = dict(batch)
        batch_inv["use_framework_feature"] = False
        batch_inv["use_residue_type_feature"] = True
        all_supplied = (f(batch_inv).sum(-1) > 0).all()
        check("inverse folding still supplies the whole sequence", bool(all_supplied))

        batch_off = dict(batch)
        batch_off["use_framework_feature"] = False
        # The zero branch sizes its output from a coordinate key, not from `mask`.
        batch_off["coords_nm"] = torch.zeros(b, n, 37, 3)
        check("no flag means no conditioning", bool((f(batch_off) == 0).all()))

    # ---- handler ----
    from proteinfoundation.utils.training_handlers import (
        handle_folding_n_inverse_folding,
        handle_framework_cond,
    )

    bt = handle_framework_cond({}, cfg.training)
    check("handler sets use_framework_feature", bt.get("use_framework_feature") is True)
    bt2 = handle_framework_cond({"use_residue_type_feature": True}, cfg.training)
    check("handler stands down on an inverse-folding batch",
          bt2.get("use_framework_feature") is False)
    bt3 = handle_folding_n_inverse_folding({}, cfg.training)
    check("inverse folding is off in this config",
          bt3["use_residue_type_feature"] is False and bt3["use_ca_coors_nm_feature"] is False)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
