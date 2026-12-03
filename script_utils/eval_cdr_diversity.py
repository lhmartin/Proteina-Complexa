"""Does the model write DIFFERENT CDRs for the same target, before and after training?

A panel of designs that are all the same design is one design.  Framework
conditioning already fixes the scaffold and the fine-tune fixes the VH-VL
arrangement, so the only thing left for the model to vary is the loops -- and
nothing measured so far has checked whether it does.

For each target this samples N seeds from one FIXED conditioning batch, so
every difference between samples comes from the model and not from different
inputs, and reports per CDR loop:

    identity    mean pairwise sequence identity across the N samples.
                100% means the model wrote the same loop every time.
    unique      how many distinct sequences the N samples contain.
    rmsd        mean pairwise loop-backbone RMSD after superposing each
                sample ON ITS OWN FRAMEWORK, so it measures how differently
                the loop sits on a common scaffold rather than how
                differently the whole binder is posed.
    recovery    mean identity to the REAL loop.

Diversity alone is not a goal -- noise is maximally diverse -- so recovery and
the usual structural metrics are reported beside it, and every diversity
figure is also computed over the subset of samples that fold acceptably
(per-chain RMSD under CD_RMSD_MAX).  A model that is diverse only in its bad
samples has not earned the number.

One limit, stated because it bounds the conclusion: the designed span is fixed
by the framework conditioning, so every sample of a given loop has the SAME
LENGTH.  Length diversity, which is a large part of real CDR-H3 variation, is
not something this setup can produce and is reported as absent rather than as
zero.

    CD_LORA=<ckpt> .venv/bin/python script_utils/eval_cdr_diversity.py
    CD_SPLIT_DIR=runs/full_hs CD_N=8 CD_SEEDS=16 .venv/bin/python script_utils/eval_cdr_diversity.py

Knobs: CD_SPLIT_DIR, CD_SPLIT (test), CD_LORA (none = untrained baseline),
CD_SEEDS (10), CD_N (first N examples), CD_SAMPLE_STEPS (400), CD_TAG,
CD_RMSD_MAX (2.0), CD_WORKERS, EXP_WANDB=0.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from script_utils.ab_metrics import (  # noqa: E402
    LOOP_ORDER,
    apply_superpose,
    comparable_group_key,
    geometry_from_cond,
    loops_from_cond,
    mean_pairwise_identity,
    mean_pairwise_pss,
    mean_pairwise_rmsd,
    mean_pairwise_rmsd_self_aligned,
    score,
    seq_to_str,
    superpose,
)
from script_utils.exp_logging import ExpRun  # noqa: E402

SPLIT = os.environ.get("CD_SPLIT", "test")
LORA_PATH = os.environ.get("CD_LORA", "")
N_SEEDS = int(os.environ.get("CD_SEEDS", "10"))
NSTEPS_SAMPLE = int(os.environ.get("CD_SAMPLE_STEPS", "400"))
LIMIT = int(os.environ.get("CD_N", "0"))
TAG = os.environ.get("CD_TAG", "")
RMSD_MAX = float(os.environ.get("CD_RMSD_MAX", "2.0"))
WORKERS = int(os.environ.get("CD_WORKERS", "0"))
SPLIT_DIR = os.environ.get(
    "CD_SPLIT_DIR",
    os.path.join(os.environ.get("DATA_PATH", "data"), "abdata", "parquet"))


def framework_idx(cond, n):
    m = cond["framework_residue_mask"][0][:n].bool().cpu().numpy()
    return np.flatnonzero(m)


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2

    import hydra
    import loralib as lora
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    from proteinfoundation.proteina import Proteina
    from proteinfoundation.train import _splice_pretrained_weights
    from proteinfoundation.utils.lora_utils import replace_lora_layers
    from proteinfoundation.utils.sample_utils import sample_formatting

    split_p = os.path.join(SPLIT_DIR, "parquet", f"{SPLIT}.parquet")
    if not os.path.exists(split_p):
        split_p = os.path.join(SPLIT_DIR, f"{SPLIT}.parquet")
    meta = pd.read_parquet(split_p)
    if meta.empty:
        print(f"{split_p} is empty")
        return 2
    ids = list(meta.example_id)[:LIMIT] if LIMIT else list(meta.example_id)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework_cond", "out",
                       f"cdr_{SPLIT}" + (f"_{TAG}" if TAG else ""))
    os.makedirs(out, exist_ok=True)
    cond_dir = os.path.join(out, "inputs")
    os.makedirs(cond_dir, exist_ok=True)
    cond_parquets = {}
    for i in ids:
        p = os.path.join(cond_dir, f"{i}.parquet")
        meta[meta.example_id == i].to_parquet(p, index=False)
        cond_parquets[i] = p

    with initialize_config_dir(version_base=None, config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name="training_antibody_fv")
    with open_dict(cfg):
        cfg.dataset.datamodule.batch_size = 1
        cfg.dataset.datamodule.num_workers = WORKERS
        cfg.dataset.datamodule.cluster_column = None
        cfg.nn.framework_dropout_prob = 0.0
        sc = next((c for c in (
            os.path.join(SPLIT_DIR, "sidecars", "framework_sidecar.parquet"),
            os.path.join(SPLIT_DIR, "framework_sidecar.parquet"))
            if os.path.exists(c)), None)
        if sc:
            for t in cfg.dataset.datamodule.atom37_transforms:
                if "FrameworkSidecarTransform" in str(t.get("_target_", "")):
                    t["sidecar_path"] = sc

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    trained = bool(LORA_PATH)
    print(f"device {dev}, split {SPLIT} ({len(ids)} examples), {N_SEEDS} seeds/target, "
          f"adapters: {LORA_PATH or 'NONE (untrained baseline)'}")

    exp = ExpRun(
        name=f"cdr_diversity_{SPLIT}" + (f"_{TAG}" if TAG else ""),
        group="cdr_diversity",
        tags=["cdr_diversity", SPLIT] + ([TAG] if TAG else [])
             + (["trained"] if trained else ["untrained"]),
        notes="Does the model write different CDRs for the same target? "
              "N seeds from one fixed conditioning batch per target; identity, "
              "unique count and loop RMSD per CDR, beside recovery and fold quality.",
        config={"split": SPLIT, "n_examples": len(ids), "seeds": N_SEEDS,
                "sample_steps": NSTEPS_SAMPLE, "lora": LORA_PATH or None,
                "trained": trained, "rmsd_max": RMSD_MAX, "tag": TAG,
                "fixed_length_spans": True},
    )
    with exp:
        model = Proteina(cfg)
        replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                            cfg.lora.get("exclude_keys", ()))
        lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
        ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
        skip = cfg.get("pretrain_splice_skip_prefixes", None)
        kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
        model.load_state_dict(
            _splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw), strict=False)
        del ckpt
        if trained:
            sd = torch.load(LORA_PATH, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            if not any("lora_" in k for k in sd):
                print(f"{LORA_PATH} holds no lora_ keys; refusing to call this trained")
                return 2
            nz = sum(1 for k, v in sd.items() if "lora_B" in k and float(v.abs().sum()) > 0)
            model.load_state_dict(sd, strict=False)
            print(f"loaded adapters; {nz} lora_B tensors non-zero"
                  + ("" if nz else "  <-- all zero: this IS the untrained model"))
        model.eval().to(dev)
        sampling_cfg = OmegaConf.load("./configs/pipeline/model_sampling.yaml")

        rows, per_example = [], {}
        for i in ids:
            with open_dict(cfg):
                cfg.dataset.datamodule.metadata_file = cond_parquets[i]
                cfg.dataset.datamodule.val_metadata_file = cond_parquets[i]
            dm_i = hydra.utils.instantiate(cfg.dataset.datamodule)
            try:
                dm_i.setup("fit")
                cond = next(iter(dm_i.train_dataloader()))
            except Exception as exc:
                print(f"  {i}: SKIPPED ({str(exc)[:80]})")
                continue
            g, why = geometry_from_cond(cond)
            if g is None:
                print(f"  {i}: SKIPPED ({why})")
                continue
            n = g["n"]
            loops = loops_from_cond(cond, n)
            if not loops:
                print(f"  {i}: SKIPPED (no CDR labels)")
                continue
            fw_i = framework_idx(cond, n)
            # Origin-1 groups comparable designs by (target, CDR lengths,
            # framework length) before pooling pairwise RMSDs, because pooling
            # across different loop lengths adds a length effect that is not
            # conformational diversity.  One conditioning batch per target
            # means each of our targets IS one such group; the key is recorded
            # so several targets sharing a configuration can be pooled.
            gkey = comparable_group_key(loops, len(fw_i))
            real_ca = cond["coords_nm"][0][:n, 1, :].cpu().numpy() * 10.0
            real_seq = g["seq_true"]

            # Sample N seeds from ONE conditioning batch: every difference
            # between samples is the model's, not the input's.
            samples = []
            for seed in range(N_SEEDS):
                batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cond.items()}
                batch["nsamples"] = 1
                batch["nres"] = int(cond["mask"].shape[1])
                batch["batch_size"] = 1
                batch["use_framework_feature"] = True
                batch["use_residue_type_feature"] = False
                batch["use_ca_coors_nm_feature"] = False
                torch.manual_seed(seed)
                with torch.no_grad():
                    gen = model.fm.full_simulation(
                        batch=batch, predict_for_sampling=model.predict_for_sampling,
                        nsteps=NSTEPS_SAMPLE, nsamples=1, n=batch["nres"],
                        self_cond=sampling_cfg.args.self_cond,
                        sampling_model_args=sampling_cfg.model, device=torch.device(dev))
                    prots = sample_formatting(
                        x=gen, extra_info={"mask": batch["mask"]},
                        ret_mode="coors37_n_aatype",
                        data_modes=list(model.fm.data_modes),
                        autoencoder=model.autoencoder)
                c37 = prots["coors"][0].detach().cpu().numpy()[:n]
                aat = prots["residue_type"][0].long().cpu().numpy()[:n]
                m = score(c37, aat, g)
                samples.append({"c37": c37, "aat": aat, "m": m})

            good = [s for s in samples
                    if s["m"]["rmsd_h"] < RMSD_MAX and s["m"]["rmsd_l"] < RMSD_MAX]
            print(f"\n{i}: {len(samples)} samples, {len(good)} fold within "
                  f"{RMSD_MAX} A on both chains")

            for loop, idx in sorted(loops.items(), key=lambda kv: LOOP_ORDER.index(kv[0])
                                    if kv[0] in LOOP_ORDER else 99):
                for subset, label in ((samples, "all"), (good, "good")):
                    if not subset:
                        continue
                    seqs = [seq_to_str(s["aat"], idx) for s in subset]
                    ident, uniq = mean_pairwise_identity(seqs)
                    # Superpose each sample on its own framework before
                    # comparing loops, so a rigid-body difference in the whole
                    # binder is not counted as loop diversity.
                    aligned = []
                    for s in subset:
                        ca = s["c37"][:, 1, :]
                        if len(fw_i) >= 3:
                            R, tc, mc = superpose(ca[fw_i], real_ca[fw_i])
                            aligned.append(apply_superpose(ca[idx], R, tc, mc))
                        else:
                            aligned.append(ca[idx])
                    rmsd = mean_pairwise_rmsd(aligned)
                    # Origin-1's two frames, beside our framework-aligned one.
                    # antigen-aligned needs no superposition: the antigen is
                    # identical conditioning across every sample, so they are
                    # already in a common frame, and aligning again would
                    # remove the pose difference the metric is measuring.
                    raw = [s["c37"][:, 1, :][idx] for s in subset]
                    rmsd_ag = mean_pairwise_rmsd(raw)
                    rmsd_self = mean_pairwise_rmsd_self_aligned(raw)
                    pss_v, frac_u = mean_pairwise_pss(seqs)
                    real_s = seq_to_str(real_seq, idx)
                    recov = float(np.mean([
                        sum(a == b for a, b in zip(s, real_s)) / max(len(real_s), 1) * 100
                        for s in seqs]))
                    rows.append({
                        "example_id": i, "loop": loop, "subset": label,
                        "n_samples": len(subset), "length": int(len(idx)),
                        "identity_pct": round(ident, 2) if ident == ident else "",
                        "n_unique": uniq,
                        "loop_rmsd_A": round(rmsd, 3) if rmsd == rmsd else "",
                        "pss": round(pss_v, 4) if pss_v == pss_v else "",
                        "frac_unique": round(frac_u, 4) if frac_u == frac_u else "",
                        "rmsd_self_A": round(rmsd_self, 3) if rmsd_self == rmsd_self else "",
                        "rmsd_ag_A": round(rmsd_ag, 3) if rmsd_ag == rmsd_ag else "",
                        "group": "|".join(str(x) for x in gkey),
                        "recovery_pct": round(recov, 2),
                    })
                    if label == "all":
                        print(f"  {loop} (len {len(idx):2d}): identity {ident:5.1f}%  "
                              f"PSS {pss_v:4.2f}  unique {uniq:2d}/{len(subset):2d}  "
                              f"RMSD fw {rmsd:5.2f} self {rmsd_self:5.2f} "
                              f"ag {rmsd_ag:5.2f} A  recovery {recov:5.1f}%")
            per_example[i] = {"n_good": len(good), "n": len(samples)}

        if not rows:
            print("\nnothing was evaluated")
            return 1

        with open(os.path.join(out, "cdr_diversity.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        print(f"\n=== {SPLIT}: {len(per_example)} targets x {N_SEEDS} seeds, "
              f"{'trained' if trained else 'untrained baseline'} ===")
        # Both subsets, because the all-samples view flatters a model that is
        # only diverse in its failures: the frozen checkpoint scores 10-28%
        # identity with 12-24 A loop RMSD, which is not loop diversity but
        # unfolded output -- 1 of 4 samples folded.  n_good is printed so a
        # "good" row computed from two samples is not mistaken for a result.
        n_good = sum(v["n_good"] for v in per_example.values())
        n_all = sum(v["n"] for v in per_example.values())
        print(f"samples: {n_all} total, {n_good} folding within {RMSD_MAX} A on both chains")
        summary = {}
        for label in ("all", "good"):
            sel_any = [r for r in rows if r["subset"] == label]
            if not sel_any:
                continue
            print(f"\n-- {label} samples --")
            print(f"{'loop':6} {'identity':>9} {'unique/N':>9} {'loopRMSD':>9} {'recovery':>9} {'n':>4}")
            for loop in LOOP_ORDER:
                sel = [r for r in rows if r["loop"] == loop and r["subset"] == label]
                if not sel:
                    continue
                def _m(key):
                    v = [r[key] for r in sel if r[key] != ""]
                    return float(np.mean(v)) if v else float("nan")
                ident, uniq = _m("identity_pct"), _m("n_unique")
                rms, rec = _m("loop_rmsd_A"), _m("recovery_pct")
                pss_v, frac_u = _m("pss"), _m("frac_unique")
                r_self, r_ag = _m("rmsd_self_A"), _m("rmsd_ag_A")
                ns = int(np.sum([r["n_samples"] for r in sel]))
                print(f"{loop:6} {ident:8.1f}% {uniq:8.1f} {rms:8.2f}A {rec:8.1f}% {ns:4d}"
                      f"   | PSS {pss_v:5.2f}  fracU {frac_u:5.2f}  "
                      f"self {r_self:5.2f}A  ag {r_ag:5.2f}A")
                summary.update({f"cdr/{label}/{loop}/identity_pct": ident,
                                f"cdr/{label}/{loop}/n_unique": uniq,
                                f"cdr/{label}/{loop}/loop_rmsd_A": rms,
                                f"cdr/{label}/{loop}/recovery_pct": rec,
                                f"cdr/{label}/{loop}/pss": pss_v,
                                f"cdr/{label}/{loop}/frac_unique": frac_u,
                                f"cdr/{label}/{loop}/rmsd_self_A": r_self,
                                f"cdr/{label}/{loop}/rmsd_ag_A": r_ag})
        exp.summary(summary)
        exp.summary({"cdr/n_targets": len(per_example),
                     "cdr/n_good_total": sum(v["n_good"] for v in per_example.values()),
                     "cdr/n_samples_total": sum(v["n"] for v in per_example.values())})
        # Origin-1's reference values, so a reader can place ours without
        # going to the paper.  Theirs are HCDR3 only.
        print("\n--- Origin-1 reference (Levine et al. 2026, Supp Tables 2-4; HCDR3) ---")
        print("  target-level : AbsciGen PSS 0.46, fracU 1.00 | RFantibody PSS 0.20, fracU 1.00")
        print("  self-aligned : AbsciGen 1.09 A | RFantibody 1.57 A   (higher = more diverse)")
        print("  antigen-align: AbsciGen 4.18 A | RFantibody 5.06 A   (higher = more diverse)")
        print("  Our PSS/fracU are TARGET-LEVEL.  Their structure-level column has no")
        print("  analogue here: it resamples sequences for a FIXED backbone, and this")
        print("  model designs structure and sequence jointly, so a seed changes both.")
        print("  Reported as unavailable rather than as the target-level number twice.")
        print("\nIdentity near 100% means the model writes the same loop every time.")
        print("Lengths are FIXED by the framework conditioning, so length diversity "
              "is absent by construction, not measured as zero.")
        print(f"\n{os.path.join(out, 'cdr_diversity.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
