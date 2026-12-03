"""Sample a held-out split with trained adapters, and score every structure.

The training path logs only the flow-matching loss, so a long run reports a
number that says nothing about whether the Fv is an Fv: the collapse that
motivated this whole investigation is invisible to it.  This is the evaluation
that answers the question the loss cannot -- on examples the adapters were
never trained on.

What it reports, per example and over the split:

    cent_d            VH-to-VL centroid distance against the real Fv's
    rmsd_h / rmsd_l   per-chain superposed RMSD to the true domains
    sheet / helix      an Ig fold against a helical bundle of the same size
    clash              inter-chain CA pairs under 3.5 A
    ag_ct / ag_d       binder-to-antigen contacts and closest approach
    ep_rec / ep_pre    how much of the REAL epitope the design touches, and
                       how much of what it touches is really epitope.  A
                       contact count cannot tell a correct pose from a wrong
                       one of the same size; this can.
    fw                 framework sequence recovery over the supplied positions

Every metric is also computed for the real complex and for the untrained
checkpoint, because a held-out number is only interpretable against both: the
real complex is the target, and the untrained model is what the adapters have
to beat.  Running with no adapters at all (EV_LORA unset) is therefore a valid
and useful baseline, not a degenerate case.

    EV_LORA=.../lora_overfit.pt .venv/bin/python script_utils/eval_split.py
    EV_SPLIT=val EV_SEEDS=2 .venv/bin/python script_utils/eval_split.py
    EV_N=4 .venv/bin/python script_utils/eval_split.py        # smoke test

Knobs: EV_SPLIT (test), EV_LORA, EV_SEEDS (3), EV_SAMPLE_STEPS (400), EV_N
(first N examples), EV_TAG, EV_WORKERS, EXP_WANDB=0.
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
    KEYS,
    ORIGIN1_KEYS,
    aggregate_targets,
    geometry_from_cond,
    line,
    loops_from_cond,
    median_of,
    origin1_metrics,
    origin1_table,
    score,
    success_fraction,
)
from script_utils.exp_logging import ExpRun  # noqa: E402

SPLIT = os.environ.get("EV_SPLIT", "test")
LORA_PATH = os.environ.get("EV_LORA", "")
N_SEEDS = int(os.environ.get("EV_SEEDS", "3"))
NSTEPS_SAMPLE = int(os.environ.get("EV_SAMPLE_STEPS", "400"))
LIMIT = int(os.environ.get("EV_N", "0"))
TAG = os.environ.get("EV_TAG", "")
WORKERS = int(os.environ.get("EV_WORKERS", "0"))
# EV_SPLIT_DIR points at a snapshot.  The live dataset is rebuilt by the
# corpus pipeline, and an evaluation that reads it can lose its structures
# halfway through -- which has now happened three times, once mid-eval, where
# it silently reduced a 14-example hold-out to 9 and produced a number for a
# split that was not the split it named.
SPLIT_DIR = os.environ.get(
    "EV_SPLIT_DIR",
    os.path.join(os.environ.get("DATA_PATH", "data"), "abdata", "parquet"))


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

    # Accept either layout: a corpus / new snapshot (parquet/<split>.parquet)
    # or an older flat snapshot (<split>.parquet).
    split_p = os.path.join(SPLIT_DIR, "parquet", f"{SPLIT}.parquet")
    if not os.path.exists(split_p):
        split_p = os.path.join(SPLIT_DIR, f"{SPLIT}.parquet")
    meta = pd.read_parquet(split_p)
    if meta.empty:
        print(f"{SPLIT}.parquet is empty; carve a hold-out first "
              "(python -m script_utils.abdata.carve_test_split)")
        return 2
    ids = list(meta.example_id)[:LIMIT] if LIMIT else list(meta.example_id)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework_cond", "out",
                       f"eval_{SPLIT}" + (f"_{TAG}" if TAG else ""))
    os.makedirs(out, exist_ok=True)

    # One parquet per example so each gets its own fixed conditioning batch,
    # exactly as the overfit probes do -- the alternative is re-drawing the
    # conditioning between the real pass and the sampled passes, which would
    # make them incomparable.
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
        # Conditioning must be present for every evaluated sample; dropout
        # here would score the unconditional task instead.
        cfg.nn.framework_dropout_prob = 0.0
        # Force the epitope conditioning ON for every evaluated sample.
        # ContactTransform's training dropouts (contact_dropout_prob 0.5,
        # hotspot_dropout_prob 0.25) were still live here, so roughly HALF the
        # held-out samples were generated with no epitope at all and nothing
        # recorded which -- making the pose numbers a mixture of conditioned
        # and unconditioned generation.  Origin-1's comparable supervised
        # benchmark always supplies native epitope indices, so leaving dropout
        # on also made our numbers incomparable to theirs.
        # EV_HOTSPOT=0 restores the unconditioned behaviour as an ablation.
        if os.environ.get("EV_HOTSPOT", "1") not in ("0", "false", "False"):
            for t in cfg.dataset.datamodule.atom37_transforms:
                if "ContactTransform" in str(t.get("_target_", "")):
                    t["contact_prob"] = 1.0
                    t["contact_dropout_prob"] = 0.0
                    t["hotspot_dropout_prob"] = 0.0
        # A snapshot carries its own sidecar; point the transform at it rather
        # than at the live corpus, which may no longer exist.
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
    print(f"device {dev}, split {SPLIT} ({len(ids)} examples), {N_SEEDS} seeds, "
          f"{NSTEPS_SAMPLE} sampling steps, adapters: {LORA_PATH or 'NONE (untrained baseline)'}")

    exp = ExpRun(
        name=f"eval_{SPLIT}" + (f"_{TAG}" if TAG else ""),
        group="eval",
        tags=["eval", SPLIT] + ([TAG] if TAG else []) + (["trained"] if trained else ["untrained"]),
        notes="Held-out evaluation: does the Fv hold up on examples never trained on?",
        config={"split": SPLIT, "n_examples": len(ids), "seeds": N_SEEDS,
                "sample_steps": NSTEPS_SAMPLE, "lora": LORA_PATH or None,
                "trained": trained, "tag": TAG},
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
            if not os.path.exists(LORA_PATH):
                print(f"EV_LORA points at {LORA_PATH}, which does not exist")
                return 2
            sd = torch.load(LORA_PATH, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            loaded = [k for k in sd if "lora_" in k]
            if not loaded:
                print(f"{LORA_PATH} holds no lora_ keys; refusing to report this as a "
                      "trained evaluation")
                return 2
            # lora_B is zero-initialised, so untrained adapters are an exact
            # no-op.  If every lora_B is still zero the checkpoint trained
            # nothing, and the run would silently be the baseline.
            nz = sum(1 for k, v in sd.items() if "lora_B" in k and float(v.abs().sum()) > 0)
            print(f"loaded {len(loaded)} adapter tensors from {LORA_PATH}; "
                  f"{nz} lora_B tensors are non-zero"
                  + ("" if nz else "  <-- WARNING: all zero, this is the untrained model"))
            if unexpected:
                print(f"  {len(unexpected)} unexpected key(s) ignored, e.g. {unexpected[:2]}")
        model.eval().to(dev)

        sampling_cfg = OmegaConf.load("./configs/pipeline/model_sampling.yaml")

        def sample(i, cond, g, tag, loops):
            rows = []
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
                        sampling_model_args=sampling_cfg.model, device=torch.device(dev),
                    )
                    prots = sample_formatting(
                        x=gen, extra_info={"mask": batch["mask"]},
                        ret_mode="coors37_n_aatype",
                        data_modes=list(model.fm.data_modes),
                        autoencoder=model.autoencoder,
                    )
                c37 = prots["coors"][0].detach().cpu().numpy()[:g["n"]]
                aat = prots["residue_type"][0].long().cpu().numpy()[:g["n"]]
                ex_dir = os.path.join(out, i)
                m = score(c37, aat, g, ex_dir, f"{tag}_seed{seed}")
                # Must come after `score`, which is what writes the PDBs DockQ
                # reads, and after the real pass, which writes the native.
                m.update(origin1_metrics(c37, g, aat, loops, ex_dir, f"{tag}_seed{seed}"))
                rows.append(m)
                print(line(f"{i} {tag} s{seed}", m))
                print(line(f"{i} {tag} s{seed}", m, keys=ORIGIN1_KEYS))
            return rows

        ref, gen_rows, skipped, hotspots = {}, {}, [], {}
        for i in ids:
            with open_dict(cfg):
                cfg.dataset.datamodule.metadata_file = cond_parquets[i]
                cfg.dataset.datamodule.val_metadata_file = cond_parquets[i]
            dm_i = hydra.utils.instantiate(cfg.dataset.datamodule)
            try:
                dm_i.setup("fit")
                cond = next(iter(dm_i.train_dataloader()))
            except Exception as exc:
                skipped.append((i, f"failed to load: {str(exc)[:90]}"))
                print(f"  {i}: SKIPPED, {skipped[-1][1]}")
                continue
            g, why = geometry_from_cond(cond)
            if g is None:
                skipped.append((i, why))
                print(f"  {i}: SKIPPED, {why}")
                continue
            # The real complex first: it defines the epitope every generated
            # sample is then scored against.
            loops = loops_from_cond(cond, g["n"])
            n_hs = int(g["hs"].sum()) if g.get("hs") is not None else 0
            hotspots[i] = n_hs
            if not n_hs:
                print(f"  {i}: WARNING no hotspots supplied; this sample is "
                      "UNCONDITIONED on the epitope")
            real_c37 = cond["coords_nm"][0][:g["n"]].cpu().numpy() * 10.0
            ref[i] = score(real_c37, g["seq_true"], g, os.path.join(out, i),
                           "real", is_real=True)
            ref[i].update(origin1_metrics(real_c37, g, g["seq_true"], loops,
                                          os.path.join(out, i), "real"))
            print(line(f"{i} real", ref[i]))
            if not loops:
                print(f"  {i}: no CDR labels, per-loop metrics unavailable")
            gen_rows[i] = sample(i, cond, g, "gen", loops)
            print(line(f"{i} gen MEDIAN", median_of(gen_rows[i])))

        done = [i for i in ids if i in gen_rows]
        if not done:
            print("\nnothing was evaluated")
            return 1

        with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["example_id", "phase", "seed"] + KEYS + ORIGIN1_KEYS)
            for i in done:
                w.writerow([i, "real", ""] + [ref[i][k] for k in KEYS + ORIGIN1_KEYS])
                for s, m in enumerate(gen_rows[i]):
                    w.writerow([i, "gen", s] + [m[k] for k in KEYS + ORIGIN1_KEYS])

        print(f"\n=== {SPLIT}: {len(done)} examples x {N_SEEDS} seeds, "
              f"{'trained adapters' if trained else 'untrained baseline'} ===")
        gen_med = {i: median_of(gen_rows[i]) for i in done}
        for i in done:
            print(f"\n{i}")
            print(f"  cent_d:  {gen_med[i]['cent_d']:6.2f} A   (real {ref[i]['cent_d']:.2f})")
            print(f"  rmsd:    {gen_med[i]['rmsd_h']:.2f}/{gen_med[i]['rmsd_l']:.2f} A   "
                  f"sheet {gen_med[i]['sheet']:.1f}% (real {ref[i]['sheet']:.1f}%)   "
                  f"clash {gen_med[i]['clash']}")
            ep = "/".join(f"{r['ep_rec']:.0f}%" for r in gen_rows[i])
            print(f"  epitope: {ep} of the real {ref[i]['ep_n']}-residue epitope, per seed")
            print(f"  ag:      {gen_med[i]['ag_ct']} contacts (real {ref[i]['ag_ct']}), "
                  f"closest {gen_med[i]['ag_d']:.2f} A   fw {gen_med[i]['fw']:.1f}%")

        # Split-level numbers.  cent_d is reported as an ERROR against each
        # example's own real value rather than an average of absolutes: the
        # real spread is 22.8-23.4 A, so a mean cent_d hides whether a design
        # is right or merely average.
        err = [abs(gen_med[i]["cent_d"] - ref[i]["cent_d"]) for i in done]
        all_rec = [r["ep_rec"] for i in done for r in gen_rows[i]]
        med = median_of([gen_med[i] for i in done])
        print(f"\nacross {len(done)} held-out examples:")
        print(f"  cent_d error vs real: median {np.nanmedian(err):.2f} A, "
              f"worst {np.nanmax(err):.2f} A")
        print(f"  rmsd_h/rmsd_l median: {med['rmsd_h']:.2f}/{med['rmsd_l']:.2f} A")
        print(f"  sheet median: {med['sheet']:.1f}%   clash median: {med['clash']}   "
              f"fw median: {med['fw']:.1f}%")
        if all_rec and not np.isnan(all_rec).all():
            hit = sum(1 for v in all_rec if v >= 50)
            print(f"  epitope recall over {len(all_rec)} samples: "
                  f"median {np.nanmedian(all_rec):.0f}%, min {np.nanmin(all_rec):.0f}%, "
                  f"max {np.nanmax(all_rec):.0f}%; {hit}/{len(all_rec)} recover half")
        # Origin-1-comparable block, in THEIR aggregation: reduce within each
        # target, then average across targets, so every target weighs the same
        # regardless of how many samples it contributed.  Their supervised
        # benchmark (Levine et al. 2026, Supp Table 1) reports, for AbsciGen
        # vs RFantibody: HCDR3 RMSD min 3.256/6.432 and median 8.166/13.632 A;
        # DockQ min 0.509/0.367 and median 0.235/0.128; DockQ success 95.5%/
        # 77.3%; HCDR3 AAR min 0.647/0.371 and median 0.401/0.117.  Their
        # "min"/"max" is the best sample per target, so the comparable
        # direction differs per metric and is labelled below.
        origin1_table({f"ours ({'trained' if trained else 'untrained'}"
                       + (f", {TAG}" if TAG else "") + ")": gen_rows}, out=print)
        nhs = [v for v in hotspots.values()]
        if nhs:
            print(f"\nepitope conditioning: {sum(1 for v in nhs if v)}/{len(nhs)} "
                  f"examples received hotspots (median {int(np.median(nhs))} residues)")
        o_best = aggregate_targets(gen_rows, ORIGIN1_KEYS, how="min")
        o_bestmax = aggregate_targets(gen_rows, ORIGIN1_KEYS, how="max")
        o_med = aggregate_targets(gen_rows, ORIGIN1_KEYS, how="median")
        succ, hits, tot = success_fraction(gen_rows, "dockq", 0.23, how="max")
        print(f"\n--- Origin-1 comparable ({len(done)} targets, "
              "per-target reduce then average) ---")
        print(f"{'metric':16} {'best/target':>12} {'median/target':>14}")
        for k, lab, hi in (("h3_rmsd_ag", "HCDR3 RMSD A", False),
                           ("h3_rmsd_self", "H3 RMSD self A", False),
                           ("fw_rmsd_ag", "fw RMSD A", False),
                           ("dockq", "DockQ", True),
                           ("aar_h3", "HCDR3 AAR %", True),
                           ("aar_mean", "all-CDR AAR %", True)):
            best = o_bestmax[k] if hi else o_best[k]
            print(f"{lab:16} {best:12.3f} {o_med[k]:14.3f}")
        print(f"{'DockQ success':16} {succ:11.1f}%  ({hits}/{tot} targets with "
              "per-target max DockQ > 0.23)")
        print("  DockQ/H3 RMSD are antigen-aligned: our antigen is identical "
              "conditioning in\n  both structures, so no superposition is applied "
              "and pose error is preserved.")

        if skipped:
            print(f"  skipped {len(skipped)}: " + ", ".join(f"{i} ({w})" for i, w in skipped))

        exp.summary({f"{SPLIT}/median_cent_d_err": float(np.nanmedian(err)),
                     f"{SPLIT}/worst_cent_d_err": float(np.nanmax(err)),
                     f"{SPLIT}/n_examples": len(done),
                     f"{SPLIT}/n_skipped": len(skipped)})
        exp.summary({f"{SPLIT}/median/{k}": v for k, v in med.items()})
        exp.summary({f"{SPLIT}/origin1/median_{k}": v for k, v in o_med.items()})
        exp.summary({f"{SPLIT}/origin1/best_{k}": v for k, v in o_bestmax.items()})
        exp.summary({f"{SPLIT}/origin1/dockq_success_pct": succ,
                     f"{SPLIT}/origin1/dockq_success_targets": hits})
        if all_rec and not np.isnan(all_rec).all():
            exp.summary({
                f"{SPLIT}/epitope_median_recall": float(np.nanmedian(all_rec)),
                f"{SPLIT}/epitope_samples_recovering_half":
                    sum(1 for v in all_rec if v >= 50),
                f"{SPLIT}/epitope_samples_total": len(all_rec)})
        exp.table("per_example", [
            [i, ref[i]["cent_d"], gen_med[i]["cent_d"],
             abs(gen_med[i]["cent_d"] - ref[i]["cent_d"]),
             gen_med[i]["rmsd_h"], gen_med[i]["rmsd_l"], gen_med[i]["sheet"],
             ref[i]["sheet"], gen_med[i]["clash"], gen_med[i]["fw"],
             ref[i]["ep_n"], min(r["ep_rec"] for r in gen_rows[i]),
             max(r["ep_rec"] for r in gen_rows[i])] for i in done],
            columns=["example_id", "real_cent_d", "gen_cent_d", "cent_d_err",
                     "rmsd_h", "rmsd_l", "gen_sheet", "real_sheet", "clash", "fw",
                     "real_epitope_n", "ep_rec_min", "ep_rec_max"])
        exp.artifact_dir(f"eval_{SPLIT}_pdbs", out)
        print(f"\nstructures and summary.csv: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
