"""Overfit the LoRA adapters on ONE complex: does it learn to separate VH from VL?

This is the decisive test for the two-chain collapse.  The six-arm ablation
showed that no configuration of the frozen checkpoint produces both an Ig fold
and a correct VH/VL arrangement: framework-on gets the fold right (37% sheet)
and stacks the domains (centroid 3.4 A against 22.8 A real), framework-off gets
the arrangement right (19.0 A) and builds helical bundles instead (4% sheet).
The separated beta-sandwich arrangement appears in no arm, so it is not a
suppressed mode waiting to be unlocked.

What a single-complex overfit answers that the ablation cannot: whether
gradient descent through the LoRA adapters can REACH that arrangement at all.
If 10.8M adapter parameters cannot place two domains correctly when shown the
same answer hundreds of times, they will not do it from 104 paired examples,
and stage 3 needs a mechanism rather than more data.  If they can, the collapse
is a training problem and the plan stands.

Method.  One paired Fv, trained on itself.  The same conditioning batch is
sampled BEFORE and AFTER training, so the only variable is the adapter weights;
the "before" sample is the frozen checkpoint, since zero-initialised lora_B
makes the untrained adapters an exact no-op.  Conditioning comes from the real
dataloader, not a hand-built batch, so what is sampled is what was trained on.

Metrics, all on the generated binder:
    cent_d   VH-to-VL centroid distance.  The collapse metric.
    hl_ct    inter-chain CA contacts under 8 A (a real interface is ~37)
    clash    inter-chain CA pairs under 3.5 A (fusion, not packing)
    sheet    percent beta, which is what distinguishes an Ig fold from a
             helical bundle of the same size
    rmsd_h/l per-chain superposed RMSD to the true domains
    fw       framework sequence recovery over the supplied positions

Run from the repository root, with .env sourced:
    .venv/bin/python script_utils/overfit_one_complex.py
    OF_STEPS=1500 OF_LR=3e-4 OF_ID=1bj1_H_L .venv/bin/python script_utils/overfit_one_complex.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

EXAMPLE_ID = os.environ.get("OF_ID", "1a2y_B_A")
STEPS = int(os.environ.get("OF_STEPS", "800"))
LR = float(os.environ.get("OF_LR", "2e-4"))
NSTEPS_SAMPLE = int(os.environ.get("OF_SAMPLE_STEPS", "400"))
N_SEEDS = int(os.environ.get("OF_SEEDS", "3"))
# The row is repeated so that one epoch is many steps.  With a single-row
# parquet every step is its own epoch, and Lightning re-creates the dataset each
# time: the CIF is re-parsed per step on the main process and the GPU sits at 0%
# waiting for it.  Repeating the row amortises the epoch boundary and lets
# worker processes parse ahead of the GPU.
REPEAT = int(os.environ.get("OF_REPEAT", "64"))
WORKERS = int(os.environ.get("OF_WORKERS", "4"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework_cond", "out",
                   f"overfit_{EXAMPLE_ID}")
SPLIT_DIR = os.path.join(os.environ.get("DATA_PATH", "data"), "abdata", "parquet")


def write_single_example_parquets():
    """A train and val parquet holding only EXAMPLE_ID, beside the real ones."""
    src = pd.read_parquet(os.path.join(SPLIT_DIR, "train.parquet"))
    row = src[src.example_id == EXAMPLE_ID]
    if len(row) == 0:
        raise SystemExit(f"{EXAMPLE_ID} is not in train.parquet; ids look like {list(src.example_id[:3])}")
    train_p = os.path.join(SPLIT_DIR, f"overfit_{EXAMPLE_ID}.parquet")
    pd.concat([row] * REPEAT, ignore_index=True).to_parquet(train_p, index=False)
    print(f"single-example parquet: {train_p}  ({EXAMPLE_ID}, "
          f"{int(row.n_residues_total.iloc[0])} residues, "
          f"{int(row.n_framework.iloc[0])} framework, row repeated {REPEAT}x)")
    return train_p


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, W = np.linalg.svd(Pc.T @ Qc)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return float(np.sqrt((((Pc @ R) - Qc) ** 2).sum(1).mean()))


def rg(ca):
    return float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2
    os.makedirs(OUT, exist_ok=True)

    import hydra
    import lightning as L
    import loralib as lora
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile

    from proteinfoundation.proteina import Proteina
    from proteinfoundation.train import _splice_pretrained_weights
    from proteinfoundation.utils.lora_utils import replace_lora_layers
    from proteinfoundation.utils.pdb_utils import write_prot_to_pdb
    from proteinfoundation.utils.sample_utils import sample_formatting

    train_p = write_single_example_parquets()

    with initialize_config_dir(version_base=None, config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name="training_antibody_fv")
    with open_dict(cfg):
        cfg.dataset.datamodule.metadata_file = train_p
        cfg.dataset.datamodule.val_metadata_file = train_p
        cfg.dataset.datamodule.batch_size = 1
        cfg.dataset.datamodule.num_workers = WORKERS
        cfg.dataset.datamodule.cluster_column = None
        cfg.opt.lr = LR
        # Overfitting one example: the conditioning must be present every step,
        # or the model is being asked to learn the unconditional task too.
        cfg.nn.framework_dropout_prob = 0.0

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}, {STEPS} steps, lr {LR}, framework_dropout 0.0")

    model = Proteina(cfg)
    replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                        cfg.lora.get("exclude_keys", ()))
    lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
    ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
    skip = cfg.get("pretrain_splice_skip_prefixes", None)
    kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
    model.load_state_dict(_splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw), strict=False)
    del ckpt

    dm = hydra.utils.instantiate(cfg.dataset.datamodule)
    dm.setup("fit")

    # One fixed conditioning batch, used for sampling before and after.
    cond = next(iter(dm.train_dataloader()))
    n = int(cond["mask"].sum())
    chains = cond["chains"][0][: n].cpu().numpy()
    uniq = sorted(set(chains.tolist()))
    if len(uniq) != 2:
        print(f"WARNING {EXAMPLE_ID} has {len(uniq)} designed chains on the binder axis; "
              "cent_d needs two")
    h_idx = np.where(chains == uniq[0])[0]
    l_idx = np.where(chains == uniq[-1])[0]
    fw = cond["framework_residue_mask"][0][:n].bool()
    seq_true = cond["residue_type"][0][:n]
    true_ca = cond["coords_nm"][0][:n, 1, :].cpu().numpy() * 10.0
    ref_h, ref_l = true_ca[h_idx], true_ca[l_idx]
    ci = np.where(chains == uniq[0], 7, 11)  # 7 -> H, 11 -> L in PDB_CHAIN_IDS

    print(f"complex {EXAMPLE_ID}: binder {n} residues, "
          f"VH {len(h_idx)} + VL {len(l_idx)}, framework {int(fw.sum())}, "
          f"target {int(cond['target_mask'][0].any(-1).sum())}")

    def metrics(c37, aat, tag):
        path = os.path.join(OUT, f"{tag}.pdb")
        write_prot_to_pdb(c37, path, aatype=aat.numpy(), chain_index=ci,
                          no_indexing=True, overwrite=True)
        try:
            arr = PDBFile.read(path).get_structure(model=1)
            arr = arr[struc.filter_amino_acids(arr)]
            sse = struc.annotate_sse(arr)
            sheet = float((sse == "b").mean()) * 100 if len(sse) else float("nan")
            helix = float((sse == "a").mean()) * 100 if len(sse) else float("nan")
        except Exception:
            sheet = helix = float("nan")
        ca = c37[:, 1, :]
        ca_h, ca_l = ca[h_idx], ca[l_idx]
        inter = np.linalg.norm(ca_h[:, None] - ca_l[None, :], axis=-1)
        return {
            "cent_d": float(np.linalg.norm(ca_h.mean(0) - ca_l.mean(0))),
            "hl_ct": int((inter < 8.0).sum()),
            "clash": int((inter < 3.5).sum()),
            "sheet": sheet,
            "helix": helix,
            "rmsd_h": kabsch(ca_h, ref_h),
            "rmsd_l": kabsch(ca_l, ref_l),
            "rg_h": rg(ca_h),
            "rg_l": rg(ca_l),
            "fw": float((aat[fw] == seq_true[fw]).float().mean()) * 100,
        }

    KEYS = ["cent_d", "hl_ct", "clash", "sheet", "helix", "rmsd_h", "rmsd_l", "rg_h", "rg_l", "fw"]

    def line(tag, m):
        return f"  {tag:18s} " + "  ".join(
            f"{k} {m[k]:6.2f}" if isinstance(m[k], float) else f"{k} {m[k]:5d}" for k in KEYS)

    def sample(tag):
        """Sample from the fixed conditioning batch with the model as it stands."""
        sampling_cfg = OmegaConf.load("./configs/pipeline/model_sampling.yaml")
        model.eval().to(dev)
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
            c37 = prots["coors"][0].detach().cpu().numpy()[:n]
            aat = prots["residue_type"][0].long().cpu()[:n]
            m = metrics(c37, aat, f"{tag}_seed{seed}")
            rows.append(m)
            print(line(f"{tag} seed {seed}", m))
        med = {k: (float(np.median([r[k] for r in rows])) if isinstance(rows[0][k], float)
                   else int(np.median([r[k] for r in rows]))) for k in KEYS}
        print(line(f"{tag} MEDIAN", med))
        return med

    # ---- reference ----
    true37 = cond["coords"][0][:n].cpu().numpy()
    print("\nreference: the real complex")
    ref = metrics(true37, seq_true, "ref_TRUE")
    print(line("real", ref))

    # ---- before ----
    print(f"\nBEFORE training ({N_SEEDS} seeds; untrained adapters are an exact no-op)")
    before = sample("before")

    # ---- train ----
    print(f"\ntraining {STEPS} steps on {EXAMPLE_ID} alone")
    losses = []

    class Log(L.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = float(outputs["loss"] if isinstance(outputs, dict) else outputs)
            losses.append(loss)
            if len(losses) % max(1, STEPS // 10) == 0 or len(losses) == 1:
                win = losses[-20:]
                print(f"       step {len(losses):5d}  loss {loss:8.4f}   "
                      f"mean(last {len(win)}) {np.mean(win):8.4f}")

    model.train()
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_steps=STEPS, limit_val_batches=0, num_sanity_val_steps=0,
        precision="32-true" if cfg.get("force_precision_f32") else "bf16-mixed",
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, callbacks=[Log()],
    )
    trainer.fit(model, datamodule=dm)
    print(f"       loss: first 20 {np.mean(losses[:20]):.4f} -> last 20 {np.mean(losses[-20:]):.4f}")

    lora_path = os.path.join(OUT, "lora_overfit.pt")
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, lora_path)
    print(f"       adapters saved: {lora_path}")

    # ---- after ----
    print(f"\nAFTER training ({N_SEEDS} seeds)")
    after = sample("after")

    # ---- verdict ----
    print("\n" + "=" * 100)
    print(line("real", ref))
    print(line("before", before))
    print(line("after", after))
    print("=" * 100)

    moved = after["cent_d"] - before["cent_d"]
    gap = ref["cent_d"] - before["cent_d"]
    frac = moved / gap * 100 if gap else float("nan")
    print(f"\ncent_d: {before['cent_d']:.2f} -> {after['cent_d']:.2f} A "
          f"(real {ref['cent_d']:.2f}); closed {frac:.0f}% of the gap")
    print(f"sheet:  {before['sheet']:.1f} -> {after['sheet']:.1f} % (real {ref['sheet']:.1f})")
    print(f"fw:     {before['fw']:.1f} -> {after['fw']:.1f} % ")
    if frac >= 50 and after["sheet"] > 25:
        print("\nVERDICT: the adapters can reach the separated Ig arrangement. "
              "The collapse is a training problem.")
    elif frac >= 50:
        print("\nVERDICT: separation learned, but the fold degraded -- the same tradeoff the "
              "ablation showed, now inside training.")
    else:
        print("\nVERDICT: the adapters did NOT learn to separate the chains even on one "
              "example seen hundreds of times. Stage 3 needs a mechanism, not more data.")
    print(f"\npdbs: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
