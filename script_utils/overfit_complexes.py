"""Overfit the LoRA adapters on N complexes: do they learn to separate VH from VL?

This is the decisive test for the two-chain collapse.  The six-arm ablation
showed that no configuration of the frozen checkpoint produces both an Ig fold
and a correct VH/VL arrangement: framework-on gets the fold right (37% sheet)
and stacks the domains (centroid 3.4 A against 22.8 A real), framework-off gets
the arrangement right (19.0 A) and builds helical bundles instead (4% sheet).
The separated beta-sandwich arrangement appears in no arm, so it is not a
suppressed mode waiting to be unlocked.

What an overfit answers that the ablation cannot: whether gradient descent
through the LoRA adapters can REACH that arrangement at all.  If 10.8M adapter
parameters cannot place two domains correctly when shown the same answers
hundreds of times, they will not do it from 104 paired examples, and stage 3
needs a mechanism rather than more data.

N = 1 answers reachability and nothing else: one answer memorised says the
geometry is representable.  N > 1 trains ONE adapter set on several complexes
at once and scores each separately, which asks a different and harder question
-- whether the adapters can hold several distinct Fvs, or whether they trade
one off against another.  A per-example spread that stays tight is the first
evidence of anything beyond memorisation; one example reaching 22 A while the
others stay collapsed is capacity being spent on whichever example the sampler
favoured.

Method.  Each complex is trained on itself, all in one run, one shared adapter
set.  Per example, the same conditioning batch is sampled BEFORE and AFTER
training, so the only variable is the adapter weights; the "before" sample is
the frozen checkpoint, since zero-initialised lora_B makes the untrained
adapters an exact no-op.  Conditioning comes from the real dataloader, not a
hand-built batch, so what is sampled is what was trained on.

Metrics, all on the generated binder:
    cent_d   VH-to-VL centroid distance.  The collapse metric.
    hl_ct    inter-chain CA contacts under 8 A (a real interface is ~37)
    clash    inter-chain CA pairs under 3.5 A (fusion, not packing)
    sheet    percent beta, which is what distinguishes an Ig fold from a
             helical bundle of the same size
    rmsd_h/l per-chain superposed RMSD to the true domains
    ag_ct    binder-to-antigen CA contacts under 8 A.  The antigen is
             conditioning, not output, but without this a run can place both
             domains perfectly and dock them nowhere near the epitope and
             score identically on every other metric.
    ag_cl    binder-to-antigen CA pairs under 3.5 A (interpenetration)
    ag_d     closest binder-to-antigen approach, against the real complex's
    ep_n     how many antigen residues the binder touches at all
    ep_rec   percent of the REAL epitope's residues this design also touches.
             ag_ct counts contacts and cannot tell a correct pose from a
             wrong one: measured on 1bj1, two of three seeds matched the real
             contact count to within 2 while sharing ZERO epitope residues --
             docked, with the right contact area, on the opposite face.  This
             is the metric that catches that; ag_ct alone called it a success.
    ep_pre   percent of the touched residues that are in the real epitope.
             High ep_pre with low ep_rec is the right face engaged too
             shallowly, which is a different failure from a wrong face.
    fw       framework sequence recovery over the supplied positions

PDBs are written twice: `<tag>.pdb` is the binder alone, which is what the
secondary-structure metrics read, and `<tag>_complex.pdb` adds the antigen as
chain A for looking at.

Run from the repository root, with .env sourced:
    .venv/bin/python script_utils/overfit_complexes.py                  # 1a2y alone
    OF_N=5 .venv/bin/python script_utils/overfit_complexes.py           # 5 paired Fvs
    OF_IDS=1a2y_B_A,1bj1_H_L OF_STEPS=1500 .venv/bin/python script_utils/overfit_complexes.py

Environment knobs: OF_IDS (comma list), OF_N (take the first N paired_fv ids),
OF_STEPS, OF_LR, OF_SEEDS, OF_SAMPLE_STEPS, OF_REPEAT, OF_WORKERS, OF_TAG,
EXP_WANDB=0 to disable logging.
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from script_utils.exp_logging import ExpRun  # noqa: E402

IDS_ENV = os.environ.get("OF_IDS", "") or os.environ.get("OF_ID", "")
N_EXAMPLES = int(os.environ.get("OF_N", "0"))
DEFAULT_ID = "1a2y_B_A"
STEPS = int(os.environ.get("OF_STEPS", "800"))
LR = float(os.environ.get("OF_LR", "2e-4"))
NSTEPS_SAMPLE = int(os.environ.get("OF_SAMPLE_STEPS", "400"))
N_SEEDS = int(os.environ.get("OF_SEEDS", "3"))
# Each row is repeated so that one epoch is many steps.  With a tiny parquet
# every step is its own epoch, and Lightning re-creates the dataset each time:
# the CIF is re-parsed per step on the main process and the GPU sits at 0%
# waiting for it.  Repeating amortises the epoch boundary and lets worker
# processes parse ahead of the GPU.
REPEAT = int(os.environ.get("OF_REPEAT", "64"))
WORKERS = int(os.environ.get("OF_WORKERS", "4"))
# OF_TAG keeps runs of the same examples side by side instead of overwriting the
# previous one's PDBs -- the comparison between two dataset configurations is
# the whole point of running it twice.
TAG = os.environ.get("OF_TAG", "")
# OF_HOTSPOTS=1 inserts ContactTransform, which the antibody_fv dataset config
# deliberately omits (see its comment at the crop): the framework was meant to
# be the only new conditioning signal, so a good result could not be ascribed
# to hotspots instead.  That choice also means the epitope was never specified
# to the model, which is why epitope recall came out at a median of 50% -- the
# binder docked where shape complementarity sent it.  This knob is the A/B.
HOTSPOTS = os.environ.get("OF_HOTSPOTS", "0") in ("1", "true", "True", "yes")
# 0.0, not the 0.5 the dimer configs use: an ablation that drops the signal
# half the time cannot say whether the signal works.
HS_DROPOUT = float(os.environ.get("OF_HS_DROPOUT", "0.0"))
# ContactTransform picks int(n_interface_contacts * uniform(min_perc, max_perc))
# hotspots.  The dimer configs' 0.0-0.2 over the ~10-16 interface residues of
# an Fv rounds to a SINGLE hotspot, which is too weak a signal to conclude
# anything from: if the pose does not improve, one cannot tell whether epitope
# conditioning fails or whether one residue was simply not enough to say where.
# 0.3-0.5 gives 3-8, a real epitope specification that still withholds most of
# the interface.
HS_MIN = float(os.environ.get("OF_HS_MIN", "0.3"))
HS_MAX = float(os.environ.get("OF_HS_MAX", "0.5"))
SPLIT_DIR = os.path.join(os.environ.get("DATA_PATH", "data"), "abdata", "parquet")
KEYS = ["cent_d", "hl_ct", "clash", "sheet", "helix", "rmsd_h", "rmsd_l", "rg_h", "rg_l",
        "ag_ct", "ag_cl", "ag_d", "ep_n", "ep_rec", "ep_pre", "fw"]


def select_ids(src):
    """Which complexes to train on, deterministically."""
    if IDS_ENV:
        ids = [x.strip() for x in IDS_ENV.split(",") if x.strip()]
    elif N_EXAMPLES > 0:
        # Paired Fv only: cent_d needs two designed chains, so a VHH scores NaN
        # on the metric the run exists to measure.  Sorted rather than sampled
        # so two runs at the same OF_N are the same experiment.
        paired = src[src.ig_type == "paired_fv"] if "ig_type" in src else src
        ids = sorted(paired.example_id.tolist())[:N_EXAMPLES]
        if len(ids) < N_EXAMPLES:
            raise SystemExit(f"only {len(ids)} paired_fv examples available, asked for {N_EXAMPLES}")
    else:
        ids = [DEFAULT_ID]
    missing = [i for i in ids if i not in set(src.example_id)]
    if missing:
        raise SystemExit(f"not in train.parquet: {missing}; ids look like {list(src.example_id[:3])}")
    return ids


def write_parquets(src, ids, out_dir):
    """A combined training parquet, plus one per example for conditioning.

    The structures are first copied into the run's own directory and the `path`
    column repointed at the copies.  A stage-6 rebuild rewrites every CIF in
    data/abdata/structures in place, and a run reading them at that moment dies
    -- `structure_collate_fn` raises "All samples in batch failed to load" as
    soon as every sample in a batch fails, which at batch_size 1 means any
    single missing file.  One such rebuild killed a 4000-step run at step 2000.
    Copying also makes the run reproducible afterwards: the inputs it used stay
    beside its outputs even once the live dataset has moved on.
    """
    import shutil

    rows = pd.concat([src[src.example_id == i] for i in ids], ignore_index=True)
    snap = os.path.join(out_dir, "inputs")
    os.makedirs(snap, exist_ok=True)
    for n, r in rows.iterrows():
        dst = os.path.join(snap, os.path.basename(r.path))
        if not os.path.exists(dst):
            shutil.copy2(r.path, dst)
        rows.at[n, "path"] = dst
    src = src.copy()
    for i in ids:
        p = rows.loc[rows.example_id == i, "path"].iloc[0]
        src.loc[src.example_id == i, "path"] = p
    print(f"inputs copied to {snap} (a dataset rebuild mid-run cannot disturb them)")
    train_p = os.path.join(SPLIT_DIR, f"overfit_{len(ids)}ex{('_' + TAG) if TAG else ''}.parquet")
    pd.concat([rows] * REPEAT, ignore_index=True).to_parquet(train_p, index=False)
    per_example = {}
    for i in ids:
        p = os.path.join(SPLIT_DIR, f"overfit_cond_{i}.parquet")
        src[src.example_id == i].to_parquet(p, index=False)
        per_example[i] = p
    print(f"training parquet: {train_p}  ({len(ids)} example(s) x {REPEAT} = {len(rows) * REPEAT} rows)")
    for i in ids:
        r = src[src.example_id == i].iloc[0]
        print(f"       {i}: {int(r.n_residues_total)} residues, {int(r.n_framework)} framework")
    return train_p, per_example


VIEW_PML = """# {ex}: the real complex, and the design before and after training.
#   pymol view.pml
# Chain A is the antigen (given, identical in all three); H and L are designed.
load real_complex.pdb,          real
load before_seed0_complex.pdb,  before
load after_seed0_complex.pdb,   after

hide everything
show cartoon
set cartoon_trace_atoms, 1
set ribbon_trace_atoms, 1
color grey60,  chain A
color skyblue, chain H
color salmon,  chain L

# Designed residues within 8 A of the antigen, so the interface is visible
# rather than inferred.
select iface, (chain H+L) within 8 of (chain A)
show sticks, iface
color yellow, iface and real
color orange, iface and before
color green,  iface and after

# Side by side, in the order they happened.
translate [-90, 0, 0], object=before
translate [ 90, 0, 0], object=after
bg_color white
set ray_opaque_background, 1
zoom
"""


def write_run_index(out, ids, ref, before, after, fracs, seed_rows=None):
    """A per-example view script, one summary.csv, and a README for the run."""
    import csv

    for i in ids:
        with open(os.path.join(out, i, "view.pml"), "w") as fh:
            fh.write(VIEW_PML.format(ex=i))

    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["example_id", "phase"] + KEYS)
        for i in ids:
            for phase, m in (("real", ref[i]), ("before", before[i]), ("after", after[i])):
                w.writerow([i, phase] + [m[k] for k in KEYS])

    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write(f"# Overfit run: {len(ids)} example(s)\n\n"
                 "One directory per PDB id. Inside each:\n\n"
                 "| file | what |\n|---|---|\n"
                 "| `real.pdb` / `real_complex.pdb` | the true Fv, binder alone / with antigen |\n"
                 "| `before_seed*.pdb` | sampled from the frozen checkpoint |\n"
                 "| `after_seed*.pdb` | sampled after training |\n"
                 "| `*_complex.pdb` | same structure plus the antigen as chain A |\n"
                 "| `view.pml` | `pymol view.pml` loads real / before / after side by side |\n\n"
                 "`summary.csv` has every metric for every phase. `lora_overfit.pt` is the "
                 "trained adapters.\n\n"
                 "## cent_d, the collapse metric (A)\n\n"
                 "| example | real | before | after | gap closed |\n|---|---|---|---|---|\n")
        for i, frac in zip(ids, fracs):
            fh.write(f"| {i} | {ref[i]['cent_d']:.2f} | {before[i]['cent_d']:.2f} | "
                     f"{after[i]['cent_d']:.2f} | {frac:.0f}% |\n")

        if seed_rows:
            # Per seed, because this metric is bimodal and a median of three
            # seeds reports one of the two modes as if it were the result.
            fh.write("\n## Epitope recovery\n\n"
                     "Percent of the real epitope's residues the design also touches, "
                     "one column per seed. `ag_ct` cannot substitute for this: a design "
                     "can match the real contact count exactly while sharing no epitope "
                     "residues at all, which is a correct interface area on the wrong "
                     "face.\n\n"
                     "| example | real epitope | after, per seed | contacts after (real) |\n"
                     "|---|---|---|---|\n")
            for i in ids:
                rec = " / ".join(f"{r['ep_rec']:.0f}%" for r in seed_rows[(i, "after")])
                fh.write(f"| {i} | {ref[i]['ep_n']} residues | {rec} | "
                         f"{after[i]['ag_ct']} ({ref[i]['ag_ct']}) |\n")


def epitope_of(agd, cut=8.0):
    """Antigen residue indices within `cut` A of any binder CA.

    `agd` is the (binder, antigen) CA distance matrix.  The antigen is
    conditioning and is byte-identical across every phase of an example, so
    these indices are directly comparable between the real and generated
    complexes -- that is what makes an epitope comparison meaningful at all.
    """
    return set(np.flatnonzero((agd < cut).any(axis=0)).tolist())


def epitope_overlap(touched, true_ep):
    """(recall, precision) percentages of `touched` against the real epitope.

    Separate numbers because they fail differently.  Low recall with high
    precision is the right face engaged too shallowly; low both is the wrong
    face entirely, which `ag_ct` reports as a success whenever the contact
    count happens to match.
    """
    if not true_ep:
        return float("nan"), float("nan")
    shared = len(touched & true_ep)
    return (shared / len(true_ep) * 100,
            shared / len(touched) * 100 if touched else float("nan"))


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, W = np.linalg.svd(Pc.T @ Qc)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return float(np.sqrt((((Pc @ R) - Qc) ** 2).sum(1).mean()))


def rg(ca):
    return float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))


def line(tag, m):
    return f"  {tag:24s} " + "  ".join(
        f"{k} {m[k]:6.2f}" if isinstance(m[k], float) else f"{k} {m[k]:5d}" for k in KEYS)


def median_of(rows):
    return {k: (float(np.nanmedian([r[k] for r in rows])) if isinstance(rows[0][k], float)
                else int(np.nanmedian([r[k] for r in rows]))) for k in KEYS}


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2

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

    src = pd.read_parquet(os.path.join(SPLIT_DIR, "train.parquet"))
    ids = select_ids(src)
    run_slug = ids[0] if len(ids) == 1 else f"{len(ids)}ex"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework_cond", "out",
                       f"overfit_{run_slug}" + (f"_{TAG}" if TAG else ""))
    os.makedirs(out, exist_ok=True)
    train_p, cond_parquets = write_parquets(src, ids, out)

    with initialize_config_dir(version_base=None, config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name="training_antibody_fv")
    with open_dict(cfg):
        cfg.dataset.datamodule.metadata_file = train_p
        cfg.dataset.datamodule.val_metadata_file = train_p
        cfg.dataset.datamodule.batch_size = 1
        cfg.dataset.datamodule.num_workers = WORKERS
        cfg.dataset.datamodule.cluster_column = None
        cfg.opt.lr = LR
        # Overfitting: the conditioning must be present every step, or the model
        # is being asked to learn the unconditional task too.
        cfg.nn.framework_dropout_prob = 0.0
        if HOTSPOTS:
            # Immediately after the crop, which is where the dimer configs put
            # it and where antibody_fv.yaml reserves the slot: hotspots are
            # chosen from interface contacts, so the crop must have settled
            # which target residues exist before they are picked.
            tl = list(cfg.dataset.datamodule.atom37_transforms)
            at = next((k for k, t in enumerate(tl)
                       if "AntibodyCroppingTransform" in str(t.get("_target_", ""))), None)
            if at is None:
                print("OF_HOTSPOTS=1 but AntibodyCroppingTransform is not in the transform "
                      "list; refusing to guess where ContactTransform belongs")
                return 2
            tl.insert(at + 1, {
                "_target_": "proteinfoundation.datasets.transforms.ContactTransform",
                "cutoff": 8.0, "min_perc": HS_MIN, "max_perc": HS_MAX,
                "contact_prob": 1.0,
                "contact_dropout_prob": 0.0,
                "hotspot_dropout_prob": HS_DROPOUT,
            })
            cfg.dataset.datamodule.atom37_transforms = tl

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}, {len(ids)} example(s), {STEPS} steps, lr {LR}, framework_dropout 0.0")

    exp = ExpRun(
        name=f"overfit_{run_slug}" + (f"_{TAG}" if TAG else ""),
        group="overfit",
        tags=["overfit", f"n{len(ids)}"] + ([TAG] if TAG else []),
        notes="LoRA overfit probe: can the adapters reach the separated Ig arrangement?",
        config={
            "example_ids": ids, "n_examples": len(ids), "steps": STEPS, "lr": LR,
            "seeds": N_SEEDS, "sample_steps": NSTEPS_SAMPLE, "repeat": REPEAT,
            "lora_r": cfg.lora.r, "lora_alpha": cfg.lora.lora_alpha,
            "framework_dropout_prob": 0.0, "tag": TAG,
            "hotspots": HOTSPOTS, "hotspot_dropout_prob": HS_DROPOUT if HOTSPOTS else None,
            "hs_min_perc": HS_MIN if HOTSPOTS else None,
            "hs_max_perc": HS_MAX if HOTSPOTS else None,
            "chain_index_offset": any(
                "ChainIndexOffsetTransform" in str(t.get("_target_", ""))
                for t in cfg.dataset.datamodule.atom37_transforms),
        },
    )
    with exp:
        model = Proteina(cfg)
        replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                            cfg.lora.get("exclude_keys", ()))
        lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
        ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
        skip = cfg.get("pretrain_splice_skip_prefixes", None)
        kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
        model.load_state_dict(_splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw),
                              strict=False)
        del ckpt
        exp.summary({"trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)})

        # ---- one fixed conditioning batch per example ----
        conds = {}
        for i in ids:
            with open_dict(cfg):
                cfg.dataset.datamodule.metadata_file = cond_parquets[i]
                cfg.dataset.datamodule.val_metadata_file = cond_parquets[i]
                cfg.dataset.datamodule.num_workers = 0
            dm_i = hydra.utils.instantiate(cfg.dataset.datamodule)
            dm_i.setup("fit")
            conds[i] = next(iter(dm_i.train_dataloader()))
        with open_dict(cfg):
            cfg.dataset.datamodule.metadata_file = train_p
            cfg.dataset.datamodule.val_metadata_file = train_p
            cfg.dataset.datamodule.num_workers = WORKERS
        dm = hydra.utils.instantiate(cfg.dataset.datamodule)
        dm.setup("fit")

        # Per-example geometry fixed up front, so scoring is identical before
        # and after and across examples.
        geom = {}
        for i in ids:
            cond = conds[i]
            n = int(cond["mask"].sum())
            chains = cond["chains"][0][:n].cpu().numpy()
            uniq = sorted(set(chains.tolist()))
            if len(uniq) != 2:
                print(f"WARNING {i} has {len(uniq)} designed chains on the binder axis; cent_d needs two")
            h_idx = np.where(chains == uniq[0])[0]
            l_idx = np.where(chains == uniq[-1])[0]
            true_ca = cond["coords_nm"][0][:n, 1, :].cpu().numpy() * 10.0
            # The antigen is conditioning, not output, but without it in the
            # metrics a run can place both domains perfectly and dock them
            # nowhere near the epitope and score identically.  x_target is in
            # nm in the target-centred frame, the same frame the sampled binder
            # comes back in, so the two are directly comparable in A.
            t_ok = cond["target_mask"][0][..., 1].bool().cpu().numpy()
            ag_c37 = cond["x_target"][0].cpu().numpy()[t_ok] * 10.0
            ag_aat = cond["seq_target"][0].cpu()[t_ok]
            geom[i] = {
                "n": n, "h_idx": h_idx, "l_idx": l_idx,
                "fw": cond["framework_residue_mask"][0][:n].bool(),
                "seq_true": cond["residue_type"][0][:n],
                "ref_h": true_ca[h_idx], "ref_l": true_ca[l_idx],
                "ci": np.where(chains == uniq[0], 7, 11),  # 7 -> H, 11 -> L
                "ag_c37": ag_c37, "ag_ca": ag_c37[:, 1, :], "ag_aat": ag_aat,
                "hs": cond["target_hotspot_mask"][0].cpu().numpy()[t_ok]
                      if "target_hotspot_mask" in cond else None,
            }
            print(f"complex {i}: binder {n} residues, VH {len(h_idx)} + VL {len(l_idx)}, "
                  f"framework {int(geom[i]['fw'].sum())}, "
                  f"antigen {len(ag_c37)} residues (conditioning)")

        def metrics(i, c37, aat, tag):
            g = geom[i]
            # One directory per PDB id, so a single example's real / before /
            # after sit together and diff by eye.  A flat directory interleaves
            # five examples x two phases x three seeds x two files = 60 names
            # sorted by example id rather than by what you want to compare.
            ex_dir = os.path.join(out, i)
            os.makedirs(ex_dir, exist_ok=True)
            path = os.path.join(ex_dir, f"{tag}.pdb")
            write_prot_to_pdb(c37, path, aatype=aat.numpy(), chain_index=g["ci"],
                              no_indexing=True, overwrite=True)
            # A second file with the antigen, for looking at.  The metrics file
            # stays binder-only because annotate_sse over the complex would
            # fold the antigen's secondary structure into `sheet`.
            if len(g["ag_c37"]):
                write_prot_to_pdb(
                    np.concatenate([c37, g["ag_c37"]]), os.path.join(ex_dir, f"{tag}_complex.pdb"),
                    aatype=np.concatenate([aat.numpy(), g["ag_aat"].numpy()]),
                    chain_index=np.concatenate([g["ci"], np.zeros(len(g["ag_c37"]), dtype=int)]),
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
            ca_h, ca_l = ca[g["h_idx"]], ca[g["l_idx"]]
            inter = np.linalg.norm(ca_h[:, None] - ca_l[None, :], axis=-1)
            if len(g["ag_ca"]):
                agd = np.linalg.norm(ca[:, None] - g["ag_ca"][None, :], axis=-1)
                ag_ct, ag_cl, ag_d = int((agd < 8.0).sum()), int((agd < 3.5).sum()), float(agd.min())
                touched = epitope_of(agd)
            else:
                ag_ct = ag_cl = 0
                ag_d = float("nan")
                touched = set()
            # The real complex defines the epitope, and it is scored first, so
            # by the time a generated sample arrives the target set is known.
            if tag == "real":
                g["epitope"] = touched
            ep_rec, ep_pre = epitope_overlap(touched, g.get("epitope"))
            return {
                "cent_d": float(np.linalg.norm(ca_h.mean(0) - ca_l.mean(0))),
                "hl_ct": int((inter < 8.0).sum()),
                "clash": int((inter < 3.5).sum()),
                "sheet": sheet,
                "helix": helix,
                "rmsd_h": kabsch(ca_h, g["ref_h"]),
                "rmsd_l": kabsch(ca_l, g["ref_l"]),
                "rg_h": rg(ca_h),
                "rg_l": rg(ca_l),
                # Binder-to-antigen: contacts under 8 A, fused pairs under
                # 3.5 A, and closest approach.  The real complex sets the bar;
                # ag_d far above it means the binder was built beside the
                # antigen rather than on it.
                "ag_ct": ag_ct,
                "ag_cl": ag_cl,
                "ag_d": ag_d,
                "ep_n": len(touched),
                "ep_rec": ep_rec,
                "ep_pre": ep_pre,
                "fw": float((aat[g["fw"]] == g["seq_true"][g["fw"]]).float().mean()) * 100,
            }

        # Per-seed rows, kept because the median hides the failure that
        # matters: epitope recall is bimodal (right face or wrong face,
        # nothing between), so a median of 0/0/100 reports 0 and a median of
        # 0/100/100 reports 100, neither of which is what happened.
        seed_rows = {}

        def sample(i, tag):
            """Sample example i from its fixed conditioning batch, model as it stands."""
            sampling_cfg = OmegaConf.load("./configs/pipeline/model_sampling.yaml")
            model.eval().to(dev)
            cond, g = conds[i], geom[i]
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
                nres = g["n"]
                c37 = prots["coors"][0].detach().cpu().numpy()[:nres]
                aat = prots["residue_type"][0].long().cpu()[:nres]
                m = metrics(i, c37, aat, f"{tag}_seed{seed}")
                rows.append(m)
                print(line(f"{i} {tag} s{seed}", m))
            seed_rows[(i, tag)] = rows
            med = median_of(rows)
            print(line(f"{i} {tag} MEDIAN", med))
            exp.summary({f"{tag}/{i}/{k}": v for k, v in med.items()})
            return med

        # ---- reference ----
        print("\nreference: the real complexes")
        ref = {}
        for i in ids:
            g = geom[i]
            # coords_nm, not coords: CenteringTransform centres the nm copy
            # only, so `coords` sits in a different frame from x_target and the
            # sampled binder.  The binder-internal metrics are invariant to
            # that (a rigid transform), but every antigen metric is measured
            # against x_target and would be meaningless -- measured on the real
            # complexes, `coords` gives 0 contacts at 149 A or 373 at 0.24 A,
            # where coords_nm gives 19-36 contacts at 4.2-4.9 A.
            ref[i] = metrics(i, conds[i]["coords_nm"][0][:g["n"]].cpu().numpy() * 10.0,
                             g["seq_true"], "real")
            print(line(f"{i} real", ref[i]))
            exp.summary({f"real/{i}/{k}": v for k, v in ref[i].items()})
            # What the model is actually told about where to bind.  Indexed the
            # same way as ag_ca and the epitope set, so the overlap is direct.
            hs = g.get("hs")
            n_hs = int(hs.sum()) if hs is not None else 0
            if n_hs:
                inside = len(set(np.flatnonzero(hs).tolist()) & g["epitope"])
                print(f"  hotspots supplied: {n_hs}, of which {inside} are in the real "
                      f"{len(g['epitope'])}-residue epitope")
                exp.summary({f"real/{i}/hs_n": n_hs, f"real/{i}/hs_in_epitope": inside})
            elif HOTSPOTS:
                print("  WARNING OF_HOTSPOTS=1 but target_hotspot_mask is empty here; "
                      "ContactTransform found no interface contacts to pick from")
            exp.summary({f"real/{i}/hs_n": n_hs})

        # ---- before ----
        print(f"\nBEFORE training ({N_SEEDS} seeds; untrained adapters are an exact no-op)")
        before = {i: sample(i, "before") for i in ids}

        # ---- train ----
        print(f"\ntraining {STEPS} steps on {len(ids)} example(s)")
        losses = []

        class Log(L.Callback):
            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                loss = float(outputs["loss"] if isinstance(outputs, dict) else outputs)
                losses.append(loss)
                step = len(losses)
                exp.log({"train/loss": loss,
                         "train/loss_mean20": float(np.mean(losses[-20:]))}, step=step)
                if step % max(1, STEPS // 10) == 0 or step == 1:
                    win = losses[-20:]
                    print(f"       step {step:5d}  loss {loss:8.4f}   "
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
        exp.summary({"loss_first20": float(np.mean(losses[:20])),
                     "loss_last20": float(np.mean(losses[-20:]))})

        lora_path = os.path.join(out, "lora_overfit.pt")
        torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, lora_path)
        print(f"       adapters saved: {lora_path}")

        # ---- after ----
        print(f"\nAFTER training ({N_SEEDS} seeds)")
        after = {i: sample(i, "after") for i in ids}

        # ---- verdict ----
        print("\n" + "=" * 110)
        for i in ids:
            print(line(f"{i} real", ref[i]))
            print(line(f"{i} before", before[i]))
            print(line(f"{i} after", after[i]))
            if len(ids) > 1:
                print("-" * 110)
        print("=" * 110)

        rows = []
        fracs = []
        for i in ids:
            moved = after[i]["cent_d"] - before[i]["cent_d"]
            gap = ref[i]["cent_d"] - before[i]["cent_d"]
            frac = moved / gap * 100 if gap else float("nan")
            fracs.append(frac)
            rows.append([i, ref[i]["cent_d"], before[i]["cent_d"], after[i]["cent_d"], frac,
                         before[i]["sheet"], after[i]["sheet"], ref[i]["sheet"],
                         after[i]["clash"], after[i]["rmsd_h"], after[i]["rmsd_l"], after[i]["fw"],
                         ref[i]["ep_n"], after[i]["ag_ct"], ref[i]["ag_ct"],
                         min(r["ep_rec"] for r in seed_rows[(i, "after")]),
                         max(r["ep_rec"] for r in seed_rows[(i, "after")]),
                         after[i]["ep_pre"]])
            print(f"\n{i}")
            print(f"  cent_d: {before[i]['cent_d']:.2f} -> {after[i]['cent_d']:.2f} A "
                  f"(real {ref[i]['cent_d']:.2f}); closed {frac:.0f}% of the gap")
            print(f"  sheet:  {before[i]['sheet']:.1f} -> {after[i]['sheet']:.1f} % "
                  f"(real {ref[i]['sheet']:.1f})")
            print(f"  rmsd:   {before[i]['rmsd_h']:.2f}/{before[i]['rmsd_l']:.2f} -> "
                  f"{after[i]['rmsd_h']:.2f}/{after[i]['rmsd_l']:.2f} A")
            print(f"  ag:     contacts {before[i]['ag_ct']} -> {after[i]['ag_ct']} "
                  f"(real {ref[i]['ag_ct']}), closest {before[i]['ag_d']:.2f} -> "
                  f"{after[i]['ag_d']:.2f} A (real {ref[i]['ag_d']:.2f})")
            # Per seed, not the median: contacts above can match the real
            # complex while every one of them lands on the wrong face.
            ep_b = [f"{r['ep_rec']:.0f}%" for r in seed_rows[(i, "before")]]
            ep_a = [f"{r['ep_rec']:.0f}%" for r in seed_rows[(i, "after")]]
            print(f"  epitope: {'/'.join(ep_b)} -> {'/'.join(ep_a)} of the real "
                  f"epitope's {ref[i]['ep_n']} residues, per seed "
                  f"(precision after {after[i]['ep_pre']:.0f}%)")
            print(f"  fw:     {before[i]['fw']:.1f} -> {after[i]['fw']:.1f} %")
            exp.summary({f"gap_closed_pct/{i}": frac})

        exp.table("per_example", rows, columns=[
            "example_id", "real_cent_d", "before_cent_d", "after_cent_d", "gap_closed_pct",
            "before_sheet", "after_sheet", "real_sheet", "after_clash",
            "after_rmsd_h", "after_rmsd_l", "after_fw",
            "real_epitope_n", "after_ag_ct", "real_ag_ct",
            "after_ep_rec_min", "after_ep_rec_max", "after_ep_pre"])

        med_frac = float(np.nanmedian(fracs))
        med_after = median_of([after[i] for i in ids])
        exp.summary({"median_gap_closed_pct": med_frac,
                     "worst_gap_closed_pct": float(np.nanmin(fracs)),
                     "spread_gap_closed_pct": float(np.nanmax(fracs) - np.nanmin(fracs))})
        exp.summary({f"after_median/{k}": v for k, v in med_after.items()})
        # Epitope recall is reported across every (example, seed) rather than
        # as a median of medians.  A run where each example has one good seed
        # and two bad ones is NOT a run that recovers epitopes, and a median
        # per example would score it as if it were.
        all_rec = [r["ep_rec"] for i in ids for r in seed_rows[(i, "after")]]
        if all_rec and not np.isnan(all_rec).all():
            hit = sum(1 for v in all_rec if v >= 50)
            print(f"\nepitope recall across {len(all_rec)} (example, seed) samples: "
                  f"median {np.nanmedian(all_rec):.0f}%, min {np.nanmin(all_rec):.0f}%, "
                  f"max {np.nanmax(all_rec):.0f}%; {hit}/{len(all_rec)} samples recover "
                  "at least half the real epitope")
            exp.summary({"epitope/median_recall_pct": float(np.nanmedian(all_rec)),
                         "epitope/min_recall_pct": float(np.nanmin(all_rec)),
                         "epitope/max_recall_pct": float(np.nanmax(all_rec)),
                         "epitope/samples_recovering_half": hit,
                         "epitope/samples_total": len(all_rec)})
        write_run_index(out, ids, ref, before, after, fracs, seed_rows)
        exp.artifact_dir(f"overfit_{run_slug}_pdbs", out)

        if len(ids) > 1:
            print(f"\nacross {len(ids)} examples: gap closed median {med_frac:.0f}%, "
                  f"worst {np.nanmin(fracs):.0f}%, spread {np.nanmax(fracs) - np.nanmin(fracs):.0f} pts")
            print(line("after MEDIAN", med_after))

        if med_frac >= 50 and med_after["sheet"] > 25:
            print("\nVERDICT: the adapters can reach the separated Ig arrangement. "
                  "The collapse is a training problem.")
        elif med_frac >= 50:
            print("\nVERDICT: separation learned, but the fold degraded -- the same tradeoff the "
                  "ablation showed, now inside training.")
        else:
            print("\nVERDICT: the adapters did NOT learn to separate the chains even on examples "
                  "seen hundreds of times. Stage 3 needs a mechanism, not more data.")
        print(f"\npdbs: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
