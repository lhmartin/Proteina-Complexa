"""Does the residue-index offset do anything for VH/VL separation?

The paired probes have ALWAYS offset the VL residue index by 500
(`framework_cond_fv.py:62`, `framework_cond_dist.py:51`,
`framework_cond_hotspot.py:68`), on the reasoning that `rel_seq_sep` is
chain-blind: `SequenceSeparationPairFeat` (`pair_feats.py:67-74`) bins
`residue_pdb_idx[i] - residue_pdb_idx[j]` with no chain term, and raw PDB
`res_id` restarts at 1 in every chain (measured on 1a2y: A 1-107, B 1-116,
C 1-129).  Without an offset, VH residue 50 and VL residue 50 report a
separation of ZERO -- the same bin as the diagonal.  With `seq_sep_dim: 127`
the bins saturate at +/-62, so any offset above ~63 pushes every inter-chain
pair into the end bin.

So the offset has been on since the first paired run, and the two-chain
collapse happened anyway.  What has never been measured is the offset against
its own absence, which is the only way to know whether it helps at all.  This
script runs that ablation, and in the same pass ablates `chains` -- the input
to `chain_idx_pair`, the ONE feature in the trained checkpoint that can express
"different chain" (`pair_feats.py:23`, a single bit, `chains[i] != chains[j]`).

Four arms:
    A_off500_ch01   offset 500, chains 0/1    the current probe configuration
    B_off0_ch01     no offset, chains 0/1     what raw PDB numbering gives
    C_off500_ch00   offset 500, chains all 0  chain_idx_pair blinded
    D_off0_ch00     no offset, chains all 0   no chain signal at all

How to read it.  If A, B, C and D are indistinguishable, neither available
chain signal is being used and the collapse cannot be fixed by relabelling the
input -- it needs training on two-chain binders, because `CroppingTransform2`
(`transforms.py:460`) kept exactly one binder chain, so `chain_idx_pair` has
only ever meant "that part is the target, do not design it".  If A beats B, the
offset is a real lever and the dataset should carry it.  If A beats C, the
model does read `chain_idx_pair` on the binder axis, and the two-chain case is
a fine-tuning problem rather than a representation problem.

Metrics.  Shape is measured per chain, because a fused blob and two folded
domains can share a joint RMSD:
    rmsd_h/rmsd_l   superposed RMSD of each designed chain to its true domain
    rg_h/rg_l       per-chain radius of gyration (a V domain is ~13-14 A)
    cent_d          VH centroid to VL centroid distance
    hl_ct           VH-VL CA contacts < 8 A (the interface)
    clash           inter-chain CA pairs < 3.5 A (fusion, not an interface)
    fw              framework sequence recovery over supplied positions
    breaks          intra-chain CA-CA steps > 4.5 A

Framework and CDR masks come from IMGT numbering via ab_numbering, not the
legacy sequential windows, which left the conserved Cys104 free.

Run from the repository root:
    .venv/bin/python script_utils/framework_cond/framework_cond_chainsep.py
    CS_N=4 .venv/bin/python script_utils/framework_cond/framework_cond_chainsep.py
"""

import csv
import os
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ab_numbering import imgt_masks  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from script_utils.exp_logging import ExpRun  # noqa: E402

from proteinfoundation.datasets.structure_data import atomarray_to_atom37  # noqa: E402
from proteinfoundation.proteina import Proteina  # noqa: E402
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb  # noqa: E402
from proteinfoundation.utils.sample_utils import sample_formatting  # noqa: E402

PDB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "ae_recon", "pdbs")
CKPT = "./ckpts/complexa.ckpt"
AE_CKPT = "./ckpts/complexa_ae.ckpt"
SAMPLING_CFG = "./configs/pipeline/model_sampling.yaml"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

COMPLEXES = {
    "1a2y": ("1a2y.pdb", ("B", 116), ("A", 107), "C", None),
    "1n8z": ("1n8z.pdb", ("B", 120), ("A", 107), "C", (480, 607)),
}
COMPLEX = os.environ.get("CS_COMPLEX", "1a2y")
N_SAMPLES = int(os.environ.get("CS_N", "8"))
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0
CH_H, CH_L, CH_AG = 7, 11, 2

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"chainsep_{COMPLEX}")

# offset must exceed seq_sep_dim/2 - 1 = 62 to saturate the end bin
# (name, VL index offset, split `chains`, supply the framework)
# E and F complete the cube: the framework-off arms show that the separated
# two-domain geometry is in the pretrained prior, and whether the index offset
# is what unlocks it or whether the framework channel alone suppresses it.
ARMS = [
    ("A_off500_ch01", 500, True, True),
    ("B_off0_ch01", 0, True, True),
    ("C_off500_ch00", 500, False, True),
    ("D_off0_ch00", 0, False, True),
    ("E_off500_nofw", 500, True, False),
    ("F_off0_nofw", 0, True, False),
]

KEYS = ["rmsd_h", "rmsd_l", "rmsd_fv", "rg_h", "rg_l", "cent_d", "hl_ct",
        "clash", "ag_ct", "ag_hs", "fw", "sheet", "breaks"]


def to_atom37(chain_id, nres, name, id_range=None):
    arr = PDBFile.read(PDB).get_structure(model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    arr = arr[~arr.hetero]
    sub = arr[arr.chain_id == chain_id]
    if id_range is not None:
        lo, hi = id_range
        sub = sub[(sub.res_id >= lo) & (sub.res_id <= hi)]
    ids = []
    for r in sub.res_id:
        if not ids or ids[-1] != r:
            ids.append(r)
    if nres is not None:
        ids = ids[:nres]
    d = atomarray_to_atom37(sub[np.isin(sub.res_id, np.array(ids))], sample_id=name)
    rt = d.residue_type.long()
    k = (rt >= 0) & (rt < 20) & d.coord_mask[:, 1].bool()
    return d.coords[k].float(), d.coord_mask[k].bool(), rt[k]


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, W = np.linalg.svd(Pc.T @ Qc)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return float(np.sqrt((((Pc @ R) - Qc) ** 2).sum(1).mean()))


def rg(ca):
    return float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))


def summarise(rows, arm):
    sel = [r for r in rows if r["arm"] == arm]
    if not sel:
        print(f"  {arm:16s} no samples")
        return
    parts = []
    for k in KEYS:
        v = np.array([r[k] for r in sel], dtype=float)
        v = v[~np.isnan(v)]
        parts.append(f"{k} {np.median(v):.2f}" if len(v) else f"{k} n/a")
    print(f"  {arm:16s} n={len(sel):2d}  " + "  ".join(parts))


def main():
    os.makedirs(OUT, exist_ok=True)
    # One wandb run per invocation; the arms are a single experiment, so they
    # share it and are separated by the `arm` column rather than by run.
    exp = ExpRun(
        name=f"chainsep_{COMPLEX}",
        group="chainsep",
        tags=["chainsep", COMPLEX],
        notes="Which input channel carries VH/VL separation: index offset, chains, framework.",
        config={"complex": COMPLEX, "n_samples": N_SAMPLES, "nsteps": NSTEPS,
                "arms": [a[0] for a in ARMS],
                "hotspot_cutoff": HOTSPOT_CUTOFF},
    )
    exp.__enter__()
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)
    n_h, n_l, n_t = len(vh_rt), len(vl_rt), len(ag_rt)
    n = n_h + n_l

    # IMGT framework mask over the concatenated VH+VL span
    fw_np, cdr_np, cdr_id_np, recs = imgt_masks(PDB, [(VH_CHAIN, VH_N), (VL_CHAIN, VL_N)])
    fw = torch.from_numpy(fw_np[:n])
    seq_true = torch.cat([vh_rt, vl_rt])

    # target-centred frame
    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_c / 10.0 - com[:, None, :]
    vh_nm = vh_c / 10.0 - com[:, None, :]
    vl_nm = vl_c / 10.0 - com[:, None, :]

    fv_ca = torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)
    hotspot = torch.cdist(ag_c[:, 1, :], fv_ca).min(dim=1).values < HOTSPOT_CUTOFF

    ag_ca = (ag_nm[:, 1, :] * 10.0).numpy()
    hs_cols = hotspot.numpy()
    ref_h = (vh_nm[:, 1, :] * 10.0).numpy()
    ref_l = (vl_nm[:, 1, :] * 10.0).numpy()

    model = Proteina.load_from_checkpoint(CKPT, strict=False, autoencoder_ckpt_path=AE_CKPT)
    if model.autoencoder is None or model.autoencoder.decoder is None:
        full = Proteina.load_from_checkpoint(AE_CKPT, strict=False)
        model.autoencoder = full.autoencoder
        del full
    model.eval().to(DEV)
    for p in model.parameters():
        p.requires_grad = False
    cfg = OmegaConf.load(SAMPLING_CFG)

    b = lambda t: t.unsqueeze(0).to(DEV)
    ci = np.concatenate([np.full(n_h, CH_H), np.full(n_l, CH_L)])
    same_chain = np.concatenate([np.full(n_h, 0), np.full(n_l, 1)])
    adjacent_same = same_chain[1:] == same_chain[:-1]

    def metrics(coords_a, aatype, tag):
        path = os.path.join(OUT, f"{tag}.pdb")
        write_prot_to_pdb(coords_a, path, aatype=aatype.numpy(), chain_index=ci,
                          no_indexing=True, overwrite=True)
        try:
            arr = PDBFile.read(path).get_structure(model=1)
            arr = arr[struc.filter_amino_acids(arr)]
            sse = struc.annotate_sse(arr)
            sheet = float((sse == "b").mean()) * 100 if len(sse) else float("nan")
        except Exception:
            sheet = float("nan")
        ca = coords_a[:, 1, :]
        ca_h, ca_l = ca[:n_h], ca[n_h:]
        inter = np.linalg.norm(ca_h[:, None] - ca_l[None, :], axis=-1)
        agd = np.linalg.norm(ca[:, None] - ag_ca[None, :], axis=-1)
        step = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
        return {
            "rmsd_h": kabsch(ca_h, ref_h),
            "rmsd_l": kabsch(ca_l, ref_l),
            "rmsd_fv": kabsch(ca, np.concatenate([ref_h, ref_l])),
            "rg_h": rg(ca_h),
            "rg_l": rg(ca_l),
            "cent_d": float(np.linalg.norm(ca_h.mean(0) - ca_l.mean(0))),
            "hl_ct": int((inter < 8.0).sum()),
            "clash": int((inter < 3.5).sum()),
            "ag_ct": int((agd < 8.0).sum()),
            "ag_hs": int((agd[:, hs_cols] < 8.0).sum()),
            "fw": float((aatype[fw] == seq_true[fw]).float().mean()) * 100,
            "sheet": sheet,
            "breaks": int((step[adjacent_same] > 4.5).sum()),
        }

    print(f"complex {COMPLEX}: designed VH={n_h} VL={n_l} total={n}  "
          f"IMGT framework {int(fw.sum())} cdr {int((~fw).sum())}")
    for (c, _), r in zip([(VH_CHAIN, VH_N), (VL_CHAIN, VL_N)], recs):
        print(f"  chain {c}: anarcii type {r['chain_type']} score {r['score']:.1f}")
    print(f"target: antigen {AG_CHAIN} n={n_t}, hotspots {int(hotspot.sum())}")
    print("seq_sep_dim is 127, so bins saturate at +/-62: any offset > 63 is equivalent\n")

    true_c = torch.cat([vh_nm, vl_nm], 0)
    true_cm = torch.cat([vh_cm, vl_cm], 0)
    rr = metrics((true_c * true_cm[..., None]).numpy() * 10.0, seq_true, "ref_TRUE")
    print("  reference (real): " + "  ".join(f"{k} {rr[k]:.2f}" for k in KEYS) + "\n")

    csv_path = os.path.join(OUT, "samples.csv")
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["arm", "seed"] + KEYS)
    wr.writeheader()
    rows = []

    t0 = time.time()
    for arm, offset, split_chains, use_fw in ARMS:
        idx = torch.cat([torch.arange(1, n_h + 1),
                         torch.arange(1, n_l + 1) + offset]).float()
        chains = (torch.cat([torch.zeros(n_h, dtype=torch.long),
                             torch.ones(n_l, dtype=torch.long)])
                  if split_chains else torch.zeros(n, dtype=torch.long))
        for seed in range(N_SAMPLES):
            try:
                batch = {
                    "mask": b(torch.ones(n, dtype=torch.bool)),
                    "residue_pdb_idx": b(idx),
                    "chains": b(chains),
                    "hotspot_mask": b(torch.zeros(n, dtype=torch.bool)),
                    "x_target": b(ag_nm), "target_mask": b(ag_cm),
                    "seq_target": b(ag_rt),
                    "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
                    "target_chains": b(torch.full((n_t,), 2, dtype=torch.long)),
                    "target_hotspot_mask": b(hotspot),
                    "nsamples": 1, "nres": n, "batch_size": 1,
                    "residue_type": b(seq_true),
                    "mask_dict": {"framework": b(fw)},
                    "use_framework_feature": use_fw,
                    "use_ca_coors_nm_feature": False,
                }
                torch.manual_seed(seed)
                with torch.no_grad():
                    gen = model.fm.full_simulation(
                        batch=batch, predict_for_sampling=model.predict_for_sampling,
                        nsteps=NSTEPS, nsamples=1, n=n, self_cond=cfg.args.self_cond,
                        sampling_model_args=cfg.model, device=torch.device(DEV),
                    )
                    prots = sample_formatting(
                        x=gen, extra_info={"mask": batch["mask"]},
                        ret_mode="coors37_n_aatype",
                        data_modes=list(model.fm.data_modes),
                        autoencoder=model.autoencoder,
                    )
                c37 = prots["coors"][0].detach().cpu().numpy()
                aat = prots["residue_type"][0].long().cpu()
                m = metrics(c37, aat, f"{arm}_seed{seed:02d}")
            except Exception as e:
                print(f"  {arm} seed {seed}: FAILED {type(e).__name__}: {str(e)[:70]}")
                continue
            rows.append({"arm": arm, "seed": seed, **m})
            wr.writerow(rows[-1])
            exp.log({f"{arm}/{k}": float(m[k]) for k in KEYS} | {f"{arm}/seed": seed})
            fh.flush()
            print(f"  {arm:16s} seed {seed:2d}  rmsd_h {m['rmsd_h']:5.2f} rmsd_l {m['rmsd_l']:5.2f}"
                  f"  rg {m['rg_h']:5.2f}/{m['rg_l']:5.2f}  cent_d {m['cent_d']:6.2f}"
                  f"  hl {m['hl_ct']:4d} clash {m['clash']:3d}  fw {m['fw']:5.1f}"
                  f"   [{(time.time()-t0)/60:.1f} min]")
    fh.close()

    print(f"\n=== median over {N_SAMPLES} seeds ===")
    print("  reference (real): " + "  ".join(f"{k} {rr[k]:.2f}" for k in KEYS))
    for arm, _, _, _ in ARMS:
        summarise(rows, arm)

    # The medians are what the doc quotes, so they go in the summary where the
    # wandb run table can sort on them; every sample goes in the table.
    exp.summary({f"real/{k}": float(rr[k]) for k in KEYS})
    for arm, offset, split_chains, use_fw in ARMS:
        sel = [r for r in rows if r["arm"] == arm]
        if not sel:
            continue
        for k in KEYS:
            v = np.array([r[k] for r in sel], dtype=float)
            v = v[~np.isnan(v)]
            if len(v):
                exp.summary({f"{arm}/median/{k}": float(np.median(v))})
        exp.summary({f"{arm}/n": len(sel), f"{arm}/offset": offset,
                     f"{arm}/split_chains": split_chains, f"{arm}/use_framework": use_fw})
    exp.table("samples", [[r["arm"], r["seed"]] + [r[k] for k in KEYS] for r in rows],
              columns=["arm", "seed"] + KEYS)
    exp.artifact_dir(f"chainsep_{COMPLEX}_pdbs", OUT)
    print(f"\ncsv: {csv_path}\npdbs: {OUT}")
    exp.__exit__(None, None, None)


if __name__ == "__main__":
    main()
