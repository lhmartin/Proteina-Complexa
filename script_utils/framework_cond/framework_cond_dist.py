"""Distributions, not single draws: N generations per condition.

Every number in results.txt sections 3 and 4 came from n = 1 per condition.  The
large gaps (VH/VL contacts 571 vs 37, VH RMSD 5.13 vs 13.74 A) are not plausibly
noise, but the secondary-structure percentages and exact RMSDs needed a
distribution behind them.  This runs N seeds per condition and reports
median [IQR] per metric, writing one CSV row per sample as it goes so a failure
part way through does not lose the completed samples.

Run from the repository root:
    .venv/bin/python script_utils/framework_cond/framework_cond_dist.py
    FW_COMPLEX=1n8z FW_N=10 .venv/bin/python script_utils/framework_cond/framework_cond_dist.py

Conditions are identical batches differing in one boolean:
  A  use_residue_type_feature=True   framework identity at 162 of 223 positions
  B  use_residue_type_feature=False  the same tensors present but read as zeros
Neither supplies any Fv coordinates, so the pose is never given.
"""

import csv
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile

from proteinfoundation.datasets.structure_data import atomarray_to_atom37
from proteinfoundation.proteina import Proteina
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb
from proteinfoundation.utils.sample_utils import sample_formatting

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
COMPLEX = os.environ.get("FW_COMPLEX", "1a2y")
N_SAMPLES = int(os.environ.get("FW_N", "20"))
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0
IDX_OFFSET = 500
CH_H, CH_L, CH_AG = 7, 11, 2

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"dist_{COMPLEX}")

# Legacy hardcoded sequential windows.  These are WRONG -- see results.txt
# section 12 and ab_numbering.py: they free ~21 true framework positions,
# including the conserved intradomain-disulfide cysteine at IMGT 104 (1a2y VH
# sequential position 95).  Kept only so FW_NUMBERING=legacy can reproduce the
# earlier runs; IMGT is the default.
CDR_VH = [(26, 35), (50, 65), (95, 102)]
CDR_VL = [(24, 34), (50, 56), (89, 97)]
NUMBERING = os.environ.get("FW_NUMBERING", "imgt")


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
    keep = (rt >= 0) & (rt < 20) & d.coord_mask[:, 1].bool()
    return d.coords[keep].float(), d.coord_mask[keep].bool(), rt[keep]


def cdr_mask(n, ranges):
    m = torch.zeros(n, dtype=torch.bool)
    for lo, hi in ranges:
        m[lo - 1 : min(hi, n)] = True
    return m


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, W = np.linalg.svd(Pc.T @ Qc)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return float(np.sqrt((((Pc @ R) - Qc) ** 2).sum(1).mean()))


def rms(P, Q):
    return float(np.sqrt(((P - Q) ** 2).sum(1).mean()))


def summarise(rows, cond, keys):
    sel = [r for r in rows if r["cond"] == cond]
    if not sel:
        return
    out = []
    for k in keys:
        v = np.array([r[k] for r in sel], dtype=float)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            out.append(f"{k}=n/a")
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        out.append(f"{k} {med:.2f} [{q1:.2f}-{q3:.2f}]")
    print(f"  {cond:12s} n={len(sel):2d}  " + "  ".join(out))


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)

    n_h, n_l = vh_rt.shape[0], vl_rt.shape[0]
    n, n_t = n_h + n_l, ag_rt.shape[0]
    fv_ca_true = torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)
    dmin = torch.cdist(ag_c[:, 1, :], fv_ca_true).min(dim=1).values
    hotspot = dmin < HOTSPOT_CUTOFF

    if NUMBERING == "imgt":
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ab_numbering import imgt_masks

        fw_np, cdr_np, _ids, _recs = imgt_masks(
            PDB, [(VH_CHAIN, VH_N), (VL_CHAIN, VL_N)])
        fw = torch.from_numpy(fw_np)
        print(f"IMGT masks: framework {int(fw_np.sum())}, cdr {int(cdr_np.sum())}")
    else:
        fw = ~torch.cat([cdr_mask(n_h, CDR_VH), cdr_mask(n_l, CDR_VL)])
        print(f"LEGACY hardcoded masks: framework {int(fw.sum())} "
              f"(known to mislabel ~21 framework positions as CDR, "
              f"including the conserved Cys at IMGT 104)")
    seq_true = torch.cat([vh_rt, vl_rt])
    chains = torch.cat([torch.zeros(n_h, dtype=torch.long), torch.ones(n_l, dtype=torch.long)])
    idx = torch.cat([torch.arange(1, n_h + 1), torch.arange(1, n_l + 1) + IDX_OFFSET]).float()
    ci = np.where(chains.numpy() == 0, CH_H, CH_L)

    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_c / 10.0 - com[:, None, :]
    true_nm = torch.cat([vh_c, vl_c], 0) / 10.0 - com[:, None, :]
    ref_ca = (true_nm[:, 1, :] * 10.0).numpy()
    ref_h, ref_l = ref_ca[:n_h], ref_ca[n_h:]
    ag_ca_a = (ag_nm[:, 1, :] * 10.0).numpy()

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
    base = {
        "mask": b(torch.ones(n, dtype=torch.bool)),
        "residue_pdb_idx": b(idx),
        "chains": b(chains),
        "hotspot_mask": b(torch.zeros(n, dtype=torch.bool)),
        "x_target": b(ag_nm),
        "target_mask": b(ag_cm),
        "seq_target": b(ag_rt),
        "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.full((n_t,), 2, dtype=torch.long)),
        "target_hotspot_mask": b(hotspot),
        "nsamples": 1, "nres": n, "batch_size": 1,
    }

    print(f"complex {COMPLEX}: VH={n_h} VL={n_l} designed={n} (framework {int(fw.sum())}, cdr {int((~fw).sum())})")
    print(f"target chain {AG_CHAIN}: n={n_t}, hotspots={int(hotspot.sum())}")
    print(f"{N_SAMPLES} samples per condition, {NSTEPS} steps, device {DEV}\n")

    csv_path = os.path.join(OUT, "samples.csv")
    # cent_d and rg_h / rg_l are the real diagnostics for the VH/VL collapse.
    # Inter-chain contact count alone cannot tell "correctly packed" from "not
    # touching": the unconditioned samples have FEWER contacts than the real Fv
    # while still forming two separate bodies, whereas the conditioned ones have
    # two near-coincident centroids.
    keys = ["helix", "sheet", "fw_match", "rg", "rg_h", "rg_l", "cent_d",
            "vhvl", "ag_ct", "ag_hs", "breaks", "inframe", "superposed",
            "vh_rmsd", "vl_rmsd"]
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["cond", "seed"] + keys)
    wr.writeheader()
    rows = []

    def metrics(coords_a, aatype, tag):
        path = os.path.join(OUT, f"{tag}.pdb")
        write_prot_to_pdb(coords_a, path, aatype=aatype.numpy(), chain_index=ci,
                          no_indexing=True, overwrite=True)
        try:
            arr = PDBFile.read(path).get_structure(model=1)
            arr = arr[struc.filter_amino_acids(arr)]
            sse = struc.annotate_sse(arr)
            helix = float((sse == "a").mean()) * 100 if len(sse) else float("nan")
            sheet = float((sse == "b").mean()) * 100 if len(sse) else float("nan")
        except Exception:
            helix = sheet = float("nan")
        ca = coords_a[:, 1, :]
        d = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
        agd = np.linalg.norm(ca[:, None] - ag_ca_a[None, :], axis=-1)
        step = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
        same = chains.numpy()[1:] == chains.numpy()[:-1]
        rg_of = lambda X: float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))
        return {
            "helix": helix, "sheet": sheet,
            "fw_match": float((aatype[fw] == seq_true[fw]).float().mean()) * 100,
            "rg": rg_of(ca),
            "rg_h": rg_of(ca[:n_h]),
            "rg_l": rg_of(ca[n_h:]),
            "cent_d": float(np.linalg.norm(ca[:n_h].mean(0) - ca[n_h:].mean(0))),
            "vhvl": int((d[:n_h, n_h:] < 8.0).sum()),
            "ag_ct": int((agd < 8.0).sum()),
            "ag_hs": int((agd[:, hotspot.numpy()] < 8.0).sum()),
            "breaks": int((step[same] > 4.5).sum()),
            "inframe": rms(ca, ref_ca),
            "superposed": kabsch(ca, ref_ca),
            "vh_rmsd": kabsch(ca[:n_h], ref_h),
            "vl_rmsd": kabsch(ca[n_h:], ref_l),
        }

    # reference row
    rr = metrics((true_nm * torch.cat([vh_cm, vl_cm], 0)[..., None]).numpy() * 10.0,
                 seq_true, "ref_TRUE")
    print("  reference (real Fv): " + "  ".join(f"{k} {rr[k]:.2f}" for k in keys) + "\n")

    t0 = time.time()
    for cond, use_rt in [("A_framework", True), ("B_none", False)]:
        for seed in range(N_SAMPLES):
            try:
                batch = dict(base)
                batch["residue_type"] = b(seq_true)
                batch["mask_dict"] = {"residue_type": b(fw)}
                batch["use_residue_type_feature"] = use_rt
                batch["use_ca_coors_nm_feature"] = False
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
                        data_modes=list(model.fm.data_modes), autoencoder=model.autoencoder,
                    )
                m = metrics(prots["coors"][0].detach().cpu().numpy(),
                            prots["residue_type"][0].long().cpu(),
                            f"{cond}_seed{seed:02d}")
            except Exception as e:
                print(f"  {cond} seed {seed}: FAILED {type(e).__name__}: {str(e)[:80]}")
                continue
            row = {"cond": cond, "seed": seed, **m}
            rows.append(row)
            wr.writerow(row)
            fh.flush()
            el = time.time() - t0
            print(f"  {cond} seed {seed:2d}  sheet {m[chr(39)+chr(39)]:5.1f}" if False else f"  {cond} seed {seed:2d}  sheet {m['sheet']:5.1f}  vh {m['vh_rmsd']:6.2f}"
                  f"  vl {m['vl_rmsd']:6.2f}  centd {m['cent_d']:5.2f}  inframe {m['inframe']:6.2f}"
                  f"   [{el/60:.1f} min]")
    fh.close()

    print(f"\n=== median [IQR] over {N_SAMPLES} samples ===")
    for cond in ["A_framework", "B_none"]:
        summarise(rows, cond, ["sheet", "helix", "vh_rmsd", "vl_rmsd", "cent_d", "rg_h", "vhvl", "inframe", "fw_match"])
    print(f"\ncsv: {csv_path}")
    print(f"pdbs: {OUT}")


if __name__ == "__main__":
    main()
