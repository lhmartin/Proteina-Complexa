"""Does hotspot conditioning attract the binder to the epitope?

Every run in results.txt sections 2-11 already supplied target_hotspot_mask
(antigen residues within 10 A of the true Fv), so the poor placement measured
there -- in-frame RMSD 23.27 A median in the best condition -- was measured
WITH hotspots on.  That makes "turn hotspots on" the wrong experiment; the
informative one is hotspots ON vs OFF, which had never been run.

This is a 2 x 2: {framework sequence on, off} x {hotspots on, off}.

MODE=single (default) designs VH ALONE against the antigen.  That is the only
configuration where placement is both genuinely free and in-distribution: one
noisy chain, matching CroppingTransform2 (transforms.py:460), and no partner
chain pinning the pose the way framework_cond_vhonly.py does.  Section 11's
0.62 A came from a strongly over-determined setup and says nothing about
placement; here the model must actually find the epitope.

MODE=paired designs VH + VL, to complete the paired picture against the
existing hotspots-on dist_1a2y data.  Expect the two-chain collapse (finding
10) to persist regardless of hotspots.

Placement metrics, all in the target-centred frame so they measure ABSOLUTE
position, not shape:
  hs_cd    binder centroid -> hotspot centroid distance   (the attraction metric)
  hs_min   closest binder CA to any hotspot CA
  ag_ct    binder-antigen CA contacts < 8 A
  ag_hs    of those, contacts to hotspot residues
  hs_frac  ag_hs / ag_ct, i.e. is contact SELECTIVE for the epitope
  inframe  RMSD to the true VH without superposition

Run from the repository root:
    .venv/bin/python script_utils/framework_cond/framework_cond_hotspot.py
    MODE=paired FW_N=10 .venv/bin/python script_utils/framework_cond/framework_cond_hotspot.py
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
N_SAMPLES = int(os.environ.get("FW_N", "10"))
MODE = os.environ.get("MODE", "single")
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0
IDX_OFFSET = 500
CH_H, CH_L, CH_AG = 7, 11, 2

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "out", f"hotspot_{MODE}_{COMPLEX}")

CDR_VH = [(26, 35), (50, 65), (95, 102)]
CDR_VL = [(24, 34), (50, 56), (89, 97)]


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


def cdr_mask(n, rs):
    m = torch.zeros(n, dtype=torch.bool)
    for lo, hi in rs:
        m[lo - 1:min(hi, n)] = True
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
        print(f"  {cond:22s} no samples")
        return
    parts = []
    for k in keys:
        v = np.array([r[k] for r in sel], dtype=float)
        v = v[~np.isnan(v)]
        if not len(v):
            parts.append(f"{k} n/a")
            continue
        parts.append(f"{k} {np.median(v):.2f} "
                     f"[{np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}]")
    print(f"  {cond:22s} n={len(sel):2d}  " + "  ".join(parts))


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)
    n_h, n_l, n_t = len(vh_rt), len(vl_rt), len(ag_rt)

    paired = MODE == "paired"
    if paired:
        n = n_h + n_l
        fw = ~torch.cat([cdr_mask(n_h, CDR_VH), cdr_mask(n_l, CDR_VL)])
        seq_true = torch.cat([vh_rt, vl_rt])
        chains = torch.cat([torch.zeros(n_h, dtype=torch.long),
                            torch.ones(n_l, dtype=torch.long)])
        idx = torch.cat([torch.arange(1, n_h + 1),
                         torch.arange(1, n_l + 1) + IDX_OFFSET]).float()
        ci = np.concatenate([np.full(n_h, CH_H), np.full(n_l, CH_L)])
    else:
        n = n_h
        fw = ~cdr_mask(n_h, CDR_VH)
        seq_true = vh_rt
        chains = torch.zeros(n_h, dtype=torch.long)
        idx = torch.arange(1, n_h + 1).float()
        ci = np.full(n_h, CH_H)

    # target-centred frame on the antigen
    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_c / 10.0 - com[:, None, :]
    vh_nm = vh_c / 10.0 - com[:, None, :]
    vl_nm = vl_c / 10.0 - com[:, None, :]

    # hotspots: antigen residues near the TRUE Fv
    dmin = torch.cdist(ag_c[:, 1, :],
                       torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)).min(dim=1).values
    hotspot = dmin < HOTSPOT_CUTOFF

    ag_ca = (ag_nm[:, 1, :] * 10.0).numpy()
    hs_ca = ag_ca[hotspot.numpy()]
    hs_cent = hs_ca.mean(0)
    ref_h = (vh_nm[:, 1, :] * 10.0).numpy()
    ref_l = (vl_nm[:, 1, :] * 10.0).numpy()
    ref_ca = np.concatenate([ref_h, ref_l]) if paired else ref_h

    model = Proteina.load_from_checkpoint(CKPT, strict=False,
                                          autoencoder_ckpt_path=AE_CKPT)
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
        "x_target": b(ag_nm), "target_mask": b(ag_cm),
        "seq_target": b(ag_rt), "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.full((n_t,), 2, dtype=torch.long)),
        "nsamples": 1, "nres": n, "batch_size": 1,
    }

    keys = ["hs_cd", "hs_min", "ag_ct", "ag_hs", "hs_frac", "inframe",
            "superposed", "sheet", "helix", "fw_match", "rg", "breaks"]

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
        agd = np.linalg.norm(ca[:, None] - ag_ca[None, :], axis=-1)
        hsd = np.linalg.norm(ca[:, None] - hs_ca[None, :], axis=-1)
        step = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
        same = chains.numpy()[1:] == chains.numpy()[:-1]
        ag_ct = int((agd < 8.0).sum())
        ag_hs = int((hsd < 8.0).sum())
        return {
            "hs_cd": float(np.linalg.norm(ca.mean(0) - hs_cent)),
            "hs_min": float(hsd.min()),
            "ag_ct": ag_ct,
            "ag_hs": ag_hs,
            "hs_frac": (ag_hs / ag_ct * 100) if ag_ct else float("nan"),
            "inframe": rms(ca, ref_ca),
            "superposed": kabsch(ca, ref_ca),
            "sheet": sheet, "helix": helix,
            "fw_match": float((aatype[fw] == seq_true[fw]).float().mean()) * 100,
            "rg": float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean())),
            "breaks": int((step[same] > 4.5).sum()),
        }

    print(f"complex {COMPLEX}  mode {MODE}  designed n={n} "
          f"(framework {int(fw.sum())}, cdr {int((~fw).sum())})")
    print(f"target: antigen chain {AG_CHAIN} n={n_t}, "
          f"hotspots {int(hotspot.sum())} (within {HOTSPOT_CUTOFF} A of true Fv)")

    true_nm = torch.cat([vh_nm, vl_nm], 0) if paired else vh_nm
    true_cm = torch.cat([vh_cm, vl_cm], 0) if paired else vh_cm
    rr = metrics((true_nm * true_cm[..., None]).numpy() * 10.0, seq_true, "ref_TRUE")
    print("  reference (real): " + "  ".join(f"{k} {rr[k]:.2f}" for k in keys) + "\n")

    csv_path = os.path.join(OUT, "samples.csv")
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["cond", "seed"] + keys)
    wr.writeheader()
    rows = []

    conds = [
        ("A_fw_hs", True, True),
        ("B_fw_nohs", True, False),
        ("C_nofw_hs", False, True),
        ("D_nofw_nohs", False, False),
    ]

    t0 = time.time()
    for cond, use_rt, use_hs in conds:
        for seed in range(N_SAMPLES):
            try:
                batch = dict(base)
                batch["residue_type"] = b(seq_true)
                batch["mask_dict"] = {"residue_type": b(fw)}
                batch["use_residue_type_feature"] = use_rt
                batch["use_ca_coors_nm_feature"] = False
                batch["target_hotspot_mask"] = b(
                    hotspot if use_hs else torch.zeros(n_t, dtype=torch.bool))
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
                m = metrics(c37, aat, f"{cond}_seed{seed:02d}")
            except Exception as e:
                print(f"  {cond} seed {seed}: FAILED {type(e).__name__}: {str(e)[:70]}")
                continue
            row = {"cond": cond, "seed": seed, **m}
            rows.append(row)
            wr.writerow(row)
            fh.flush()
            print(f"  {cond:12s} seed {seed:2d}  hs_cd {m['hs_cd']:6.2f}  "
                  f"hs_min {m['hs_min']:6.2f}  ag_ct {m['ag_ct']:4d}  "
                  f"ag_hs {m['ag_hs']:4d}  hs_frac {m['hs_frac']:5.1f}  "
                  f"inframe {m['inframe']:6.2f}  sheet {m['sheet']:5.1f}  "
                  f"fw {m['fw_match']:5.1f}   [{(time.time()-t0)/60:.1f} min]")
    fh.close()

    print(f"\n=== median [IQR] over {N_SAMPLES} samples, mode {MODE} ===")
    print("  reference (real): " + "  ".join(f"{k} {rr[k]:.2f}" for k in keys))
    for cond, _, _ in conds:
        summarise(rows, cond, keys)
    print(f"\ncsv: {csv_path}")
    print(f"pdbs: {OUT}")


if __name__ == "__main__":
    main()
