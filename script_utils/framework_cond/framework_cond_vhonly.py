"""Control: generate VH ALONE, with VL supplied as a fixed-coordinate target.

This is the decisive test for why the paired VH+VL run collapses (571 inter-chain
contacts and 2.49 A centroid separation, against 37 and 22.82 A for the real Fv).

Hypothesis being tested: the collapse is not a missing chain-type signal but the
learned SEMANTICS of chain_idx_pair.  In training, CroppingTransform2
(transforms.py:460) picks exactly ONE binder chain and every other chain is a
target with fixed coordinates, so the only cross-chain pairs the model ever saw
were binder<->given-target.  "Different chain" therefore means "that is the
given target, do not be continuous with it" -- not "that is another domain you
are also building, keep it separate but packed".  With two simultaneously-noisy
chains those semantics do not apply.

This run matches training exactly: one noisy chain, everything else given.
VL is moved into the target alongside the antigen, at its true pose.  If VH now
packs correctly against the fixed VL -- contacts near 37, centroid separation
near 22.8 A, low in-frame RMSD -- the hypothesis is confirmed, the collapse is a
consequence of plan blocker #1 (training assumes one binder chain), and the fix
is training rather than a new architectural signal.

Note the target now has TWO chains (VL and antigen); ted_dimers.yaml sets
max_num_target_chains: -1, so that is supported.

Run from the repository root:
    .venv/bin/python script_utils/framework_cond/framework_cond_vhonly.py
"""

import os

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
N_SAMPLES = int(os.environ.get("FW_N", "5"))
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0
CH_H, CH_L, CH_AG = 7, 11, 2

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"vhonly_{COMPLEX}")

CDR_VH = [(26, 35), (50, 65), (95, 102)]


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


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)
    n = len(vh_rt)
    n_vl, n_ag = len(vl_rt), len(ag_rt)
    n_t = n_vl + n_ag

    cdr = torch.zeros(n, dtype=torch.bool)
    for lo, hi in CDR_VH:
        cdr[lo - 1 : min(hi, n)] = True
    fw = ~cdr

    # target-centred frame on the ANTIGEN, as before, so frames stay comparable
    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    vh_nm = vh_c / 10.0 - com[:, None, :]
    vl_nm = vl_c / 10.0 - com[:, None, :]
    ag_nm = ag_c / 10.0 - com[:, None, :]

    # target = VL (fixed, true pose) + antigen
    tgt_x = torch.cat([vl_nm, ag_nm], 0)
    tgt_cm = torch.cat([vl_cm, ag_cm], 0)
    tgt_rt = torch.cat([vl_rt, ag_rt], 0)
    tgt_ch = torch.cat([torch.ones(n_vl, dtype=torch.long),
                        torch.full((n_ag,), 2, dtype=torch.long)])
    # hotspots: antigen residues contacting the true Fv (not the VL positions)
    dmin = torch.cdist(ag_c[:, 1, :], torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)).min(dim=1).values
    tgt_hs = torch.cat([torch.zeros(n_vl, dtype=torch.bool), dmin < HOTSPOT_CUTOFF])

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
        "residue_pdb_idx": b(torch.arange(1, n + 1).float()),
        "chains": b(torch.zeros(n, dtype=torch.long)),
        "hotspot_mask": b(torch.zeros(n, dtype=torch.bool)),
        "x_target": b(tgt_x), "target_mask": b(tgt_cm),
        "seq_target": b(tgt_rt), "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(tgt_ch), "target_hotspot_mask": b(tgt_hs),
        "nsamples": 1, "nres": n, "batch_size": 1,
    }

    ref_vh = (vh_nm[:, 1, :] * 10.0).numpy()
    vl_ca = (vl_nm[:, 1, :] * 10.0).numpy()
    ag_ca = (ag_nm[:, 1, :] * 10.0).numpy()

    def report(tag, ca, aatype, label):
        d = np.linalg.norm(ca[:, None] - vl_ca[None, :], axis=-1)
        agd = np.linalg.norm(ca[:, None] - ag_ca[None, :], axis=-1)
        rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
        print(f"  {label:26s} VH-VL contacts {int((d < 8).sum()):4d}  centroid "
              f"{np.linalg.norm(ca.mean(0) - vl_ca.mean(0)):6.2f}A  "
              f"in-frame {float(np.sqrt(((ca - ref_vh) ** 2).sum(1).mean())):6.2f}A  "
              f"superposed {kabsch(ca, ref_vh):5.2f}A  Rg {rg:5.2f}A  "
              f"->AG {int((agd < 8).sum()):3d}  fw-match "
              f"{float((aatype[fw] == vh_rt[fw]).float().mean()) * 100:5.1f}%")

    print(f"complex {COMPLEX}: designed VH n={n} (framework {int(fw.sum())}, cdr {int(cdr.sum())})")
    print(f"target: VL n={n_vl} at TRUE pose + antigen n={n_ag}, total {n_t}, "
          f"hotspots {int(tgt_hs.sum())}")
    print(f"reference (real VH vs real VL): contacts "
          f"{int((np.linalg.norm(ref_vh[:, None] - vl_ca[None, :], axis=-1) < 8).sum())}, "
          f"centroid {np.linalg.norm(ref_vh.mean(0) - vl_ca.mean(0)):.2f}A\n")

    for cond, use_rt in [("A_framework", True), ("B_none", False)]:
        for seed in range(N_SAMPLES):
            batch = dict(base)
            batch["residue_type"] = b(vh_rt)
            batch["mask_dict"] = {"residue_type": b(fw)}
            batch["use_residue_type_feature"] = use_rt
            batch["use_ca_coors_nm_feature"] = False
            torch.manual_seed(seed)
            try:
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
                c37 = prots["coors"][0].detach().cpu().numpy()
                aat = prots["residue_type"][0].long().cpu()
            except Exception as e:
                print(f"  {cond} seed {seed}: FAILED {type(e).__name__}: {str(e)[:70]}")
                continue
            # write VH + fixed VL + antigen so the interface is inspectable
            allc = np.concatenate([c37, (vl_nm * vl_cm[..., None]).numpy() * 10.0,
                                   (ag_nm * ag_cm[..., None]).numpy() * 10.0])
            alla = np.concatenate([aat.numpy(), vl_rt.numpy(), ag_rt.numpy()])
            allci = np.concatenate([np.full(n, CH_H), np.full(n_vl, CH_L), np.full(n_ag, CH_AG)])
            write_prot_to_pdb(allc, os.path.join(OUT, f"{cond}_seed{seed:02d}.pdb"),
                              aatype=alla, chain_index=allci, no_indexing=True, overwrite=True)
            report(f"{cond}_seed{seed:02d}", c37[:, 1, :], aat, f"{cond} seed {seed}")

    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
