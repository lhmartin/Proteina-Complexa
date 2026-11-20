"""Same pass as framework_seqpath_probe.py, but writes the decoded structures.

For each conditioning condition at t=0.5 it writes an all-atom PDB of the
model's predicted clean sample, with per-residue CA deviation from the true
structure in the B-factor column so CDRs and framework can be told apart by eye.
Also writes the true input and marks CDR residues in a separate file via
occupancy-style B-factors.
"""

import os

import numpy as np
import torch

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile

from proteinfoundation.datasets.structure_data import atomarray_to_atom37
from proteinfoundation.proteina import Proteina
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "single_pass")
PDB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ae_recon", "pdbs", "1n8z.pdb")
CKPT = "./ckpts/complexa.ckpt"
AE_CKPT = "./ckpts/complexa_ae.ckpt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CDR_H = [(26, 35), (50, 65), (95, 102)]
VH_CHAIN, VH_N = "B", 120
AG_CHAIN, AG_N = "C", 200
T_VAL = 0.5


def to_atom37(chain_id, nres, name):
    arr = PDBFile.read(PDB).get_structure(model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    arr = arr[~arr.hetero]
    sub = arr[arr.chain_id == chain_id]
    ids = []
    for r in sub.res_id:
        if not ids or ids[-1] != r:
            ids.append(r)
    ids = ids[:nres]
    d = atomarray_to_atom37(sub[np.isin(sub.res_id, np.array(ids))], sample_id=name)
    rt = d.residue_type.long()
    keep = (rt >= 0) & (rt < 20) & d.coord_mask[:, 1].bool()
    return d.coords[keep].float(), d.coord_mask[keep].bool(), rt[keep]


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_coords, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    ag_coords, ag_cm, ag_rt = to_atom37(AG_CHAIN, AG_N, "ag")
    n, n_t = vh_rt.shape[0], ag_rt.shape[0]

    cdr = torch.zeros(n, dtype=torch.bool)
    for lo, hi in CDR_H:
        cdr[lo - 1 : min(hi, n)] = True
    fw = ~cdr

    model = Proteina.load_from_checkpoint(CKPT, strict=False, autoencoder_ckpt_path=AE_CKPT)
    if model.autoencoder is None or model.autoencoder.decoder is None:
        full = Proteina.load_from_checkpoint(AE_CKPT, strict=False)
        model.autoencoder = full.autoencoder
        del full
    model.eval().to(DEV)
    for p in model.parameters():
        p.requires_grad = False

    b = lambda t: t.unsqueeze(0).to(DEV)
    # The dataloader centres structures (CenteringTransform, transforms.py:1653).
    # Centre the whole complex on the designed chain's CA mean, one shared frame.
    # Binder pipelines use center_mode: "target" (ted_dimers.yaml:46), i.e. the
    # frame origin is the TARGET centre of mass, not the designed chain's.
    com = (ag_coords[:, 1, :] / 10.0).mean(0, keepdim=True)
    coords_nm = vh_coords / 10.0 - com[:, None, :]
    ag_coords = ag_coords - com[:, None, :] * 10.0
    base = {
        "coords": b(vh_coords),
        "coords_nm": b(coords_nm),
        "coord_mask": b(vh_cm),
        "residue_type": b(vh_rt),
        "residue_pdb_idx": b(torch.arange(1, n + 1).float()),
        "chains": b(torch.zeros(n, dtype=torch.long)),
        "mask": b(vh_cm[:, 1].clone()),
        "ca_coors_nm": b(coords_nm[:, 1, :]),
        "hotspot_mask": b(torch.zeros(n, dtype=torch.bool)),
        "x_target": b(ag_coords / 10.0),
        "target_mask": b(ag_cm),
        "seq_target": b(ag_rt),
        "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.ones(n_t, dtype=torch.long)),
        "target_hotspot_mask": b(torch.zeros(n_t, dtype=torch.bool)),
        "batch_size": 1,
    }
    with torch.no_grad():
        z_true = model.autoencoder.encode(base)["z_latent"]
    x_1 = {"bb_ca": base["ca_coors_nm"], "local_latents": z_true}
    mask = base["mask"]
    scrambled = vh_rt[torch.randperm(n)]
    aa_true = vh_rt.cpu().numpy()
    ch0 = np.zeros(n, dtype=int)

    # true input, B-factor flags CDRs (50 = CDR, 0 = framework)
    write_prot_to_pdb(
        (coords_nm * vh_cm[..., None]).cpu().numpy() * 10.0,
        os.path.join(OUT, "vh_true_cdrflag.pdb"),
        aatype=aa_true, chain_index=ch0,
        b_factors=np.repeat((cdr.numpy() * 50.0)[:, None], 37, axis=1),
        no_indexing=True, overwrite=True,
    )

    def run(tag, use_rt, rt_tensor, rt_mask):
        batch = dict(base)
        batch["residue_type"] = b(rt_tensor)
        batch["mask_dict"] = {"residue_type": b(rt_mask)}
        batch["use_residue_type_feature"] = use_rt
        batch["use_ca_coors_nm_feature"] = False
        torch.manual_seed(0)
        t = {dm: torch.full((1,), T_VAL, device=DEV) for dm in model.fm.data_modes}
        x_0 = model.fm.sample_noise(n=n, shape=(1,), mask=mask, device=DEV)
        x_t = model.fm.interpolate(x_0=x_0, x_1=x_1, t=t, mask=mask)
        batch.update({"x_0": x_0, "x_1": x_1, "x_t": x_t, "t": t, "mask": mask})

        with torch.no_grad():
            nn_out = model.call_nn(batch, n_recycle=0)
            pred = model.fm.nn_out_to_clean_sample_prediction(batch=batch, nn_out=nn_out)
            dec = model.autoencoder.decode(pred["local_latents"], pred["bb_ca"], mask)

        rec = dec["coors_nm"][0]
        amask = vh_cm.to(DEV) & dec["atom_mask"][0].bool()
        ca_dev = (torch.norm(rec[:, 1, :] - coords_nm[:, 1, :].to(DEV), dim=-1) * 10.0).cpu()
        ca_rmsd = float(torch.sqrt((ca_dev**2).mean()))
        pred_rt = dec["residue_type"][0].long().cpu()
        rec_fw = float((pred_rt[fw] == vh_rt[fw]).float().mean()) * 100
        rec_cdr = float((pred_rt[cdr] == vh_rt[cdr]).float().mean()) * 100

        path = os.path.join(OUT, f"vh_pred_{tag}.pdb")
        write_prot_to_pdb(
            (rec * amask[..., None]).cpu().numpy() * 10.0, path,
            aatype=pred_rt.numpy(), chain_index=ch0,
            b_factors=np.repeat(ca_dev.numpy()[:, None], 37, axis=1),
            no_indexing=True, overwrite=True,
        )
        print(f"  {tag:14s} CA RMSD {ca_rmsd:6.2f} A   seq fw {rec_fw:5.1f}%  cdr {rec_cdr:5.1f}%"
              f"   CDR CA dev median {float(ca_dev[cdr].median()):5.2f} A"
              f"   fw CA dev median {float(ca_dev[fw].median()):5.2f} A")
        return path

    print(f"n={n}  framework={int(fw.sum())}  cdr={int(cdr.sum())}  t={T_VAL}\n")
    all_true = torch.ones(n, dtype=torch.bool)
    run("B_none", False, vh_rt, all_true)
    run("A_framework", True, vh_rt, fw)
    run("C_scrambled", True, scrambled, fw)
    run("D_fullseq", True, vh_rt, all_true)
    print(f"\nwritten to {OUT}")
    for f in sorted(os.listdir(OUT)):
        print("  ", os.path.join(OUT, f))


if __name__ == "__main__":
    main()
