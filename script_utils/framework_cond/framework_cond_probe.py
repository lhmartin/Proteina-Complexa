"""Does the pretrained binder model respect a PARTIAL residue-type mask?

`optional_res_type_seq_feat` supplies known residue identity per position, gated
by the batch-level flag `use_residue_type_feature` and masked per residue by
`mask_dict["residue_type"]`.  It was trained all-or-nothing (the folding /
inverse-folding auxiliary task in training_handlers.py:227-234), never with a
partial mask.  This asks whether "framework known, CDRs free" is read at all.

Conditions, all on 1n8z (trastuzumab) VH as the designed chain with HER2 as the
protein target:

  A  framework residues supplied, CDRs masked out      <- the proposed design
  B  nothing supplied (use_residue_type_feature=False) <- control
  C  a SCRAMBLED framework supplied                    <- does the prediction follow input?

Read-out: decode the predicted local_latents through the frozen AE and measure
sequence recovery against the true VH, split into framework and CDR positions.
If A >> B at framework positions, the partial mask is honoured.  If C tracks the
scrambled sequence rather than the true one, the channel is genuinely read.
"""

import os
import sys

import numpy as np
import torch

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile

from proteinfoundation.datasets.structure_data import atomarray_to_atom37
from proteinfoundation.proteina import Proteina

HERE = os.path.dirname(os.path.abspath(__file__))
PDB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ae_recon", "pdbs", "1n8z.pdb")
CKPT = "./ckpts/complexa.ckpt"
AE_CKPT = "./ckpts/complexa_ae.ckpt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Kabat-ish CDR ranges for a VH numbered sequentially from 1.  Approximate --
# this is a mechanism test, not a numbering exercise.
CDR_H = [(26, 35), (50, 65), (95, 102)]
VH_CHAIN, VH_N = "B", 120
AG_CHAIN, AG_N = "C", 200


def load_chain(chain_id, nres):
    arr = PDBFile.read(PDB).get_structure(model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    arr = arr[~arr.hetero]
    sub = arr[arr.chain_id == chain_id]
    ids = []
    for r in sub.res_id:
        if not ids or ids[-1] != r:
            ids.append(r)
    ids = ids[:nres]
    return sub[np.isin(sub.res_id, np.array(ids))]


def to_atom37(chain_id, nres, name):
    d = atomarray_to_atom37(load_chain(chain_id, nres), sample_id=name)
    rt = d.residue_type.long()
    keep = (rt >= 0) & (rt < 20) & d.coord_mask[:, 1].bool()
    return (
        d.coords[keep].float(),
        d.coord_mask[keep].bool(),
        rt[keep],
        d.residue_pdb_idx[keep].float(),
    )


def main():
    print(f"device: {DEV}\n")

    vh_coords, vh_cm, vh_rt, vh_idx = to_atom37(VH_CHAIN, VH_N, "vh")
    ag_coords, ag_cm, ag_rt, _ = to_atom37(AG_CHAIN, AG_N, "ag")
    n, n_t = vh_rt.shape[0], ag_rt.shape[0]
    print(f"designed VH n={n}   target HER2 n_target={n_t}")

    # framework / CDR split
    cdr = torch.zeros(n, dtype=torch.bool)
    for lo, hi in CDR_H:
        cdr[lo - 1 : min(hi, n)] = True
    fw = ~cdr
    print(f"framework positions {int(fw.sum())}   CDR positions {int(cdr.sum())}\n")

    model = Proteina.load_from_checkpoint(CKPT, strict=False, autoencoder_ckpt_path=AE_CKPT)
    if model.autoencoder is None or model.autoencoder.decoder is None:
        full = Proteina.load_from_checkpoint(AE_CKPT, strict=False)
        model.autoencoder = full.autoencoder
        del full
    model.eval().to(DEV)
    for p in model.parameters():
        p.requires_grad = False
    print(f"loaded {os.path.basename(CKPT)}; data modes {list(model.fm.data_modes)}\n")

    b = lambda t: t.unsqueeze(0).to(DEV)
    coords_nm = vh_coords / 10.0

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
        # protein target
        "x_target": b(ag_coords / 10.0),
        "target_mask": b(ag_cm),
        "seq_target": b(ag_rt),
        "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.ones(n_t, dtype=torch.long)),
        "target_hotspot_mask": b(torch.zeros(n_t, dtype=torch.bool)),
        "batch_size": 1,
    }

    # ground-truth clean sample: CA in nm, latents from the frozen AE
    with torch.no_grad():
        z_true = model.autoencoder.encode(base)["z_latent"]
    x_1 = {"bb_ca": base["ca_coors_nm"], "local_latents": z_true}
    mask = base["mask"]

    scrambled = vh_rt[torch.randperm(n)]

    def run(label, use_rt, rt_tensor, rt_mask, t_val):
        batch = dict(base)
        batch["residue_type"] = b(rt_tensor)
        batch["mask_dict"] = {"residue_type": b(rt_mask)}
        batch["use_residue_type_feature"] = use_rt
        batch["use_ca_coors_nm_feature"] = False

        torch.manual_seed(0)
        t = {dm: torch.full((1,), t_val, device=DEV) for dm in model.fm.data_modes}
        x_0 = model.fm.sample_noise(n=n, shape=(1,), mask=mask, device=DEV)
        x_t = model.fm.interpolate(x_0=x_0, x_1=x_1, t=t, mask=mask)
        batch.update({"x_0": x_0, "x_1": x_1, "x_t": x_t, "t": t, "mask": mask})

        with torch.no_grad():
            nn_out = model.call_nn(batch, n_recycle=0)
            pred = model.fm.nn_out_to_clean_sample_prediction(batch=batch, nn_out=nn_out)
            dec = model.autoencoder.decode(
                pred["local_latents"], pred["bb_ca"], mask
            )
        pred_rt = dec["residue_type"][0].long().cpu()

        truth = vh_rt
        rec_fw = float((pred_rt[fw] == truth[fw]).float().mean()) * 100
        rec_cdr = float((pred_rt[cdr] == truth[cdr]).float().mean()) * 100
        # how well does it track whatever was SUPPLIED
        sup_fw = float((pred_rt[fw] == rt_tensor[fw]).float().mean()) * 100
        lat = float((pred["local_latents"][0].cpu() - z_true[0].cpu()).pow(2).mean())
        print(
            f"  {label:36s} t={t_val:.2f}  recovery vs TRUE: fw {rec_fw:5.1f}%  cdr {rec_cdr:5.1f}%"
            f"   | vs SUPPLIED fw {sup_fw:5.1f}%   latent MSE {lat:.4f}"
        )
        return rec_fw, rec_cdr

    all_true = torch.ones(n, dtype=torch.bool)
    for t_val in (0.5, 0.9):
        print(f"--- t = {t_val} ---")
        run("B  nothing supplied", False, vh_rt, all_true, t_val)
        run("A  framework supplied, CDRs masked", True, vh_rt, fw, t_val)
        run("C  SCRAMBLED framework, CDRs masked", True, scrambled, fw, t_val)
        run("D  full sequence supplied (trained case)", True, vh_rt, all_true, t_val)
        print()


if __name__ == "__main__":
    main()
