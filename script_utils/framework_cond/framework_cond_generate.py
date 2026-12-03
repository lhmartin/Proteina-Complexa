"""GENERATION from pure noise with framework-sequence conditioning.

Unlike framework_seqpath_probe.py (one forward pass at fixed t, with x_t built
from the true structure), this integrates the full ODE/SDE via
ProductSpaceFlowMatcher.full_simulation -- 400 steps from t=0 to t=1, never
touching x_1.  The only antibody information supplied is:

  * framework residue IDENTITY at the designed positions, via
    optional_res_type_seq_feat + mask_dict["residue_type"] + the
    use_residue_type_feature flag.  No coordinates: the pose is NOT given.
  * the antigen, through the existing protein-target conditioner.

Conditions:
  A  framework sequence supplied, CDR positions free
  B  nothing supplied (plain binder generation, the shipped behaviour)

Untrained for this task, so the expectation is failure -- the point is the
character of the failure, and whether A differs from B at all.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "single_chain_gen")
PDB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ae_recon", "pdbs", "1n8z.pdb")
CKPT = "./ckpts/complexa.ckpt"
AE_CKPT = "./ckpts/complexa_ae.ckpt"
SAMPLING_CFG = "./configs/pipeline/model_sampling.yaml"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CDR_H = [(26, 35), (50, 65), (95, 102)]
VH_CHAIN, VH_N = "B", 120
AG_CHAIN, AG_N = "C", 200
NSTEPS = 400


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


def ss_fractions(coords37, aatype, path):
    """Write a PDB and return (helix, sheet) fraction via biotite P-SEA."""
    write_prot_to_pdb(coords37, path, aatype=aatype,
                      chain_index=np.zeros(len(aatype), dtype=int),
                      no_indexing=True, overwrite=True)
    try:
        arr = PDBFile.read(path).get_structure(model=1)
        arr = arr[struc.filter_amino_acids(arr)]
        sse = struc.annotate_sse(arr)
        if len(sse) == 0:
            return float("nan"), float("nan")
        return float((sse == "a").mean()), float((sse == "b").mean())
    except Exception as e:
        print(f"      [sse failed: {type(e).__name__}: {e}]")
        return float("nan"), float("nan")


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_coords, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    ag_coords, ag_cm, ag_rt = to_atom37(AG_CHAIN, AG_N, "ag")
    n, n_t = vh_rt.shape[0], ag_rt.shape[0]

    cdr = torch.zeros(n, dtype=torch.bool)
    for lo, hi in CDR_H:
        cdr[lo - 1 : min(hi, n)] = True
    fw = ~cdr

    # target-centred frame, matching center_mode: "target"
    com = (ag_coords[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_coords / 10.0 - com[:, None, :]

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
        "x_target": b(ag_nm),
        "target_mask": b(ag_cm),
        "seq_target": b(ag_rt),
        "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.ones(n_t, dtype=torch.long)),
        "target_hotspot_mask": b(torch.zeros(n_t, dtype=torch.bool)),
        "nsamples": 1,
        "nres": n,
        "batch_size": 1,
    }

    def run(tag, use_rt):
        batch = dict(base)
        batch["residue_type"] = b(vh_rt)
        batch["mask_dict"] = {"residue_type": b(fw)}
        batch["use_residue_type_feature"] = use_rt
        batch["use_ca_coors_nm_feature"] = False

        torch.manual_seed(0)
        with torch.no_grad():
            gen = model.fm.full_simulation(
                batch=batch,
                predict_for_sampling=model.predict_for_sampling,
                nsteps=NSTEPS,
                nsamples=1,
                n=n,
                self_cond=cfg.args.self_cond,
                sampling_model_args=cfg.model,
                device=torch.device(DEV),
            )
            prots = sample_formatting(
                x=gen, extra_info={"mask": batch["mask"]},
                ret_mode="coors37_n_aatype",
                data_modes=list(model.fm.data_modes),
                autoencoder=model.autoencoder,
            )

        # format_sample_local_latents returns "coors" already in Angstrom
        c = prots["coors"][0].detach().cpu().numpy()
        aatype = prots["residue_type"][0].long().cpu()
        path = os.path.join(OUT, f"gen_{tag}.pdb")
        helix, sheet = ss_fractions(c, aatype.numpy(), path)

        match_fw = float((aatype[fw] == vh_rt[fw]).float().mean()) * 100
        ca = torch.tensor(c[:, 1, :])
        d = torch.norm(ca[1:] - ca[:-1], dim=-1)
        print(f"  {tag:14s} helix {helix*100:5.1f}%  sheet {sheet*100:5.1f}%"
              f"   supplied-fw match {match_fw:5.1f}%"
              f"   CA-CA median {float(d.median()):4.2f} A  breaks>4.5A {int((d>4.5).sum())}")
        return path

    print(f"n={n}  framework={int(fw.sum())}  cdr={int(cdr.sum())}  nsteps={NSTEPS}")
    print("  reference: bevacizumab VH measured 0.0% helix / 44.5% sheet\n")
    run("B_none", False)
    run("A_framework", True)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
