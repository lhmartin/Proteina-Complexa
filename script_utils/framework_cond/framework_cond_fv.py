"""Generate a PAIRED VH + VL Fv against an antigen, framework-sequence conditioned.

Run from the repository root:
    .venv/bin/python script_utils/framework_cond/framework_cond_fv.py

Two designed chains (1n8z VH 120 res + VL 107 res) with HER2 as the protein
target.  Nothing is trained; the only antibody information supplied is framework
residue IDENTITY at the designed positions, via optional_res_type_seq_feat +
mask_dict["residue_type"] + use_residue_type_feature.  No coordinates for the
Fv, so the pose is not given.

The multi-chain blockers recorded in the plan (gen_dataset.py:592 assigning one
chain id, CroppingTransform2 selecting a single binder chain) live in the data
pipeline and the PDB writer, not in the network.  Building the batch directly
avoids both: `chains` is set per chain here, and `residue_pdb_idx` carries a
per-chain offset larger than the +/-63 saturation of seq_sep_dim=127 so the
first VL residue does not read as sequentially adjacent to the last VH residue.

Conditions:
  A  VH+VL framework supplied, all six CDRs free
  B  nothing supplied (plain two-chain generation)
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

# Antigen choice matters more than it looks.  HER2 domain IV (1n8z) is a
# disulfide-stapled cysteine-rich module: Rg 20.97 A against 13.48 A for a
# globular 118-mer (1.56x) and 15.3% cysteine against ~1.5% typical.  It is an
# extended strap, not a compact domain, and off-distribution for a model trained
# on PDB protein-protein interfaces.  1a2y's lysozyme is the opposite: 129
# residues, Rg 1.00x globular, no gaps, complete, and the canonical
# antibody-antigen model system.  Prefer it.
COMPLEXES = {
    # name: (pdb, VH chain/len, VL chain/len, AG chain, AG residue range or None)
    "1a2y": ("1a2y.pdb", ("B", 116), ("A", 107), "C", None),       # anti-lysozyme + HEL
    "1n8z": ("1n8z.pdb", ("B", 120), ("A", 107), "C", (480, 607)),  # trastuzumab + HER2 dIV
}
COMPLEX = os.environ.get("FW_COMPLEX", "1a2y")

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"paired_fv_{COMPLEX}")
IDX_OFFSET = 500       # per-chain residue index offset, must exceed 63
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0  # A, antigen residue to Fv

# Approximate Kabat CDRs, numbered sequentially from 1 within each chain.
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
    keep = (rt >= 0) & (rt < 20) & d.coord_mask[:, 1].bool()
    return d.coords[keep].float(), d.coord_mask[keep].bool(), rt[keep]


def cdr_mask(n, ranges):
    m = torch.zeros(n, dtype=torch.bool)
    for lo, hi in ranges:
        m[lo - 1 : min(hi, n)] = True
    return m


def sse_of(coords_a, aatype, chain_index, path):
    write_prot_to_pdb(coords_a, path, aatype=aatype, chain_index=chain_index,
                      no_indexing=True, overwrite=True)
    arr = PDBFile.read(path).get_structure(model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    try:
        sse = struc.annotate_sse(arr)
        if len(sse) == 0:
            return float("nan"), float("nan")
        return float((sse == "a").mean()), float((sse == "b").mean())
    except Exception as e:
        print(f"      [sse failed: {type(e).__name__}: {e}]")
        return float("nan"), float("nan")


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)

    n_h, n_l = vh_rt.shape[0], vl_rt.shape[0]
    n = n_h + n_l

    # contiguous domain IV; hotspots are its residues genuinely contacting the Fv
    fv_ca = torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)
    dmin = torch.cdist(ag_c[:, 1, :], fv_ca).min(dim=1).values
    n_t = ag_rt.shape[0]
    hotspot = dmin < HOTSPOT_CUTOFF

    fw = ~torch.cat([cdr_mask(n_h, CDR_VH), cdr_mask(n_l, CDR_VL)])
    seq_true = torch.cat([vh_rt, vl_rt])
    chains = torch.cat([torch.zeros(n_h, dtype=torch.long), torch.ones(n_l, dtype=torch.long)])
    idx = torch.cat([torch.arange(1, n_h + 1), torch.arange(1, n_l + 1) + IDX_OFFSET]).float()

    # target-centred frame (center_mode: "target")
    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_c / 10.0 - com[:, None, :]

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
        "nsamples": 1,
        "nres": n,
        "batch_size": 1,
    }

    ag_out = (ag_nm * ag_cm[..., None]).numpy() * 10.0
    print(f"designed VH={n_h} VL={n_l} total={n}   framework={int(fw.sum())} cdr={int((~fw).sum())}")
    ag_ca = ag_c[:, 1, :]
    ag_rg = float(torch.sqrt(((ag_ca - ag_ca.mean(0)) ** 2).sum(1).mean()))
    rng = f"res {AG_RANGE[0]}-{AG_RANGE[1]}" if AG_RANGE else "whole chain"
    print(f"complex {COMPLEX}: target chain {AG_CHAIN} {rng}, n={n_t}, "
          f"Rg={ag_rg:.2f} A ({ag_rg / (2.2 * n_t ** 0.38):.2f}x globular), "
          f"hotspots={int(hotspot.sum())} within {HOTSPOT_CUTOFF} A")
    print("output chains: H = VH, L = VL, C = antigen")
    print(f"index offset for VL = {IDX_OFFSET} (seq_sep saturates at +/-63)")
    print("  reference: real 1n8z Fv measured below\n")

    # PDB_CHAIN_IDS is "ABCDEFGHIJ...", so 7 -> H, 11 -> L, 2 -> C.  Named this way
    # so the output chain letters do not invert against the input file, where
    # 1n8z chain A is the LIGHT chain and chain B is the heavy one.
    CH_H, CH_L, CH_AG = 7, 11, 2

    def report(tag, coords_a, aatype):
        ci = np.where(chains.numpy() == 0, CH_H, CH_L)
        path = os.path.join(OUT, f"fv_{tag}.pdb")
        helix, sheet = sse_of(coords_a, aatype.numpy(), ci, path)
        ca = torch.tensor(coords_a[:, 1, :])
        rg = float(torch.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
        d = torch.cdist(ca, ca)
        hl = int((d[:n_h, n_h:] < 8.0).sum())          # VH-VL interface
        agd = torch.cdist(ca, torch.tensor(ag_out[:, 1, :]))
        ag_ct = int((agd < 8.0).sum())
        ag_hs = int((agd[:, hotspot.numpy()] < 8.0).sum())
        within = torch.norm(ca[1:] - ca[:-1], dim=-1)
        intra = within[torch.tensor([chains[i] == chains[i + 1] for i in range(n - 1)])]
        fwm = float((aatype[fw] == seq_true[fw]).float().mean()) * 100
        print(f"  {tag:16s} helix {helix*100:5.1f}% sheet {sheet*100:5.1f}%  fw-match {fwm:5.1f}%"
              f"  Rg {rg:5.2f} A  VH-VL contacts {hl:4d}  ->AG {ag_ct:4d} (hotspot {ag_hs:3d})"
              f"  CA-CA med {float(intra.median()):4.2f} breaks {int((intra>4.5).sum())}")
        # also write designed + antigen together for interface inspection
        allc = np.concatenate([coords_a, ag_out], 0)
        alla = np.concatenate([aatype.numpy(), ag_rt.numpy()])
        allci = np.concatenate([ci, np.full(n_t, CH_AG)])
        write_prot_to_pdb(allc, os.path.join(OUT, f"fv_{tag}_withAG.pdb"),
                          aatype=alla, chain_index=allci, no_indexing=True, overwrite=True)

    # reference: the real Fv in the same frame
    true_c = torch.cat([vh_c, vl_c], 0) / 10.0 - com[:, None, :]
    true_cm = torch.cat([vh_cm, vl_cm], 0)
    report("TRUE", (true_c * true_cm[..., None]).numpy() * 10.0, seq_true)

    def run(tag, use_rt):
        batch = dict(base)
        batch["residue_type"] = b(seq_true)
        batch["mask_dict"] = {"residue_type": b(fw)}
        batch["use_residue_type_feature"] = use_rt
        batch["use_ca_coors_nm_feature"] = False
        torch.manual_seed(0)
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
        report(tag, prots["coors"][0].detach().cpu().numpy(),
               prots["residue_type"][0].long().cpu())

    run("B_none", False)
    run("A_framework", True)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
