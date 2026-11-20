"""Is the CDR realism/diversity anti-correlation an artifact, or intrinsic?

Across the 45 samples pooled in results.txt section 14, pairwise CDR identity
ROSE as structural quality rose: 29.6% -> 70.8% -> 96.0%.  Two readings fit
that equally well at n=20:

  (a) ARTIFACT.  The collapsed samples look diverse because they are disordered,
      and the well-folded groups are small (n=10, n=5) and over-determined, so
      their near-identity is a small-sample accident.  Fine-tuning on real CDRs
      fixes composition and diversity comes back.

  (b) INTRINSIC.  The pretrained prior only writes native-like CDRs when it
      writes one particular native-like answer.  Then the diversity gate needs
      a mechanism -- length variation, a diversity objective, sampling
      temperature -- and no amount of training on real CDRs supplies it.

This script separates them the cheap way, before committing to a training run.
Sample the ONE configuration that is both well-folded and in-distribution --
VH alone against the antigen, IMGT framework supplied, hotspots on, which is
condition A_fw_hs of framework_cond_hotspot.py at 1.27 A superposed -- for
N_SAMPLES seeds, and ask whether pairwise CDR identity FALLS as n grows.

Reading the output:
  * identity decays toward a plateau as n grows  -> (a), sampling was undersampled
  * identity stays flat and high through n=100   -> (b), the tension is intrinsic
  * identity high ONLY in the best-quality bin   -> (b) restricted to good folds,
    which is the case that actually matters, since bad folds are not deliverable

Every CDR figure uses IMGT numbering from ab_numbering.py, not the hardcoded
sequential windows that section 12 showed to be wrong.

Run from the repository root:
    FW_N=100 .venv/bin/python script_utils/framework_cond/framework_cond_diversity.py
"""

import csv
import json
import os
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from proteinfoundation.datasets.structure_data import atomarray_to_atom37
from proteinfoundation.proteina import Proteina
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb
from proteinfoundation.utils.sample_utils import sample_formatting

from ab_numbering import imgt_masks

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
N_SAMPLES = int(os.environ.get("FW_N", "100"))
NSTEPS = 400
HOTSPOT_CUTOFF = 10.0
CH_H = 7

_pdb, (VH_CHAIN, VH_N), (VL_CHAIN, VL_N), AG_CHAIN, AG_RANGE = COMPLEXES[COMPLEX]
PDB = os.path.join(PDB_DIR, _pdb)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out",
                   f"diversity_{COMPLEX}")

AA = "ARNDCQEGHILKMFPSTWYV"
# cumulative prefixes at which identity is reported; the decay question is
# whether these fall, so they must be nested rather than independent draws
CHECKPOINTS = [5, 10, 20, 50, 100, 200]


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


def pairwise_identity(seqs):
    """Mean percent identity over all pairs, positionwise (equal lengths here)."""
    if len(seqs) < 2:
        return float("nan")
    vals = []
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            a, b = seqs[i], seqs[j]
            L = min(len(a), len(b))
            if not L:
                continue
            vals.append(sum(x == y for x, y in zip(a[:L], b[:L])) / L * 100)
    return float(np.mean(vals)) if vals else float("nan")


def composition(seqs):
    s = "".join(seqs)
    if not s:
        return float("nan"), float("nan")
    arom = sum(s.count(c) for c in "YWF") / len(s) * 100
    gsa = sum(s.count(c) for c in "GSA") / len(s) * 100
    return arom, gsa


def report(rows, label, out):
    """Identity / uniqueness / composition over a set of samples, per loop."""
    print(f"\n--- {label}  (n={len(rows)})")
    out[label] = {"n": len(rows)}
    for loop in (1, 2, 3):
        seqs = [r["cdr"][loop] for r in rows if r["cdr"].get(loop)]
        if not seqs:
            continue
        ident = pairwise_identity(seqs)
        uniq = len(set(seqs))
        arom, gsa = composition(seqs)
        print(f"  CDR-H{loop}  pairwise-id {ident:5.1f}%   unique {uniq:3d}/{len(seqs):3d}"
              f"   Y+W+F {arom:5.2f}%   G+S+A {gsa:5.2f}%")
        out[label][f"cdr{loop}"] = {"pairwise_identity": ident, "unique": uniq,
                                    "n": len(seqs), "aromatic": arom, "gsa": gsa}
    allseq = ["".join(r["cdr"][k] for k in (1, 2, 3) if r["cdr"].get(k)) for r in rows]
    allseq = [s for s in allseq if s]
    if allseq:
        ident = pairwise_identity(allseq)
        uniq = len(set(allseq))
        print(f"  ALL CDRs pairwise-id {ident:5.1f}%   unique sets {uniq:3d}/{len(allseq):3d}")
        out[label]["all"] = {"pairwise_identity": ident, "unique": uniq, "n": len(allseq)}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    vh_c, vh_cm, vh_rt = to_atom37(VH_CHAIN, VH_N, "vh")
    vl_c, vl_cm, vl_rt = to_atom37(VL_CHAIN, VL_N, "vl")
    ag_c, ag_cm, ag_rt = to_atom37(AG_CHAIN, None, "ag", id_range=AG_RANGE)
    n, n_t = len(vh_rt), len(ag_rt)

    # IMGT framework / CDR masks for the designed VH; strict=True so a numbering
    # or conserved-residue mismatch raises instead of silently mislabelling
    fw_np, cdr_np, cdr_id_np, recs = imgt_masks(PDB, [(VH_CHAIN, VH_N)])
    fw = torch.from_numpy(fw_np[:n])
    cdr_id = cdr_id_np[:n]
    real_cdr = {k: "".join(AA[int(i)] for i in vh_rt.numpy()[cdr_id == k])
                for k in (1, 2, 3)}

    com = (ag_c[:, 1, :] / 10.0).mean(0, keepdim=True)
    ag_nm = ag_c / 10.0 - com[:, None, :]
    vh_nm = vh_c / 10.0 - com[:, None, :]
    dmin = torch.cdist(ag_c[:, 1, :],
                       torch.cat([vh_c[:, 1, :], vl_c[:, 1, :]], 0)).min(dim=1).values
    hotspot = dmin < HOTSPOT_CUTOFF
    ref_h = (vh_nm[:, 1, :] * 10.0).numpy()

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
        "residue_pdb_idx": b(torch.arange(1, n + 1).float()),
        "chains": b(torch.zeros(n, dtype=torch.long)),
        "hotspot_mask": b(torch.zeros(n, dtype=torch.bool)),
        "x_target": b(ag_nm), "target_mask": b(ag_cm),
        "seq_target": b(ag_rt), "seq_target_mask": b(torch.ones(n_t, dtype=torch.bool)),
        "target_chains": b(torch.full((n_t,), 2, dtype=torch.long)),
        "target_hotspot_mask": b(hotspot),
        "nsamples": 1, "nres": n, "batch_size": 1,
    }

    print(f"complex {COMPLEX}: designed VH alone, n={n} "
          f"(IMGT framework {int(fw.sum())}, cdr {int(cdr_np[:n].sum())})")
    print(f"target: antigen n={n_t}, hotspots {int(hotspot.sum())}")
    print(f"condition: framework supplied + hotspots on (A_fw_hs), {N_SAMPLES} seeds")
    print("real VH CDRs: " + "  ".join(f"H{k} {v}" for k, v in real_cdr.items()))
    print()

    csv_path = os.path.join(OUT, "samples.csv")
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["seed", "superposed", "sheet", "helix",
                                        "fw_match", "rg", "cdr1", "cdr2", "cdr3"])
    wr.writeheader()

    rows = []
    t0 = time.time()
    for seed in range(N_SAMPLES):
        try:
            batch = dict(base)
            batch["residue_type"] = b(vh_rt)
            batch["mask_dict"] = {"residue_type": b(fw)}
            batch["use_residue_type_feature"] = True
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
                    data_modes=list(model.fm.data_modes),
                    autoencoder=model.autoencoder,
                )
            c37 = prots["coors"][0].detach().cpu().numpy()
            aat = prots["residue_type"][0].long().cpu()
            path = os.path.join(OUT, f"seed{seed:03d}.pdb")
            write_prot_to_pdb(c37, path, aatype=aat.numpy(),
                              chain_index=np.full(n, CH_H),
                              no_indexing=True, overwrite=True)
            try:
                arr = PDBFile.read(path).get_structure(model=1)
                arr = arr[struc.filter_amino_acids(arr)]
                sse = struc.annotate_sse(arr)
                helix = float((sse == "a").mean()) * 100 if len(sse) else float("nan")
                sheet = float((sse == "b").mean()) * 100 if len(sse) else float("nan")
            except Exception:
                helix = sheet = float("nan")
            ca = c37[:, 1, :]
            seq = "".join(AA[int(i)] for i in aat.numpy())
            cdr = {k: "".join(np.array(list(seq))[cdr_id == k]) for k in (1, 2, 3)}
            row = {
                "seed": seed,
                "superposed": kabsch(ca, ref_h),
                "sheet": sheet, "helix": helix,
                "fw_match": float((aat[fw] == vh_rt[fw]).float().mean()) * 100,
                "rg": float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean())),
            }
            wr.writerow({**row, "cdr1": cdr[1], "cdr2": cdr[2], "cdr3": cdr[3]})
            fh.flush()
            row["cdr"] = cdr
            rows.append(row)
            print(f"  seed {seed:3d}  superposed {row['superposed']:5.2f}  "
                  f"sheet {sheet:5.1f}  fw {row['fw_match']:5.1f}  "
                  f"H3 {cdr[3]}   [{(time.time()-t0)/60:.1f} min]")
        except Exception as e:
            print(f"  seed {seed}: FAILED {type(e).__name__}: {str(e)[:70]}")
            continue
    fh.close()

    out = {"complex": COMPLEX, "n_samples": len(rows), "real_cdr": real_cdr}

    print("\n" + "=" * 70)
    print("DOES IDENTITY FALL AS n GROWS?  (cumulative prefixes, same seeds)")
    for c in CHECKPOINTS:
        if c > len(rows):
            continue
        report(rows[:c], f"first_{c}", out)

    print("\n" + "=" * 70)
    print("BY STRUCTURAL QUALITY (superposed RMSD to the real VH)")
    ok = [r for r in rows if not np.isnan(r["superposed"])]
    ok.sort(key=lambda r: r["superposed"])
    if len(ok) >= 4:
        q = max(1, len(ok) // 4)
        report(ok[:q], "best_quartile", out)
        report(ok[-q:], "worst_quartile", out)
        for thr in (2.0, 5.0, 10.0):
            sel = [r for r in ok if r["superposed"] < thr]
            if len(sel) >= 2:
                report(sel, f"superposed_under_{thr:g}A", out)

    print("\n" + "=" * 70)
    print("REAL REFERENCE: " + "  ".join(f"H{k} {v}" for k, v in real_cdr.items()))
    arom, gsa = composition(list(real_cdr.values()))
    print(f"real VH CDR composition: Y+W+F {arom:.2f}%   G+S+A {gsa:.2f}%")
    out["real_composition"] = {"aromatic": arom, "gsa": gsa}

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\ncsv:  {csv_path}")
    print(f"json: {os.path.join(OUT, 'summary.json')}")
    print(f"pdbs: {OUT}")


if __name__ == "__main__":
    main()
