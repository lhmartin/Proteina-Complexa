"""Scoring one generated Fv against its true complex.

Shared by the overfit probes and the held-out evaluation so that a number
printed by one is comparable with the same number printed by the other.  Every
metric here is computed from the generated backbone and the conditioning that
produced it, never from anything the model was not given.

The frame matters and is easy to get wrong: `CenteringTransform(center_mode:
"target")` centres `coords_nm` only, so `coords` sits in a different frame from
`x_target` and from the sampled binder.  Binder-internal metrics (cent_d,
RMSD, Rg, secondary structure) are invariant to that rigid transform, but every
antigen-relative metric is not -- measured on real complexes, `coords` gives 0
contacts at 149 A or 373 at 0.24 A where `coords_nm` gives 19-36 at 4.2-4.9 A.
Callers must pass coordinates in the `coords_nm` frame, in Angstroms.
"""

from __future__ import annotations

import os

import numpy as np

# Keys in report order.  `line` and the CSV writers iterate this, so adding a
# metric here is enough to surface it everywhere.
KEYS = ["cent_d", "hl_ct", "clash", "sheet", "helix", "rmsd_h", "rmsd_l", "rg_h", "rg_l",
        "ag_ct", "ag_cl", "ag_d", "ep_n", "ep_rec", "ep_pre", "fw"]

CONTACT_CUT = 8.0   # the cutoff a real interface is counted at
CLASH_CUT = 3.5     # closer than this is interpenetration, not packing


def kabsch(P, Q):
    """Superposed RMSD between two equal-length CA traces."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, W = np.linalg.svd(Pc.T @ Qc)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return float(np.sqrt((((Pc @ R) - Qc) ** 2).sum(1).mean()))


def rg(ca):
    """Radius of gyration: a collapsed or inflated domain shows up here."""
    return float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))


def epitope_of(agd, cut=CONTACT_CUT):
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
    face entirely, which a contact COUNT reports as a success whenever it
    happens to match -- measured on 1bj1, two of three seeds matched the real
    count to within 2 while sharing zero epitope residues.
    """
    if not true_ep:
        return float("nan"), float("nan")
    shared = len(touched & true_ep)
    return (shared / len(true_ep) * 100,
            shared / len(touched) * 100 if touched else float("nan"))


def secondary_structure(pdb_path):
    """(sheet %, helix %) read back from a written PDB, or (nan, nan).

    Read from the file rather than computed in memory because `annotate_sse`
    wants a parsed structure, and from the BINDER-ONLY file because running it
    over the complex would fold the antigen's secondary structure into the
    binder's number.
    """
    try:
        import biotite.structure as struc
        from biotite.structure.io.pdb import PDBFile

        arr = PDBFile.read(pdb_path).get_structure(model=1)
        arr = arr[struc.filter_amino_acids(arr)]
        sse = struc.annotate_sse(arr)
        if not len(sse):
            return float("nan"), float("nan")
        return float((sse == "b").mean()) * 100, float((sse == "a").mean()) * 100
    except Exception:
        return float("nan"), float("nan")


def write_structures(c37, aat, g, ex_dir, tag):
    """Write `<tag>.pdb` (binder) and, when there is an antigen, `<tag>_complex.pdb`.

    Returns the binder path, which is what the secondary-structure metrics read.
    """
    from proteinfoundation.utils.pdb_utils import write_prot_to_pdb

    os.makedirs(ex_dir, exist_ok=True)
    path = os.path.join(ex_dir, f"{tag}.pdb")
    write_prot_to_pdb(c37, path, aatype=aat, chain_index=g["ci"],
                      no_indexing=True, overwrite=True)
    if len(g.get("ag_c37", ())):
        write_prot_to_pdb(
            np.concatenate([c37, g["ag_c37"]]),
            os.path.join(ex_dir, f"{tag}_complex.pdb"),
            aatype=np.concatenate([aat, g["ag_aat"]]),
            chain_index=np.concatenate([g["ci"], np.zeros(len(g["ag_c37"]), dtype=int)]),
            no_indexing=True, overwrite=True)
    return path


def score(c37, aat, g, ex_dir=None, tag=None, is_real=False):
    """All of KEYS for one generated (or real) binder.

    `g` is the per-example geometry dict: h_idx / l_idx (binder chain indices),
    ref_h / ref_l (true CA traces), fw (framework mask), seq_true, ci (chain
    ids for the PDB), ag_c37 / ag_ca / ag_aat (the antigen as conditioning),
    and -- set here on the real pass -- `epitope`.

    `is_real` records the epitope this example is scored against.  The real
    complex must therefore be scored before any generated sample, which is how
    both callers order it.
    """
    aat = np.asarray(aat)
    pdb_path = write_structures(c37, aat, g, ex_dir, tag) if ex_dir and tag else None
    sheet, helix = secondary_structure(pdb_path) if pdb_path else (float("nan"), float("nan"))

    ca = c37[:, 1, :]
    ca_h, ca_l = ca[g["h_idx"]], ca[g["l_idx"]]
    inter = np.linalg.norm(ca_h[:, None] - ca_l[None, :], axis=-1)

    if len(g.get("ag_ca", ())):
        agd = np.linalg.norm(ca[:, None] - g["ag_ca"][None, :], axis=-1)
        ag_ct = int((agd < CONTACT_CUT).sum())
        ag_cl = int((agd < CLASH_CUT).sum())
        ag_d = float(agd.min())
        touched = epitope_of(agd)
    else:
        ag_ct = ag_cl = 0
        ag_d = float("nan")
        touched = set()
    if is_real:
        g["epitope"] = touched
    ep_rec, ep_pre = epitope_overlap(touched, g.get("epitope"))

    seq_true = np.asarray(g["seq_true"])
    fw = np.asarray(g["fw"], dtype=bool)
    fw_rec = float((aat[fw] == seq_true[fw]).mean()) * 100 if fw.any() else float("nan")

    return {
        "cent_d": float(np.linalg.norm(ca_h.mean(0) - ca_l.mean(0))),
        "hl_ct": int((inter < CONTACT_CUT).sum()),
        "clash": int((inter < CLASH_CUT).sum()),
        "sheet": sheet,
        "helix": helix,
        "rmsd_h": kabsch(ca_h, g["ref_h"]),
        "rmsd_l": kabsch(ca_l, g["ref_l"]),
        "rg_h": rg(ca_h),
        "rg_l": rg(ca_l),
        "ag_ct": ag_ct,
        "ag_cl": ag_cl,
        "ag_d": ag_d,
        "ep_n": len(touched),
        "ep_rec": ep_rec,
        "ep_pre": ep_pre,
        "fw": fw_rec,
    }


def geometry_from_cond(cond):
    """The per-example geometry `score` needs, from one conditioning batch.

    Everything is fixed up front so that the real complex, the untrained
    samples and the trained samples are scored against identical references.

    `coords_nm`, not `coords`: see the module docstring on the frame.  Returns
    None when the binder axis does not carry exactly two chains, which is a
    corrupted example rather than something to score -- cent_d and the
    per-chain RMSDs both need exactly VH and VL.
    """
    import numpy as _np

    n = int(cond["mask"].sum())
    chains = cond["chains"][0][:n].cpu().numpy()
    uniq = sorted(set(chains.tolist()))
    if len(uniq) != 2:
        return None, f"{len(uniq)} chains on the binder axis, need 2"
    h_idx = _np.where(chains == uniq[0])[0]
    l_idx = _np.where(chains == uniq[-1])[0]
    true_ca = cond["coords_nm"][0][:n, 1, :].cpu().numpy() * 10.0

    t_ok = cond["target_mask"][0][..., 1].bool().cpu().numpy()
    ag_c37 = cond["x_target"][0].cpu().numpy()[t_ok] * 10.0
    ag_aat = cond["seq_target"][0].cpu().numpy()[t_ok]
    hs = (cond["target_hotspot_mask"][0].cpu().numpy()[t_ok]
          if "target_hotspot_mask" in cond else None)

    return {
        "n": n, "h_idx": h_idx, "l_idx": l_idx,
        "fw": cond["framework_residue_mask"][0][:n].bool().cpu().numpy(),
        "seq_true": cond["residue_type"][0][:n].cpu().numpy(),
        "ref_h": true_ca[h_idx], "ref_l": true_ca[l_idx],
        "ci": _np.where(chains == uniq[0], 7, 11),  # 7 -> H, 11 -> L
        "ag_c37": ag_c37, "ag_ca": ag_c37[:, 1, :], "ag_aat": ag_aat,
        "hs": hs,
    }, None


def line(tag, m, keys=KEYS):
    return f"  {tag:24s} " + "  ".join(
        f"{k} {m[k]:6.2f}" if isinstance(m[k], float) else f"{k} {m[k]:5d}" for k in keys)


def median_of(rows, keys=KEYS):
    return {k: (float(np.nanmedian([r[k] for r in rows])) if isinstance(rows[0][k], float)
                else int(np.nanmedian([r[k] for r in rows]))) for k in keys}


# -- CDR diversity -------------------------------------------------------------

# residue_type 0..19 in the loader's space is the 20 standard amino acids in
# alphabetical order of their three-letter codes (0=ALA .. 19=VAL).
AA1 = "ARNDCQEGHILKMFPSTWYV"
CHAIN_LABEL = {0: "H", 1: "L"}
LOOP_ORDER = ["H1", "H2", "H3", "L1", "L2", "L3"]


def cdr_loops(cdr_id, framework_chain, n=None):
    """{loop name: residue indices} for the six CDRs, from the sidecar labels.

    `cdr_id` is 0 for framework and 1/2/3 for CDR1/2/3; `framework_chain` is 0
    for the heavy chain and 1 for the light.  Loops absent from an example
    (a single-domain binder has no L loops) simply do not appear.
    """
    cdr_id = np.asarray(cdr_id)
    ch = np.asarray(framework_chain)
    if n is not None:
        cdr_id, ch = cdr_id[:n], ch[:n]
    out = {}
    for c_val, c_lab in CHAIN_LABEL.items():
        for k in (1, 2, 3):
            idx = np.flatnonzero((cdr_id == k) & (ch == c_val))
            if idx.size:
                out[f"{c_lab}{k}"] = idx
    return out


def seq_to_str(aatype, idx=None):
    """One-letter sequence for the given residue indices."""
    a = np.asarray(aatype)
    if idx is not None:
        a = a[idx]
    return "".join(AA1[int(v)] if 0 <= int(v) < len(AA1) else "X" for v in a)


def mean_pairwise_identity(seqs):
    """(mean % identity over all pairs, number of unique sequences).

    Identity rather than an edit distance because the designed span is fixed
    by the framework conditioning, so every sample of a given loop has the
    same length -- which is itself a limit on what this measures, and the
    reason length diversity has to be reported as absent rather than as zero.
    """
    seqs = [s for s in seqs if s]
    if len(seqs) < 2:
        return float("nan"), len(seqs)
    tot, n = 0.0, 0
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            a, b = seqs[i], seqs[j]
            m = min(len(a), len(b))
            if m == 0:
                continue
            tot += sum(x == y for x, y in zip(a[:m], b[:m])) / m * 100
            n += 1
    return (tot / n if n else float("nan")), len(set(seqs))


def superpose(mobile, target):
    """Rotation and translation putting `mobile` onto `target` (Kabsch)."""
    mc, tc = mobile.mean(0), target.mean(0)
    V, S, W = np.linalg.svd((mobile - mc).T @ (target - tc))
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return R, tc, mc


def apply_superpose(x, R, tc, mc):
    return (x - mc) @ R + tc


def mean_pairwise_rmsd(coords):
    """Mean RMSD over all pairs of equally-shaped coordinate sets.

    Used on loop coordinates AFTER superposing each sample on its framework,
    so what it measures is how differently the loops are placed on a common
    scaffold rather than how differently the whole binder is posed.
    """
    coords = [c for c in coords if c is not None and len(c)]
    if len(coords) < 2:
        return float("nan")
    tot, n = 0.0, 0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            a, b = coords[i], coords[j]
            m = min(len(a), len(b))
            if m == 0:
                continue
            tot += float(np.sqrt(((a[:m] - b[:m]) ** 2).sum(1).mean()))
            n += 1
    return tot / n if n else float("nan")
