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
        # The whole native CA trace in binder order, for the per-loop and
        # framework RMSDs that index by residue rather than by chain.
        "ref_ca": true_ca,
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


# -- Origin-1 comparable metrics ------------------------------------------------
#
# Origin-1 (Levine et al., AbSci, bioRxiv 10.64898/2026.01.14.699389) reports a
# small, specific set of numbers, and matching them exactly is what makes our
# results quotable beside theirs.  The definitions below follow their text.
# Where we deviate we say so, because a metric that shares a NAME but not a
# definition is worse than a missing one.


def levenshtein(a, b):
    """Edit distance.  CDRs are <=26 residues, so the plain DP table is fine."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def pss(a, b):
    """Origin-1's Pairwise Sequence Similarity: 1 - Lev(a,b)/max(|a|,|b|).

    Their §7.4.3.  Lower is more diverse.  This is NOT our
    `mean_pairwise_identity`, which is positional and assumes equal lengths:
    PSS tolerates length differences, which matters for anyone comparing our
    numbers to a method that varies CDR length.  We report both.
    """
    m = max(len(a), len(b))
    if m == 0:
        return float("nan")
    return 1.0 - levenshtein(a, b) / m


def mean_pairwise_pss(seqs):
    """(mean PSS over all pairs, fraction unique) -- Origin-1 Supp Table 2.

    `frac_unique` is their "Frac Unique": distinct sequences / total, NOT a
    count.  Their AbsciGen scores 0.49 structure-level / 1.00 target-level.
    """
    seqs = [s for s in seqs if s]
    if len(seqs) < 2:
        return float("nan"), (1.0 if seqs else float("nan"))
    tot, n = 0.0, 0
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            v = pss(seqs[i], seqs[j])
            if v == v:
                tot += v
                n += 1
    return (tot / n if n else float("nan")), len(set(seqs)) / len(seqs)


def cdr_recovery(aat, seq_true, loops):
    """{loop: % amino-acid recovery} -- Origin-1's HCDR3 AAR, for all six loops.

    Their supervised benchmark reports max and median HCDR3 AAR aggregated
    per target (AbsciGen 0.647 / 0.401, RFantibody 0.371 / 0.117).  Reported
    here as a percentage per loop so H3 is directly comparable and the other
    five are available.
    """
    aat, seq_true = np.asarray(aat), np.asarray(seq_true)
    return {loop: (float((aat[idx] == seq_true[idx]).mean()) * 100 if len(idx) else float("nan"))
            for loop, idx in loops.items()}


def per_loop_rmsd(gen_ca, ref_ca, loops, mode="antigen"):
    """{loop: backbone-CA RMSD} against the native loop, in Angstroms.

    mode="antigen" is Origin-1's antigen-aligned RMSD (their supervised
    benchmark's "HCDR3 RMSD ... computed after aligning on the target
    structure").  No superposition is applied: the antigen is byte-identical
    conditioning shared by the real and the generated complex, so both already
    sit in a common antigen frame and any extra alignment would DISCARD the
    pose error this metric exists to measure.

    mode="self" superposes each loop onto the native loop first, which removes
    the pose and leaves only the loop's own conformation -- the quantity their
    self-aligned table varies.
    """
    out = {}
    for loop, idx in loops.items():
        if not len(idx):
            out[loop] = float("nan")
            continue
        a, b = gen_ca[idx], ref_ca[idx]
        out[loop] = kabsch(a, b) if mode == "self" else float(
            np.sqrt(((a - b) ** 2).sum(1).mean()))
    return out


def conserved_fw_rmsd(gen_ca, ref_ca, fw_mask):
    """Antigen-aligned RMSD over the conditioned framework positions.

    Our stand-in for Origin-1's antigen-aligned conserved-residue RMSD (their
    Supp Table 6), which uses Chothia H36-39/H89-92 and L35-38/L85-88.  We have
    no Chothia numbering in the pipeline, so we use the framework mask the model
    was conditioned on instead.  It serves the same purpose -- isolating where
    the Fv was PLACED from how its loops are shaped -- over a larger, denser set
    of positions, which makes it stricter rather than looser.  Named differently
    so it is never quoted as their metric.
    """
    fw = np.asarray(fw_mask, dtype=bool)
    if fw.sum() < 3:
        return float("nan")
    return float(np.sqrt(((gen_ca[fw] - ref_ca[fw]) ** 2).sum(1).mean()))


def dockq(model_complex_pdb, native_complex_pdb, mapping="HLA:HLA",
          antigen_chain="A"):
    """DockQ for one generated complex against the native, or nan on failure.

    Returns {"DockQ", "iRMSD", "LRMSD", "fnat"}.  Origin-1 calls DockQ >= 0.23
    "acceptable" and reports the fraction of targets clearing it; their cryo-EM
    structures scored 0.83 and 0.73 against the designed models.

    `--no_align` is deliberate.  A design has the native's residue COUNT and
    numbering but different residue identities, so DockQ's default sequence
    alignment would try to align two different sequences and either fail or
    silently drop positions; position-by-position is the correct correspondence
    here and is only valid because our generated and real structures come from
    the same conditioning.
    """
    import json
    import subprocess
    import tempfile

    nan = {k: float("nan") for k in ("DockQ", "iRMSD", "LRMSD", "fnat")}
    if not (os.path.exists(model_complex_pdb) and os.path.exists(native_complex_pdb)):
        return nan
    exe = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       ".venv", "bin", "DockQ")
    if not os.path.exists(exe):
        exe = "DockQ"
    with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as fh:
        jp = fh.name
    try:
        subprocess.run([exe, model_complex_pdb, native_complex_pdb,
                        "--mapping", mapping, "--no_align",
                        "--allowed_mismatches", "9999", "--json", jp, "--short"],
                       capture_output=True, timeout=600, check=False)
        with open(jp) as fh:
            res = json.load(fh)
        best = res.get("best_result") or {}
        # Keep ONLY interfaces that involve the antigen.  A paired Fv plus an
        # antigen gives three pairs -- H-L, H-A, L-A -- and H-L is the VH-VL
        # packing INSIDE the binder, which is near-native in every sample
        # because the Fv folds well.  Taking the best pair therefore reported
        # VH-VL packing as if it were docking: on a held-out example it read
        # DockQ 0.705 while the real antibody-antigen interfaces scored 0.036
        # and 0.037 with fnat 0.000.  The earlier default mapping "HL:HL" was
        # worse still -- it excluded the antigen from the comparison entirely.
        pairs = {k: v for k, v in best.items()
                 if isinstance(v, dict) and "DockQ" in v
                 and antigen_chain in str(k)}
        if not pairs:
            return nan
        top = max(pairs.values(), key=lambda v: v.get("DockQ", -1))
        return {"DockQ": float(top.get("DockQ", float("nan"))),
                "iRMSD": float(top.get("iRMSD", float("nan"))),
                "LRMSD": float(top.get("LRMSD", float("nan"))),
                "fnat": float(top.get("fnat", float("nan")))}
    except Exception:
        return nan
    finally:
        try:
            os.unlink(jp)
        except OSError:
            pass


def aggregate_targets(per_target, keys, how="median"):
    """Origin-1's aggregation: reduce within each target, then average across.

    `per_target` maps example_id -> list of per-sample metric dicts.  Their
    Supp Table 1 is "computed for each generation, aggregated per-target using
    min, max, or median, then averaged across targets" -- which is NOT the same
    as a median over all samples pooled, and gives every target equal weight
    regardless of how many samples it contributed.  `how` is "min", "max" or
    "median"; use "min" for error-like keys and "max" for recovery-like ones,
    exactly as they do.
    """
    red = {"min": np.nanmin, "max": np.nanmax, "median": np.nanmedian}[how]
    out = {}
    for k in keys:
        per = []
        for rows in per_target.values():
            vals = [r[k] for r in rows if r.get(k) is not None]
            vals = [float(v) for v in vals if isinstance(v, (int, float))]
            vals = [v for v in vals if v == v]
            if vals:
                per.append(float(red(vals)))
        out[k] = float(np.mean(per)) if per else float("nan")
    return out


def success_fraction(per_target, key, threshold, how="max", above=True):
    """Origin-1's "DockQ Success": fraction of TARGETS whose aggregate clears a bar.

    Their 95.5% / 77.3% is over targets, not samples, with DockQ > 0.23 on the
    per-target maximum.  A fraction over samples answers a different question
    and is the easier number to report by accident.
    """
    red = {"min": np.nanmin, "max": np.nanmax, "median": np.nanmedian}[how]
    hits, tot = 0, 0
    for rows in per_target.values():
        vals = [float(r[key]) for r in rows
                if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
        if not vals:
            continue
        tot += 1
        v = float(red(vals))
        hits += int(v > threshold if above else v < threshold)
    return (hits / tot * 100 if tot else float("nan")), hits, tot


def comparable_group_key(loops, n_fw):
    """Origin-1's structural-diversity grouping key (their §7.4.4).

    "groups of comparable design configurations that share the same antigen
    target, CDR lengths, and framework lengths" -- the target is the dict key,
    so this returns the rest.  Grouping matters: pooling designs with different
    loop lengths inflates pairwise RMSD with a length effect that is not
    conformational diversity.
    """
    return tuple(sorted((loop, int(len(idx))) for loop, idx in loops.items())) + (int(n_fw),)


def loops_from_cond(cond, n):
    """{loop: binder-axis indices} for the six CDRs, from one conditioning batch.

    `framework_chain_full`, not `framework_chain`: the latter lives on the
    COMPACTED framework axis (160 of 227 residues for a paired Fv) while
    cdr_id is per binder residue, and pairing them silently compares two
    different axes.  Returns {} when the sidecar labels are absent.
    """
    if "framework_cdr_id" not in cond or "framework_chain_full" not in cond:
        return {}
    return cdr_loops(cond["framework_cdr_id"][0].cpu().numpy(),
                     cond["framework_chain_full"][0].cpu().numpy(), n=n)


# Origin-1-comparable keys, reported beside KEYS rather than merged into it so
# that a summary.csv written before this existed stays readable.
ORIGIN1_KEYS = ["dockq", "irmsd", "lrmsd", "fnat",
                "h3_rmsd_ag", "h3_rmsd_self", "fw_rmsd_ag", "aar_h3", "aar_mean"]


def origin1_metrics(c37, g, aat, loops, ex_dir=None, tag=None, native_tag="real"):
    """The Origin-1-comparable block for one sample.

    DockQ needs files, so it is computed only when `ex_dir`/`tag` were given
    and the matching `<native_tag>_complex.pdb` exists -- i.e. only when the
    caller wrote structures.  Everything else is computed in memory.
    """
    out = {k: float("nan") for k in ORIGIN1_KEYS}
    ca = c37[:, 1, :]
    ref_ca = g.get("ref_ca")

    if ex_dir and tag:
        mdl = os.path.join(ex_dir, f"{tag}_complex.pdb")
        nat = os.path.join(ex_dir, f"{native_tag}_complex.pdb")
        if os.path.exists(mdl) and os.path.exists(nat):
            d = dockq(mdl, nat)
            out.update({"dockq": d["DockQ"], "irmsd": d["iRMSD"],
                        "lrmsd": d["LRMSD"], "fnat": d["fnat"]})

    if ref_ca is not None and loops:
        ag = per_loop_rmsd(ca, ref_ca, loops, mode="antigen")
        sf = per_loop_rmsd(ca, ref_ca, loops, mode="self")
        out["h3_rmsd_ag"] = ag.get("H3", float("nan"))
        out["h3_rmsd_self"] = sf.get("H3", float("nan"))
        rec = cdr_recovery(aat, g["seq_true"], loops)
        out["aar_h3"] = rec.get("H3", float("nan"))
        vals = [v for v in rec.values() if v == v]
        out["aar_mean"] = float(np.mean(vals)) if vals else float("nan")
    if ref_ca is not None:
        out["fw_rmsd_ag"] = conserved_fw_rmsd(ca, ref_ca, g["fw"])
    return out


def mean_pairwise_rmsd_self_aligned(coords):
    """Origin-1's self-aligned pairwise RMSD: Kabsch each pair before measuring.

    Their §7.4.4 "optimally superimposing the target region ... onto itself
    using the Kabsch algorithm before computing RMSD.  This captures the range
    of loop conformations sampled by each method, independent of global
    orientation."  Their AbsciGen HCDR3 1.09 +/- 0.22 A, RFantibody 1.57 +/-
    0.23 A -- and for this one HIGHER is better, since it is a diversity
    measure, which is the opposite of every other RMSD we report.
    """
    coords = [c for c in coords if c is not None and len(c) >= 3]
    if len(coords) < 2:
        return float("nan")
    tot, n = 0.0, 0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            a, b = coords[i], coords[j]
            m = min(len(a), len(b))
            if m < 3:
                continue
            tot += kabsch(a[:m], b[:m])
            n += 1
    return tot / n if n else float("nan")


def origin1_table(per_method, out=print):
    """Origin-1 Supplementary Table 1, same columns and same aggregation.

    `per_method` maps a method label -> {example_id: [per-sample metric dicts]}.

    Their recipe (their §7.4.1): "Metrics are computed for each structure or
    sequence generation, aggregated per-target using min, max, or median, then
    averaged across targets.  DockQ Success reports the fraction of targets
    with aggregated DockQ > 0.23."  So the "min" column is the BEST sample per
    target for error-like metrics and the best per target for score-like ones;
    a pooled statistic over all samples is a different number and the easy one
    to print by mistake.

    Their published values, for reference when reading ours:

        method        HCDR3 RMSD      DockQ          DockQ succ    HCDR3 AAR
                      min    median   min    median  min    med    min    med
        RFantibody    6.432  13.632   0.367  0.128   77.3%  6.8%   0.371  0.117
        AbsciGen      3.256   8.166   0.509  0.235   95.5%  47.7%  0.647  0.401

    Theirs is best-of-~100-structures per target on 44 complexes, with the
    framework STRUCTURE supplied; ours is whatever was sampled, framework
    sequence only.  The columns line up, the experiments do not -- so print
    both and say which is which rather than implying a head-to-head.
    """
    hdr = (f"{'method':<22}{'HCDR3 RMSD (A)':>20}{'DockQ':>18}"
           f"{'DockQ success':>20}{'HCDR3 AAR':>18}")
    sub = (f"{'':<22}{'min':>10}{'median':>10}{'min':>9}{'median':>9}"
           f"{'min':>10}{'median':>10}{'min':>9}{'median':>9}")
    out(hdr)
    out(sub)
    out("-" * len(sub))
    for label, per_target in per_method.items():
        if not per_target:
            continue
        # error-like: best = smallest; score-like: best = largest
        best_err = aggregate_targets(per_target, ["h3_rmsd_ag"], "min")
        med_err = aggregate_targets(per_target, ["h3_rmsd_ag"], "median")
        best_dq = aggregate_targets(per_target, ["dockq"], "max")
        med_dq = aggregate_targets(per_target, ["dockq"], "median")
        best_aar = aggregate_targets(per_target, ["aar_h3"], "max")
        med_aar = aggregate_targets(per_target, ["aar_h3"], "median")
        s_best, _, _ = success_fraction(per_target, "dockq", 0.23, how="max")
        s_med, _, _ = success_fraction(per_target, "dockq", 0.23, how="median")

        def f(v, w, p=3):
            return f"{v:>{w}.{p}f}" if v == v else f"{'n/a':>{w}}"

        out(f"{label:<22}"
            + f(best_err["h3_rmsd_ag"], 10) + f(med_err["h3_rmsd_ag"], 10)
            + f(best_dq["dockq"], 9) + f(med_dq["dockq"], 9)
            + (f"{s_best:>9.1f}%" if s_best == s_best else f"{'n/a':>10}")
            + (f"{s_med:>9.1f}%" if s_med == s_med else f"{'n/a':>10}")
            # AAR as a FRACTION, as they report it, not a percentage
            + f(best_aar["aar_h3"] / 100.0, 9) + f(med_aar["aar_h3"] / 100.0, 9))
    out("")
    out("Origin-1 Supp Table 1, same columns (44 complexes, best of ~100 "
        "structures/target,")
    out("framework STRUCTURE supplied):")
    out(f"{'  RFantibody':<22}{6.432:>10.3f}{13.632:>10.3f}{0.367:>9.3f}"
        f"{0.128:>9.3f}{77.3:>9.1f}%{6.8:>9.1f}%{0.371:>9.3f}{0.117:>9.3f}")
    out(f"{'  AbsciGen':<22}{3.256:>10.3f}{8.166:>10.3f}{0.509:>9.3f}"
        f"{0.235:>9.3f}{95.5:>9.1f}%{47.7:>9.1f}%{0.647:>9.3f}{0.401:>9.3f}")
