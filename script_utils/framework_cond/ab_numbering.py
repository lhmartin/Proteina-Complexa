"""IMGT numbering for antibody variable domains, and CDR/framework masks from it.

Replaces the hardcoded sequential CDR ranges used in the earlier probe scripts:

    CDR_VH = [(26, 35), (50, 65), (95, 102)]
    CDR_VL = [(24, 34), (50, 56), (89, 97)]

Those were positional guesses, and they are wrong in a way that matters.  In the
real 1a2y VH the conserved intradomain-disulfide cysteines sit at sequential
positions 22 and 95 (SG-SG 2.06 A), and the (95, 102) window swallows the second
one -- so the residue that staples the Ig fold together was being left free to
vary.  See results.txt section 12.

IMGT numbering fixes this structurally rather than by nudging the boundary: the
conserved cysteines are IMGT 23 and IMGT 104 BY DEFINITION, and IMGT CDR3 starts
at 105, so a correct IMGT framework mask can never expose either one.

Numbering comes from anarcii (OPIG's ANARCI reimplementation, pip-installable
and HMMER-free; plain ANARCI needs an hmmscan binary).  Install with:

    uv pip install --python .venv/bin/python abnumber

Scheme definitions (IMGT):
    FR1  1-26     CDR1  27-38     FR2  39-55     CDR2  56-65
    FR3  66-104   CDR3 105-117    FR4 118-128
    conserved: Cys23, Trp41, Cys104, Phe/Trp118
"""

from __future__ import annotations

import numpy as np

IMGT_CDR = {1: (27, 38), 2: (56, 65), 3: (105, 117)}
IMGT_FR = {1: (1, 26), 2: (39, 55), 3: (66, 104), 4: (118, 128)}
IMGT_CONSERVED = {23: "C", 41: "W", 104: "C"}

_MODEL = None


def _model():
    """Load the anarcii model once; it is a torch model and startup is not free."""
    global _MODEL
    if _MODEL is None:
        from anarcii import Anarcii

        _MODEL = Anarcii(seq_type="antibody", mode="accuracy", batch_size=32,
                         cpu=True, verbose=False)
    return _MODEL


def number_sequences(seqs: list[str], scheme: str = "imgt") -> list[dict | None]:
    """IMGT-number each sequence.

    Returns one record per input sequence, or None where numbering failed:
        chain_type   'H', 'K' or 'L'
        imgt         int array, len(seq); IMGT number per residue, -1 if outside
                     the numbered variable domain
        cdr          bool array, len(seq); True inside any IMGT CDR
        fw           bool array, len(seq); True inside IMGT FR1-FR4
        cdr_id       int array, len(seq); 1/2/3 inside that CDR, 0 elsewhere
        score        anarcii numbering score
    """
    m = _model()
    out = m.number(list(seqs))
    out = m.to_scheme(scheme)

    # anarcii keys records "Sequence 1", "Sequence 2", ... in input order
    recs = [out.get(f"Sequence {i + 1}") for i in range(len(seqs))]

    results: list[dict | None] = []
    for seq, rec in zip(seqs, recs):
        if rec is None or rec.get("error") or not rec.get("numbering"):
            results.append(None)
            continue

        n = len(seq)
        imgt = np.full(n, -1, dtype=int)

        # numbering is ((number, insertion_code), aa) with '-' for scheme gaps
        # that are absent from the sequence.  Non-gap entries map onto the input
        # sequence consecutively from query_start.
        pos = int(rec.get("query_start", 0))
        for (num, _ins), aa in rec["numbering"]:
            if aa == "-":
                continue
            if pos < n:
                imgt[pos] = num
            pos += 1

        cdr_id = np.zeros(n, dtype=int)
        for k, (lo, hi) in IMGT_CDR.items():
            cdr_id[(imgt >= lo) & (imgt <= hi)] = k
        cdr = cdr_id > 0
        fw = np.zeros(n, dtype=bool)
        for lo, hi in IMGT_FR.values():
            fw |= (imgt >= lo) & (imgt <= hi)

        results.append({
            "chain_type": rec.get("chain_type"),
            "imgt": imgt,
            "cdr": cdr,
            "fw": fw,
            "cdr_id": cdr_id,
            "score": rec.get("score"),
            "query_start": rec.get("query_start"),
            "query_end": rec.get("query_end"),
        })
    return results


def number_sequence(seq: str, scheme: str = "imgt") -> dict | None:
    return number_sequences([seq], scheme=scheme)[0]


def conserved_report(seq: str, rec: dict) -> dict[int, tuple[str, bool]]:
    """Check the IMGT-conserved residues actually carry their expected identity."""
    out = {}
    for num, expect in IMGT_CONSERVED.items():
        idx = np.where(rec["imgt"] == num)[0]
        got = seq[int(idx[0])] if len(idx) else "-"
        out[num] = (got, got == expect)
    return out


def cdr_sequences(seq: str, rec: dict) -> dict[int, str]:
    return {k: "".join(np.array(list(seq))[rec["cdr_id"] == k]) for k in (1, 2, 3)}


def chain_sequence(pdb_path: str, chain_id: str, nres: int | None = None,
                   id_range: tuple[int, int] | None = None) -> str:
    """One-letter sequence of a PDB chain, matching how the probe scripts select
    residues (amino acids only, no hetero, first `nres` distinct res_ids)."""
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile

    _AA3 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
    t3to1 = dict(zip(_AA3, list("ARNDCQEGHILKMFPSTWYV")))

    arr = PDBFile.read(pdb_path).get_structure(model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    arr = arr[~arr.hetero]
    sub = arr[arr.chain_id == chain_id]
    if id_range is not None:
        lo, hi = id_range
        sub = sub[(sub.res_id >= lo) & (sub.res_id <= hi)]
    out, seen = [], set()
    for rid, rn in zip(sub.res_id, sub.res_name):
        if rid in seen:
            continue
        seen.add(rid)
        out.append(t3to1.get(rn, "X"))
    return "".join(out[:nres] if nres else out)


def imgt_masks(pdb_path: str, chains: list[tuple[str, int | None]],
               strict: bool = True):
    """IMGT framework / CDR masks for one or more variable domains of a PDB.

    `chains` is [(chain_id, nres), ...] in the order they are concatenated into
    the designed span.  Returns (fw, cdr, cdr_id, per_chain_records) with the
    three masks as numpy bool/int arrays over the concatenated span, so they drop
    straight into the probe scripts in place of the hardcoded ranges.

    With strict=True a numbering failure, or any IMGT-conserved residue whose
    identity does not match, raises -- a silent mislabel is exactly the failure
    this module exists to prevent.
    """
    seqs = [chain_sequence(pdb_path, c, n) for c, n in chains]
    recs = number_sequences(seqs)
    fws, cdrs, ids = [], [], []
    for (c, _n), seq, rec in zip(chains, seqs, recs):
        if rec is None:
            raise ValueError(f"IMGT numbering failed for chain {c}")
        if strict:
            bad = {k: v for k, v in conserved_report(seq, rec).items() if not v[1]}
            if bad:
                raise ValueError(
                    f"chain {c}: IMGT-conserved residue mismatch {bad}; "
                    f"numbering is not trustworthy for masking")
        fws.append(rec["fw"])
        cdrs.append(rec["cdr"])
        ids.append(rec["cdr_id"])
    return (np.concatenate(fws), np.concatenate(cdrs),
            np.concatenate(ids), recs)
