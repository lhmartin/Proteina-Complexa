"""The Origin-1 unsupervised benchmark: four targets, their chosen epitopes.

Transcribed from Origin-1 Figure 6 (Levine et al., AbSci, bioRxiv
10.64898/2026.01.14.699389), "List of residues selected per epitope per target
for which Origin-1 binders were confirmed".  The figure is an IMAGE in the
preprint, not text, so these were read off the rendered page -- which is
exactly why `verify_epitopes` exists and is a test rather than a comment: a
mis-transcribed residue number would silently aim the whole campaign at the
wrong patch of surface.

Their task (their §2.3.4): design CDRs against epitopes with no antibody or
protein complex in the training data ("zero-prior"), using multiple
frameworks, CDR lengths and epitope subsamples, then score the designs by
co-folding confidence.  102 design specifications per target, 1 structure and
8 sequences each.

Targets were additionally required to have <=60% sequence identity (MMseqs2)
to any protein with a protein-protein complex in the PDB.
"""

from __future__ import annotations

# pdb_id is the structure Origin-1 designed against.  `epitopes` are 1-based
# author residue numbers with the expected one-letter code, kept together so
# the identity can be checked against the structure rather than assumed.
TARGETS = {
    "COL6A3": {
        "pdb_id": "1KTH",
        "epitopes": {
            1: ["D24", "P25", "N26", "T27", "K28", "S29", "C30"],
            2: ["S47", "Q48", "K49", "E50", "C51", "E52", "K53"],
        },
    },
    "IL36RA": {
        "pdb_id": "4P0J",
        # Derived by mapping the A-552 small-molecule pocket of IL36-gamma
        # (PDB 6P9E) onto IL36RA by structural homology, to give a putative
        # FUNCTIONAL epitope -- which is why this is the target they could
        # show HEKBlue antagonism for.
        "epitopes": {
            1: ["V44", "S55", "R102", "D104", "L107", "T108", "Y146", "F147"],
        },
    },
    "AZGP1": {
        "pdb_id": "6R2U",
        # One PDB entry has AZGP1 in complex with a non-antibody protein,
        # missed during their selection because of a bioassembly error; they
        # required epitopes distinct from that solved interface.
        "epitopes": {
            1: ["I76", "F77", "Y117", "W134", "W148", "Y154", "R157"],
            2: ["K202", "K204", "C205", "W245", "V247"],
            3: ["L69", "R73", "Y161", "E165"],
        },
    },
    "CHI3L2": {
        "pdb_id": "4P8U",
        "epitopes": {
            1: ["Y104", "Y146", "A186", "Q189", "F214", "W218", "Y243"],
            2: ["Y104", "L105", "I145", "D148", "Q149", "Q189", "M190",
                "W218", "K220"],
            3: ["W36", "D39", "K74", "D75", "K76", "L105"],
        },
    },
}

# Their four clinical frameworks (their Table 2): diverse germlines, kappa
# light chains, experimental structures better than 3.5 A.  The benchmark in
# their §2.3.4 used the first three; dupilumab was added for the in vitro
# libraries.
FRAMEWORKS = {
    "trastuzumab": {"pdb_id": "1N8Z", "vh_germline": "IGHV3-66", "vl_germline": "IGKV1-39"},
    "relatlimab": {"pdb_id": "7UM3", "vh_germline": "IGHV4-34", "vl_germline": "IGKV3-11"},
    "dupilumab": {"pdb_id": "6WG8", "vh_germline": "IGHV3-23", "vl_germline": "IGKV2D-28"},
    "sotrovimab": {"pdb_id": "6WS6", "vh_germline": "IGHV1-18", "vl_germline": "IGKV3-20"},
}

BENCHMARK_FRAMEWORKS = ["trastuzumab", "relatlimab", "sotrovimab"]

# Their inference-time epitope subsampling (their §2.4.2): "the number of
# epitope feature residues was sampled uniformly between 0.45 and 0.9 times
# the number of full epitope residues, with a minimum of four", sampled
# without replacement.
SUBSAMPLE_MIN, SUBSAMPLE_MAX, SUBSAMPLE_FLOOR = 0.45, 0.90, 4

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def parse_residue(tok):
    """'D24' -> ('D', 24)."""
    return tok[0], int(tok[1:])


def structure_residues(cif_path):
    """{chain_id: {res_id: one-letter}} for the polymer residues of a mmCIF."""
    import biotite.structure as struc
    from biotite.structure.io.pdbx import CIFFile, get_structure

    arr = get_structure(CIFFile.read(cif_path), model=1)
    arr = arr[struc.filter_amino_acids(arr)]
    out = {}
    for ch, rid, rn in zip(arr.chain_id, arr.res_id, arr.res_name):
        out.setdefault(str(ch), {}).setdefault(int(rid), AA3TO1.get(str(rn), "X"))
    return out


def verify_epitopes(target, cif_path):
    """[(epitope, chain, n_matched, n_total, [mismatches])] best chain per epitope.

    Reports the BEST-matching chain rather than assuming chain A: these are
    author numberings on structures that may be multimeric or have the antigen
    in any chain, and picking the wrong one would look like a transcription
    error.
    """
    res = structure_residues(cif_path)
    rows = []
    for ep, toks in TARGETS[target]["epitopes"].items():
        want = [parse_residue(t) for t in toks]
        best = None
        for ch, m in res.items():
            miss = [f"{aa}{num}:{m.get(num, '-')}" for aa, num in want
                    if m.get(num) != aa]
            hit = len(want) - len(miss)
            if best is None or hit > best[1]:
                best = (ch, hit, miss)
        rows.append((ep, best[0], best[1], len(want), best[2]))
    return rows
