"""Co-folding confidence scores for designed complexes -- our AbsciBind analogue.

Origin-1's design-selection metric is not a structural RMSD but a co-folding
confidence: fold the designed complex's SEQUENCE with AlphaFold-Multimer and
read the interface pTM.  They report (their §2.3.3, Supp Table 6):

    AbsciBind ipTM Score      AFM v2.3 ipTM over all antibody and antigen
                              chains and interfaces.
    Antibody-Aligned ipTM     "a custom asymmetric ipTM score that merges all
                              antibody chains and all antigen chains so that
                              only antibody-antigen interactions are
                              considered."
    AbsciBind Score           the mean of those two.  Their reported values:
                              AbsciGen 0.422 +/- 0.116 with 28.37% of designs
                              at >= 0.5; RFantibody 0.270 +/- 0.112 with 1.49%.

This computes all three.  The two ipTMs come from ONE fold: ipTM is a function
of the predicted-aligned-error logits and an asym_id grouping, so collapsing
H+L into a single asym_id changes the SCORE and not the structure.  Folding
twice with different asym_ids would change the relative position encoding and
therefore the prediction, which would be a different number for a different
reason.

They settled on model_2_multimer_v3 alone after finding it matched the full
five-model ensemble's binder/non-binder AUROC at ~20% of the runtime, so that
is the default here.

Two honest limitations, because they bound what our number can be compared to:

  * AbsciBind derives from AF_Unmasked and supplies the design as a template.
    This runs colabdesign single-sequence with no template and no MSA.  That
    makes our ipTM systematically LOWER than theirs for the same complex, so
    our absolute values are not quotable against their 0.422 -- the valid
    comparison is trained-vs-untrained, or ours-vs-a-baseline, scored
    identically.
  * ipTM measures AlphaFold's confidence, not truth.  Origin-1 is explicit
    that AbsciGen "was developed without the explicit goal of maximizing
    AbsciBind Score"; the same caution applies to reading ours.

    IP_DEVICE=cpu IP_N=1 .venv/bin/python script_utils/iptm_score.py
    IP_DIR=script_utils/framework_cond/out/eval_test_step20k \
        .venv/bin/python script_utils/iptm_score.py

Knobs: IP_DIR (a directory searched for *_complex.pdb), IP_PDBS (explicit
comma-separated paths, overrides IP_DIR), IP_N (first N), IP_MODELS, IP_RECYCLES
(1), IP_DEVICE (cuda if available), IP_AF2_DIR, IP_OUT, IP_AB_CHAINS (H,L).
"""

from __future__ import annotations

import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEVICE = os.environ.get("IP_DEVICE", "")
# Must be set before jax is imported anywhere, which colabdesign does on import.
if DEVICE == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

AF2_DIR = os.environ.get("IP_AF2_DIR", os.path.join(ROOT, "community_models", "ckpts", "AF2"))
MODELS = [m for m in os.environ.get("IP_MODELS", "model_2_multimer_v3").split(",") if m]
RECYCLES = int(os.environ.get("IP_RECYCLES", "1"))
LIMIT = int(os.environ.get("IP_N", "0"))
AB_CHAINS = [c.strip() for c in os.environ.get("IP_AB_CHAINS", "H,L").split(",") if c.strip()]
PDB_DIR = os.environ.get("IP_DIR", "")
PDBS = [p for p in os.environ.get("IP_PDBS", "").split(",") if p]
OUT = os.environ.get("IP_OUT", "")


def chains_of(pdb_path):
    """Chain ids in file order, which is the order colabdesign will use."""
    seen = []
    with open(pdb_path) as fh:
        for ln in fh:
            if ln.startswith(("ATOM", "HETATM")):
                c = ln[21]
                if c not in seen:
                    seen.append(c)
    return seen


def iptm_from_outputs(outputs, asym_id, residue_weights=None):
    """ipTM for an arbitrary asym_id grouping, from one prediction's PAE head.

    This is the whole trick behind the antibody-aligned variant: `asym_id`
    enters `predicted_tm_score` only to decide which residue PAIRS count as
    interface, so a regrouping is a rescoring and not a refold.
    """
    from colabdesign.af.alphafold.common import confidence

    pae = outputs["predicted_aligned_error"]
    return float(confidence.predicted_tm_score(
        logits=np.asarray(pae["logits"]),
        breaks=np.asarray(pae["breaks"]),
        residue_weights=(np.ones(np.asarray(pae["logits"]).shape[0])
                         if residue_weights is None else np.asarray(residue_weights)),
        asym_id=np.asarray(asym_id),
        use_jnp=False))


def collapse_asym(asym_id, chain_ids, ab_chains):
    """asym_id with every antibody chain merged to 1 and everything else to 2.

    Returns None when the complex has no antibody chain or no antigen chain, in
    which case the antibody-aligned score is undefined rather than zero.
    """
    asym_id = np.asarray(asym_id)
    uniq = sorted(set(asym_id.tolist()))
    if len(uniq) != len(chain_ids):
        return None
    lookup = {u: chain_ids[k] for k, u in enumerate(uniq)}
    is_ab = np.array([lookup[int(a)] in ab_chains for a in asym_id])
    if is_ab.all() or not is_ab.any():
        return None
    return np.where(is_ab, 1, 2)


def score_one(af, pdb_path, chain_ids):
    """{ptm, iptm, iptm_ab, absci_score, plddt, i_plddt} for one complex."""
    af.prep_inputs(pdb_filename=pdb_path, chain=",".join(chain_ids))
    aux = af.predict(models=MODELS, num_recycles=RECYCLES,
                     return_aux=True, verbose=False)
    outputs = aux["debug"]["outputs"]
    inputs = aux["debug"]["inputs"]
    asym_id = np.asarray(inputs["asym_id"])
    plddt = np.asarray(aux["plddt"])

    iptm = iptm_from_outputs(outputs, asym_id)
    coll = collapse_asym(asym_id, chain_ids, AB_CHAINS)
    iptm_ab = iptm_from_outputs(outputs, coll) if coll is not None else float("nan")
    absci = float(np.mean([iptm, iptm_ab])) if iptm_ab == iptm_ab else float("nan")

    # Interface pLDDT over the antibody residues, which is where a design can
    # be confidently folded and still badly placed.
    i_pl = float(plddt[coll == 1].mean() * 100) if coll is not None else float("nan")
    return {"ptm": float(aux["ptm"]), "iptm": iptm, "iptm_ab": iptm_ab,
            "absci_score": absci, "plddt": float(plddt.mean() * 100),
            "i_plddt": i_pl, "n_res": int(len(asym_id)),
            "chains": "".join(chain_ids)}


def main():
    paths = PDBS
    if not paths:
        if not PDB_DIR:
            print("set IP_DIR (a directory of *_complex.pdb) or IP_PDBS")
            return 2
        paths = sorted(glob.glob(os.path.join(PDB_DIR, "**", "*_complex.pdb"),
                                 recursive=True))
    paths = [p for p in paths if os.path.exists(p)]
    if LIMIT:
        paths = paths[:LIMIT]
    if not paths:
        print("no complexes found")
        return 2

    missing = [m for m in MODELS
               if not os.path.exists(os.path.join(AF2_DIR, f"params_{m}.npz"))]
    if missing:
        print(f"missing AF2 params in {AF2_DIR}: {missing}\n"
              "run `complexa download --all` (or bash env/download_startup.sh --af2)")
        return 2

    from colabdesign.af import mk_af_model

    import jax
    print(f"jax backend: {jax.default_backend()}, devices {jax.devices()}")
    print(f"models {MODELS}, {RECYCLES} recycle(s), {len(paths)} complex(es), "
          f"antibody chains {AB_CHAINS}")

    # debug=True is what exposes the raw PAE head, which the antibody-aligned
    # rescoring needs; use_multimer=True selects the AFM v2.3 config.
    af = mk_af_model(protocol="fixbb", use_multimer=True, debug=True,
                     data_dir=AF2_DIR)

    out_csv = OUT or os.path.join(PDB_DIR or ".", "iptm_scores.csv")
    rows = []
    for p in paths:
        ch = chains_of(p)
        try:
            m = score_one(af, p, ch)
        except Exception as exc:
            print(f"  {os.path.relpath(p, ROOT)}: FAILED ({type(exc).__name__}: "
                  f"{str(exc)[:120]})")
            continue
        rel = os.path.relpath(p, PDB_DIR or ROOT)
        m["pdb"] = rel
        rows.append(m)
        print(f"  {rel:58s} ptm {m['ptm']:.3f}  ipTM {m['iptm']:.3f}  "
              f"ipTM_ab {m['iptm_ab']:.3f}  AbsciBindScore {m['absci_score']:.3f}  "
              f"pLDDT {m['plddt']:.1f}  i_pLDDT {m['i_plddt']:.1f}")

    if not rows:
        print("nothing scored")
        return 1

    cols = ["pdb", "chains", "n_res", "ptm", "iptm", "iptm_ab", "absci_score",
            "plddt", "i_plddt"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})

    sc = [r["absci_score"] for r in rows if r["absci_score"] == r["absci_score"]]
    if sc:
        ge = sum(1 for v in sc if v >= 0.5)
        print(f"\nAbsciBind Score over {len(sc)} complexes: "
              f"mean {np.mean(sc):.3f} +/- {np.std(sc):.3f}, "
              f"{ge}/{len(sc)} ({ge / len(sc) * 100:.2f}%) at >= 0.5")
        print("  Origin-1, same statistic: AbsciGen 0.422 +/- 0.116 / 28.37%; "
              "RFantibody 0.270 +/- 0.112 / 1.49%.")
        print("  Not directly comparable: theirs is templated AF_Unmasked, this is "
              "single-sequence.\n  Use it to compare OUR arms to each other.")
    print(f"\n{out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
