#!/usr/bin/env python
"""An interface reward over antibody Fv designs, for the repo's search algorithms.

Nothing here is specific to one benchmark: it needs an Fv, an antigen, and a
chain assignment, which is what any antibody-antigen design task has.  The
scoring protocol follows AbsciBind (whole complex templated, model_2
multimer_v3, 3 recycles) because that is the published antibody-interface
protocol we validate against, not because the reward is tied to that dataset.

WHY THIS EXISTS, AND WHY IT IS NOT src/proteinfoundation/rewards/
-----------------------------------------------------------------
The search stack (`best-of-n`, `beam-search`, `fk-steering`, `mcts`) is
model-agnostic: it only touches `proteina.{cfg_exp,device,fm,generate,
predict_for_sampling,reward_model}`.  What it cannot do for an antibody is
produce a scorable structure, because `compute_reward_from_samples` writes a
PDB from `sample_prots["coors"]` alone -- and for us those coordinates are the
Fv ONLY.  The antigen is conditioning (`x_target`), never generated, so the
PDB the search hands a reward model is an antibody floating in vacuum.  Scoring
that measures whether the Fv folded, not whether it binds, and search steered
by it would optimise fold quality and ignore the interface.

So this reward carries the antigen out of band: it is constructed per
(target x framework x epitope) cell, holds that cell's antigen, and splices it
onto whatever Fv it is handed before scoring.  `compute_reward_from_samples`
stays untouched, which is what makes beam-search, fk-steering and mcts all
work -- they route rewards through that one function.

It lives in script_utils and not src/ deliberately.  The scoring itself is
`script_utils.iptm_score`, which is the validated implementation: it carries
the load-bearing `use_templates=True` fix (a native complex scores pLDDT 31-38
/ ipTM 0.07 without a template against 92.9 / 0.865 with) and the
`model_names` fix.  A copy under src/ would be a second implementation to keep
in step, and src/ importing script_utils would invert the layering.  Here it
imports the real thing, and subclasses `BaseRewardModel` so the search stack
accepts it either way.

WHAT IT OPTIMISES
-----------------
Antibody-aligned ipTM (`iptm_ab`) by default, because that is the quantity
iptm_score's own calibration identifies as discriminating: 0.311 untrained,
0.417 trained, 0.729 native on a held-out target, where global ipTM moved only
0.706 -> 0.762 -> 0.865.  Weights are configurable; `absci_score` (the
published AbsciBindScore combination) is the other sensible primary.

Absolute values are partly self-fulfilling under templating -- AF2 is shown
the pose and will largely reproduce it -- so these numbers support RANKING
candidates against each other, which is exactly what search needs, and do not
support a claim that any one design binds.

Cost: one AF2 multimer pass per candidate, ~15-50 s on a GPU.  Beam search with
beam_width W and n_branch B spends W*B passes per reward step, so a 4x4 beam
over 8 reward steps is 128 AF2 passes for ONE design.  Budget before running.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from proteinfoundation.rewards.base_reward import (
    GRAD_KEY,
    REWARD_KEY,
    TOTAL_REWARD_KEY,
    BaseRewardModel,
)
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb

# Default: optimise the discriminating metric alone.
DEFAULT_WEIGHTS = {"iptm_ab": 1.0}


class AntibodyInterfaceReward(BaseRewardModel):
    """AF2 interface reward for an Fv design against one fixed antigen.

    Args:
        g: the per-example geometry dict from `ab_metrics.geometry_from_cond`.
            Must carry `ag_c37` / `ag_aat` (the antigen) and `ci` (H/L chain
            indices for the Fv).  The antigen is rendered once at construction.
        weights: {metric: weight} summed into total_reward.  Metrics are
            iptm_score's columns: iptm_ab, absci_score, iptm, ptm, plddt,
            i_plddt.  plddt/i_plddt are 0-100, so weight them ~0.01 if mixed
            with the 0-1 metrics or they dominate.
        af: a prebuilt colabdesign model, to avoid reloading params per cell.
    """

    IS_FOLDING_MODEL = True
    SUPPORTS_GRAD = False
    SUPPORTS_SAVE_PDB = False

    def __init__(self, g, weights=None, af=None):
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._af = af
        self._g = g
        self._tmp = tempfile.mkdtemp(prefix="ab_reward_")
        self._n_calls = 0

        ag_c37 = np.asarray(g.get("ag_c37", ()))
        if not len(ag_c37):
            raise ValueError(
                "AntibodyInterfaceReward needs an antigen: g['ag_c37'] is empty. "
                "Without it the reward would score the Fv in isolation."
            )
        # Render the antigen once; every score() reuses these ATOM lines.
        ag_pdb = os.path.join(self._tmp, "antigen.pdb")
        write_prot_to_pdb(
            prot_pos=ag_c37.astype(float),
            aatype=np.asarray(g["ag_aat"]),
            file_path=ag_pdb,
            chain_index=np.zeros(len(ag_c37), dtype=int),   # 0 -> chain A
            overwrite=True,
            no_indexing=True,
        )
        with open(ag_pdb) as fh:
            self._ag_lines = [l for l in fh if l.startswith(("ATOM", "HETATM"))]
        if not self._ag_lines:
            raise ValueError("antigen rendered to zero ATOM records")

    # ------------------------------------------------------------------
    def _af_model(self):
        """Build the AF2 model on first use, then reuse it.

        Deferred because constructing it loads multimer params, and a driver
        that fails earlier (bad conditioning, empty hotspot) should not pay
        that cost first.
        """
        if self._af is None:
            from script_utils.iptm_score import AF2_DIR, MODELS
            from colabdesign.af import mk_af_model

            self._af = mk_af_model(
                protocol="fixbb", use_multimer=True, debug=True,
                use_templates=True, use_bfloat16=False,
                model_names=MODELS, data_dir=AF2_DIR,
            )
        return self._af

    def _complex_pdb(self, fv_pdb_path):
        """Fv ATOM records + the stored antigen, as one complex PDB.

        A text splice rather than a coordinate round-trip: the Fv file was
        just written from the same atom37 tensor the search produced, so
        re-parsing it to numbers and back could only lose precision or
        silently reorder atoms.  Atom serials are renumbered because two
        independently-written blocks both start at 1, and a duplicate serial
        is the kind of thing a strict parser rejects.
        """
        with open(fv_pdb_path) as fh:
            fv = [l for l in fh if l.startswith(("ATOM", "HETATM"))]
        if not fv:
            raise ValueError(f"no ATOM records in {fv_pdb_path}")
        fv = self._assign_fv_chains(fv)

        out = os.path.join(self._tmp, f"cand_{self._n_calls}_complex.pdb")
        self._n_calls += 1
        with open(out, "w") as fh:
            serial = 1
            for line in fv + ["TER\n"] + self._ag_lines:
                if line.startswith("TER"):
                    fh.write(line)
                    continue
                fh.write(f"{line[:6]}{serial:>5}{line[11:]}")
                serial += 1
            fh.write("END\n")
        return out

    def _assign_fv_chains(self, fv_lines):
        """Stamp H/L onto the Fv records from g["ci"], ignoring the writer.

        The search's lookahead samples carry only coors/residue_type/mask, so
        `compute_reward_from_samples` has no chain_index to pass and writes the
        whole Fv as one chain.  AF2 would then see a single 250-residue chain
        instead of a VH/VL pair, and ipTM -- an INTERCHAIN quantity -- would be
        measured across the wrong partition, or be undefined.

        We do not need the writer to cooperate: the Fv residue order is the one
        g["ci"] was built against, so the k-th residue's chain is g["ci"][k].
        Residues are counted by change in the resSeq field (cols 23-26) rather
        than by atom count, which would assume every residue has 37 atoms.
        """
        from proteinfoundation.utils.pdb_utils import PDB_CHAIN_IDS

        ci = np.asarray(self._g["ci"])
        out, k, prev = [], -1, None
        for line in fv_lines:
            res = line[22:27]
            if res != prev:
                k += 1
                prev = res
            if k >= len(ci):
                raise ValueError(
                    f"Fv PDB has more residues than g['ci'] ({k + 1} > {len(ci)}); "
                    "the candidate was cropped differently from the conditioning"
                )
            out.append(f"{line[:21]}{PDB_CHAIN_IDS[ci[k]]:>1}{line[22:]}")
        if k + 1 != len(ci):
            raise ValueError(
                f"Fv PDB has {k + 1} residues, g['ci'] expects {len(ci)}"
            )
        return out

    # ------------------------------------------------------------------
    def score(self, pdb_path: str, requires_grad: bool = False, **kwargs):
        """Score one candidate Fv.  `pdb_path` is the Fv-only PDB the search wrote."""
        self._check_capabilities(requires_grad=requires_grad)
        from script_utils.iptm_score import AB_CHAINS, chains_of, score_one

        cplx = self._complex_pdb(pdb_path)
        ch = chains_of(cplx)
        if not any(c in ch for c in AB_CHAINS):
            raise ValueError(
                f"no antibody chain {AB_CHAINS} in {cplx} (found {ch}) after "
                "chain assignment -- check g['ci'] against PDB_CHAIN_IDS"
            )
        m = score_one(self._af_model(), cplx, ch)

        reward = {k: float(m[k]) for k in self.weights if k in m}
        missing = set(self.weights) - set(reward)
        if missing:
            raise ValueError(
                f"reward weights name metrics the scorer does not return: "
                f"{sorted(missing)}; available: {sorted(m)}"
            )
        total = sum(self.weights[k] * v for k, v in reward.items())
        # Keep the unweighted diagnostics too -- when a beam collapses it
        # matters whether ipTM moved or only pLDDT did.
        reward.update({f"diag_{k}": float(v) for k, v in m.items()
                       if isinstance(v, (int, float)) and k not in reward})
        out = {
            REWARD_KEY: reward,
            GRAD_KEY: {},
            TOTAL_REWARD_KEY: torch.tensor(float(total), dtype=torch.float32),
        }
        self._validate_score_output(out)
        return out


class StubReward(AntibodyInterfaceReward):
    """AntibodyInterfaceReward with the folding model removed, for plumbing tests.

    Exercises every step the real reward does -- Fv chain assignment from
    g["ci"], antigen splice, complex PDB written and re-parsed -- and then
    returns a cheap deterministic number instead of calling AF2.  That makes
    the expensive path testable without a GPU or 30 s per candidate, and a
    failure here is a real failure in the parts that actually broke during
    development.

    It is NOT a reward: the value is the negative mean distance from the Fv
    centroid to the antigen's hotspot centroid, so "better" means "closer",
    which rewards clashes.  Never use it to produce designs.
    """

    IS_FOLDING_MODEL = False
    SUPPORTS_GRAD = False
    SUPPORTS_SAVE_PDB = False

    def score(self, pdb_path: str, requires_grad: bool = False, **kwargs):
        from script_utils.iptm_score import AB_CHAINS, chains_of

        cplx = self._complex_pdb(pdb_path)
        ch = chains_of(cplx)
        if not any(c in ch for c in AB_CHAINS):
            raise ValueError(
                f"STUB: no antibody chain {AB_CHAINS} in {cplx} (found {ch})"
            )
        hs = np.asarray(self._g["hs"], dtype=bool)
        ag_ca = np.asarray(self._g["ag_ca"], dtype=float)
        ep = ag_ca[hs] if hs.any() else ag_ca
        with open(pdb_path) as fh:
            ca = np.array([
                [float(l[30:38]), float(l[38:46]), float(l[46:54])]
                for l in fh if l.startswith("ATOM") and l[12:16].strip() == "CA"
            ])
        if not len(ca):
            raise ValueError(f"STUB: no CA atoms in {pdb_path}")
        total = -float(np.linalg.norm(ca.mean(0) - ep.mean(0)))
        out = {
            REWARD_KEY: {"stub_neg_centroid_dist": total,
                         "n_chains": float(len(ch))},
            GRAD_KEY: {},
            TOTAL_REWARD_KEY: torch.tensor(total, dtype=torch.float32),
        }
        self._validate_score_output(out)
        return out
