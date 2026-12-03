"""Transforms for antibody framework conditioning.

Three pieces, in the order they run:

1. ``FrameworkSidecarTransform`` resolves the framework sidecar against the
   loaded structure and writes per-residue arrays of full length ``n``.
2. ``AntibodyCroppingTransform`` keeps the whole Fv as the binder and crops the
   antigen around it.  ``CroppingTransform2`` cannot be used directly because
   it adopts a *single* chain as the binder (``asym_id != binder_chain_id``),
   and a paired Fv's binder is two chains.
3. ``ExtractFrameworkCoordinatesTransform`` compacts the framework positions
   onto a ``[k]`` axis and registers the ``"framework"`` token group.

Running the resolve *before* the crop is deliberate: ``_crop_graph``
(``transforms.py:780``) subsets every tensor whose leading dimension equals the
residue count, so the per-residue arrays are carried through the crop for free
and the key resolution happens once, against the whole structure.

The sidecar is keyed on ``(chain_id, res_id)`` rather than position because
both survive the atom37 conversion -- ``atomarray_to_atom37`` passes
``extra_annotations=["chain_id"]`` and sets ``residue_pdb_idx`` from
``token.res_id`` -- while a positional array would be silently invalidated by
any dropped or reordered residue.  Insertion codes do *not* survive, which is
why stage 6 of the build renumbers residues sequentially.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from loguru import logger


from proteinfoundation.datasets.transforms import (
    BaseTransform,
    CroppingTransform2,
    Data,
)

# Must match FrameworkChainTypeSeqFeat: VH = 0, VL = 1.
FRAMEWORK_CHAIN_VH = 0
FRAMEWORK_CHAIN_VL = 1

FRAMEWORK_FIELDS = [
    "x_framework",
    "framework_mask",
    "seq_framework",
    "seq_framework_mask",
    "framework_chain",
]

_SIDECAR_CACHE: dict[str, dict[str, pd.DataFrame]] = {}


def _load_sidecar(path: str) -> dict[str, pd.DataFrame]:
    """Load and index the sidecar once per process.

    Dataloader workers are separate processes, so this is per worker; the
    sidecar is a few hundred thousand rows at full scale and the alternative is
    a parquet read per example.
    """
    key = str(Path(path).resolve())
    if key not in _SIDECAR_CACHE:
        df = pd.read_parquet(key)
        required = {"example_id", "chain_id", "res_id", "is_framework",
                    "cdr_id", "framework_chain", "res_name", "aa1"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"framework sidecar {key} is missing columns {missing}")
        _SIDECAR_CACHE[key] = {
            eid: g for eid, g in df.groupby("example_id", sort=False)}
        logger.info(f"loaded framework sidecar {key}: {len(df)} rows over "
                    f"{len(_SIDECAR_CACHE[key])} examples")
    return _SIDECAR_CACHE[key]


class PerExampleSeedTransform(BaseTransform):
    """Seed the RNGs from a hash of ``example_id``, for a reproducible val set.

    ``setup`` builds the val dataset with ``is_inference=True``
    (``structure_data.py:874``), but that flag is only read when building an
    atomworks pipeline (line 254); in the simple ``atom37_transforms`` mode this
    dataset uses it does nothing at all.  Val batches would therefore go through
    the same random rotation and crop as training, and val loss would move
    between epochs for reasons unrelated to the model -- intolerable on a
    twenty-complex val set.

    Placing this first in the *val* transform chain makes each example's
    randomness a deterministic function of its identity, so the val set is
    identical every epoch and comparable across runs, while training stays
    stochastic.  It is deliberately not in the train chain.
    """

    def __init__(self, salt: int = 0):
        self.salt = salt

    def __call__(self, graph: Data) -> Data:
        import hashlib
        import random as _random

        example_id = str(getattr(graph, "id", ""))
        digest = hashlib.sha256(f"{self.salt}:{example_id}".encode()).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**31 - 1)
        torch.manual_seed(seed)
        _random.seed(seed)
        return graph


class FrameworkSidecarTransform(BaseTransform):
    """Resolve the framework sidecar onto the structure, as ``[n]`` arrays.

    Writes ``framework_residue_mask``, ``framework_chain_full``,
    ``framework_cdr_id`` and ``framework_is_antibody``, all of length ``n``.

    Args:
        sidecar_path: parquet written by ``script_utils.abdata.s6_write``.
        verify_identity: compare each resolved residue's identity against the
            sidecar and raise on a mismatch.  This is the property that
            atomworks' ``get_masks`` has and a hand-rolled mask does not: a mask
            that disagrees with the structure is wrong in precisely the way
            nobody notices.
        require_match: raise if an example has no sidecar entry, or if the
            sidecar names residues that the structure does not contain.  Off
            would mean silently conditioning on nothing, which is
            indistinguishable from the scientific negative result this dataset
            exists to measure.
    """

    def __init__(
        self,
        sidecar_path: str,
        verify_identity: bool = True,
        require_match: bool = True,
        min_framework_residues: int = 1,
    ):
        self.sidecar_path = sidecar_path
        self.verify_identity = verify_identity
        self.require_match = require_match
        self.min_framework_residues = min_framework_residues

    def __call__(self, graph: Data) -> Data:
        index = _load_sidecar(self.sidecar_path)
        example_id = str(getattr(graph, "id", ""))
        rows = index.get(example_id)

        n = int(graph.coords.shape[0])
        device = graph.coords.device
        fw = torch.zeros(n, dtype=torch.bool, device=device)
        chain = torch.zeros(n, dtype=torch.long, device=device)
        cdr = torch.zeros(n, dtype=torch.long, device=device)
        is_ab = torch.zeros(n, dtype=torch.bool, device=device)

        if rows is None or rows.empty:
            if self.require_match:
                raise ValueError(
                    f"no framework sidecar rows for example_id={example_id!r}; "
                    f"sidecar={self.sidecar_path}. Conditioning on nothing "
                    "silently would be indistinguishable from the conditioning "
                    "not transferring.")
            logger.warning(f"no framework sidecar rows for {example_id}")
            graph.framework_residue_mask = fw
            graph.framework_chain_full = chain
            graph.framework_cdr_id = cdr
            graph.framework_is_antibody = is_ab
            return graph

        # (chain_id, res_id) -> token index, from what actually loaded.
        chain_ids = list(graph.chain_id)
        res_ids = graph.residue_pdb_idx.tolist()
        position = {}
        for i, (c, r) in enumerate(zip(chain_ids, res_ids)):
            position.setdefault((str(c), int(r)), i)

        unresolved: list[tuple[str, int]] = []
        mismatched: list[str] = []
        for row in rows.itertuples(index=False):
            key = (str(row.chain_id), int(row.res_id))
            i = position.get(key)
            if i is None:
                unresolved.append(key)
                continue
            if self.verify_identity:
                observed = str(graph.residues[i]).strip().upper()
                expected_3 = str(row.res_name).strip().upper()
                expected_1 = str(row.aa1).strip().upper()
                if observed not in (expected_3, expected_1):
                    mismatched.append(
                        f"{key}: structure has {observed}, sidecar says "
                        f"{expected_3}/{expected_1}")
                    continue
            is_ab[i] = True
            cdr[i] = int(row.cdr_id)
            chain[i] = int(row.framework_chain)
            if bool(row.is_framework):
                fw[i] = True

        if mismatched:
            raise ValueError(
                f"{example_id}: {len(mismatched)} framework residues disagree "
                f"with the structure, e.g. {mismatched[:3]}. The mask and the "
                "coordinates describe different residues.")

        if unresolved and self.require_match:
            raise ValueError(
                f"{example_id}: {len(unresolved)} sidecar residues absent from "
                f"the loaded structure, e.g. {unresolved[:5]}. Either the "
                "structure file and the sidecar are out of step, or a "
                "transform dropped residues before this one ran.")

        n_fw = int(fw.sum())
        if n_fw < self.min_framework_residues:
            raise ValueError(
                f"{example_id}: resolved only {n_fw} framework residues "
                f"(minimum {self.min_framework_residues}).")

        graph.framework_residue_mask = fw
        graph.framework_chain_full = chain
        graph.framework_cdr_id = cdr
        graph.framework_is_antibody = is_ab
        return graph


class ExtractFrameworkCoordinatesTransform(BaseTransform):
    """Compact the framework positions onto a ``[k]`` axis and register them.

    Mirrors ``ExtractMotifCoordinatesTransform`` in compact mode, with one
    deliberate difference: the token group is registered **unconditionally**,
    including when no framework residue survives.  ``_discover_groups``
    (``structure_data.py:482``) raises when samples in a batch disagree about
    which groups exist, so registering only on the non-empty path turns batch
    composition into a crash.  A group with zero tokens is also exempt from the
    ``pad_group_priority`` check (``_allocate_budget``, line 569), so an
    all-empty batch stays valid.

    Args:
        use_coords: emit ``x_framework`` and ``framework_mask`` as well.  The
            sequence-only arm (22 dims) is the default because supplying
            coordinates supplies a committed pose.
    """

    def __init__(self, use_coords: bool = False):
        self.use_coords = use_coords

    def __call__(self, graph: Data) -> Data:
        if not hasattr(graph, "framework_residue_mask"):
            raise ValueError(
                "framework_residue_mask not found; apply "
                "FrameworkSidecarTransform before this transform.")

        mask = graph.framework_residue_mask.bool()
        device = graph.coords.device
        k = int(mask.sum())

        if k > 0:
            graph.seq_framework = graph.residue_type[mask]              # [k]
            graph.seq_framework_mask = torch.ones(
                k, dtype=torch.bool, device=device)                     # [k]
            graph.framework_chain = graph.framework_chain_full[mask]    # [k]
        else:
            graph.seq_framework = torch.zeros(
                0, dtype=graph.residue_type.dtype, device=device)
            graph.seq_framework_mask = torch.zeros(0, dtype=torch.bool, device=device)
            graph.framework_chain = torch.zeros(0, dtype=torch.long, device=device)

        if self.use_coords:
            coords = getattr(graph, "coords_nm", None)
            if coords is None:
                raise ValueError(
                    "use_coords=True needs coords_nm; apply "
                    "CoordsToNanometers before this transform.")
            graph.x_framework = (coords[mask] if k > 0
                                 else torch.zeros(0, 37, 3, device=device))
            graph.framework_mask = (graph.coord_mask.bool()[mask] if k > 0
                                    else torch.zeros(0, 37, dtype=torch.bool,
                                                     device=device))
            fields = FRAMEWORK_FIELDS
        else:
            fields = ["seq_framework", "seq_framework_mask", "framework_chain"]

        graph.register_token_group("framework", fields)
        return graph


class AntibodyCroppingTransform(CroppingTransform2):
    """Crop with the whole Fv as the binder and the antigen as the target.

    ``CroppingTransform2`` picks a random interface residue and adopts *its
    chain* as the binder, so for a paired Fv it would keep VH or VL but not
    both, and would additionally crop a contiguous window out of it.  Both are
    wrong here: the framework conditioning supplies the whole Fv, so the Fv must
    arrive whole.

    The antibody chains are identified by the convention stage 6 writes --
    ``H`` and ``L`` -- resolved through ``chain_id`` strings rather than the
    integer ``chains`` encoding, whose values depend on chain order.

    Note that for most antibody complexes this is a no-op beyond setting
    ``target_mask``: the parent returns early when the structure has fewer
    residues than ``crop_size`` (``transforms.py:588``), and a trimmed Fv plus
    one antigen chain is usually well under 500 residues.
    """

    def __init__(
        self,
        crop_size: int = 500,
        interface_threshold: float = 5.0,
        dist_mode: str = "bb_ca",
        data_mode: str = "all-atom",
        antibody_chain_ids: tuple[str, ...] = ("H", "L"),
        target_spatial_crop_threshold: float = 15.0,
        require_antibody_chains: bool = True,
    ):
        # The parent's binder_* knobs are unused here: the binder is the whole
        # Fv, never a sampled window.  binder_min_length is passed only to
        # satisfy the parent's assertion.
        super().__init__(
            crop_size=crop_size,
            interface_threshold=interface_threshold,
            dist_mode=dist_mode,
            data_mode=data_mode,
            binder_min_length=21,
            binder_max_length=crop_size,
            binder_padding_length=10,
            target_spatial_crop_threshold=target_spatial_crop_threshold,
        )
        self.antibody_chain_ids = tuple(antibody_chain_ids)
        self.require_antibody_chains = require_antibody_chains

    def __call__(self, graph: Data) -> Data:
        chain_ids = [str(c) for c in graph.chain_id]
        binder_mask = torch.tensor(
            [c in self.antibody_chain_ids for c in chain_ids],
            dtype=torch.bool, device=graph.coords.device)

        if not bool(binder_mask.any()):
            if self.require_antibody_chains:
                raise ValueError(
                    f"no chain named {self.antibody_chain_ids} in "
                    f"{getattr(graph, 'id', '?')} (chains present: "
                    f"{sorted(set(chain_ids))}). Stage 6 writes the antibody as "
                    "H and L; load_any returns label_asym_id, so this is also "
                    "what fails if the written file's label and auth chain ids "
                    "are not identical.")
            logger.warning(f"no antibody chains in {getattr(graph, 'id', '?')}")
            return graph

        target_mask = ~binder_mask
        if not bool(target_mask.any()):
            if self.data_mode == "all-atom":
                graph.target_mask = target_mask[:, None] * graph.coord_mask.bool()
            else:
                graph.target_mask = target_mask
            return graph

        if self.data_mode == "all-atom":
            graph.target_mask = target_mask[:, None] * graph.coord_mask.bool()
        else:
            graph.target_mask = target_mask

        n_res = len(chain_ids)
        if n_res <= self.crop_size:
            return graph

        # Over budget: keep the whole Fv and take the antigen residues nearest
        # to it, which is an epitope-centred spatial crop by construction.
        _, min_dist_per_res = self._get_interface_residues(graph)
        residue_idxs = torch.arange(n_res, device=graph.coords.device)
        binder_idxs = residue_idxs[binder_mask]
        budget = self.crop_size - int(binder_mask.sum())

        if budget <= 0:
            raise ValueError(
                f"{getattr(graph, 'id', '?')}: the Fv alone is "
                f"{int(binder_mask.sum())} residues, at or over crop_size="
                f"{self.crop_size}; raise crop_size or tighten the trim.")

        to_binder = min_dist_per_res[target_mask][:, binder_idxs].min(dim=-1).values
        order = torch.argsort(to_binder)[:budget]
        keep_target = residue_idxs[target_mask][order]

        selected = torch.zeros(n_res, dtype=torch.bool, device=graph.coords.device)
        selected[binder_idxs] = True
        selected[keep_target] = True
        # Sorted so that chain order and contiguity are preserved.
        return self._crop_graph(graph, residue_idxs[selected])


class ChainIndexOffsetTransform(BaseTransform):
    """Offset ``residue_pdb_idx`` per chain so sequence separation is not a lie.

    ``SequenceSeparationPairFeat`` (``pair_feats.py:67``) bins
    ``residue_pdb_idx[i] - residue_pdb_idx[j]`` with no chain term, and stage 6
    renumbers every chain from 1 (measured on 1a2y_B_A: H 1-116, L 1-107,
    A 1-129).  Without an offset the feature therefore reports a separation of
    ZERO between VH residue i and VL residue i -- the same bin as the diagonal,
    i.e. "these are the same residue".

    Measured consequence, 8 seeds per arm on 1a2y: with the offset the two
    domains come out 3.4 A apart with 1 clashing CA pair; without it, 1.3 A
    apart with 107 clashing pairs, and per-chain RMSD degrades from 5.6 A to
    17.0 A.  The model builds the two chains as one.

    ``offset`` must exceed ``seq_sep_dim / 2 - 1`` (62 for the shipped 127-bin
    feature) so that every inter-chain pair lands in the saturated end bin,
    which is where the model already reads "different molecule".  Larger values
    are equivalent, not stronger.

    Applied before cropping and before the target split, so the offsets ride
    through both: ``_crop_graph`` subsets rather than recomputes, and
    ``target_pdb_idx`` is derived from ``residue_pdb_idx`` later, which puts the
    antigen in a band of its own for free.
    """

    def __init__(self, offset: int = 500, min_offset: int = 63):
        if offset < min_offset:
            raise ValueError(
                f"offset={offset} does not exceed the sequence-separation "
                f"saturation point ({min_offset - 1}); inter-chain pairs would "
                "land in a real bin and read as a genuine separation")
        self.offset = offset

    def __call__(self, graph: Data) -> Data:
        if not hasattr(graph, "residue_pdb_idx"):
            raise ValueError("residue_pdb_idx not found; nothing to offset")
        if not hasattr(graph, "chains"):
            raise ValueError("chains not found; cannot tell the chains apart")
        chains = graph.chains.long()
        # Dense rank, so a gap in the chain encoding does not scale the offset.
        order = torch.unique(chains, sorted=True)
        rank = torch.searchsorted(order, chains)
        graph.residue_pdb_idx = graph.residue_pdb_idx + rank.to(graph.residue_pdb_idx.dtype) * self.offset
        return graph


class DropNonStandardTargetResiduesTransform(BaseTransform):
    """Remove antigen positions the model has no amino-acid slot for.

    The target sequence feature one-hots `seq_target` into 20 classes
    (`seq_feats.py:185`, reached from `target_feats.py:530`), so every value
    must be a standard amino acid, 0..19.  The loader's encoding also emits
    UNK (21) and the atomize tokens `<A>` (32) and `<G>` (33) for ligands,
    glycans and modified residues, and an antigen that carries any of them
    takes the whole run down with a device-side assert from the one-hot's
    scatter -- no field name, no example id, no value.

    This cannot be caught by validating the dataset up front.  The antigen
    crop is RANDOM, so whether an atomized token lands in the crop changes
    every epoch: scanning all 125 training examples by index found nothing,
    and training then died at step 42 on a 60-residue crop containing one
    `<A>`.  The fix has to live in the pipeline, not in a pre-flight check.

    Dropping the position is the conservative choice.  These tokens are not
    amino acids, the antigen is conditioning rather than something the model
    generates, and the alternative -- mapping them onto some standard residue
    -- would feed the model chemistry that is not there.

    Must run after `ExtractTargetCoordinatesTransform`, which creates the
    target arrays this subsets.
    """

    # 0..19 are the standard amino acids in the loader's encoding; see
    # `check_examples.MAX_RESIDUE_TYPE`.
    MAX_STANDARD = 19

    def __init__(self, warn: bool = True):
        self.warn = warn

    def __call__(self, graph):
        seq = getattr(graph, "seq_target", None)
        if seq is None or seq.numel() == 0:
            return graph
        keep = (seq >= 0) & (seq <= self.MAX_STANDARD)
        if bool(keep.all()):
            return graph
        n_drop = int((~keep).sum())
        n_target = seq.shape[0]
        if not bool(keep.any()):
            raise ValueError(
                f"every one of this example's {n_target} antigen residues is outside "
                "the model's 20-letter alphabet; it cannot be used as conditioning"
            )
        # Only target-axis attributes, matched by name AND by leading
        # dimension: a binder array that happens to be the same length must
        # not be subset by an antigen mask.
        for name in list(graph.keys()):
            if "target" not in name.lower():
                continue
            v = getattr(graph, name)
            if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n_target:
                setattr(graph, name, v[keep])
        for count_attr in ("target_residue_count", "n_target"):
            if hasattr(graph, count_attr):
                v = getattr(graph, count_attr)
                setattr(graph, count_attr,
                        torch.as_tensor(int(keep.sum()), dtype=torch.as_tensor(v).dtype)
                        if torch.is_tensor(v) else int(keep.sum()))
        if self.warn:
            logger.warning(
                f"dropped {n_drop} of {n_target} antigen residues outside the model's "
                f"20-letter alphabet (values {sorted(set(seq[~keep].tolist()))})"
            )
        return graph
