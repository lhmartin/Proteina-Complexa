"""Change a CDR's length in a conditioning batch, by inserting designed gaps.

Origin-1's benchmark varies HCDR3 over 8-26 residues and LCDR3 over 8-10 as
part of its 102 design specifications per target.  Nothing in this model fixes
a loop length: `ExtractFrameworkCoordinatesTransform` compacts the framework
onto its own axis (`seq_framework = residue_type[mask]`), so the designed
positions are simply the binder positions where `framework_residue_mask` is
False, and their number is ours to choose.  The apparent limit came from
building conditioning out of a REAL complex, which inherits that complex's
loop lengths -- a property of the harness, not of the model.

So a longer loop is extra non-framework positions spliced into the binder
axis.  The framework axis does not change at all, because inserted positions
are not framework.

What has to stay consistent, and is easy to get silently wrong:

  * `residue_pdb_idx` feeds `rel_seq_sep`, which bins i-j with no chain term,
    so the chain must be renumbered after an insert or the loop's internal
    separations are wrong -- and `ChainIndexOffsetTransform` has already added
    its per-chain offset by this point, so renumbering must preserve it.
  * placeholder coordinates are needed for the new positions because the
    transforms have already run; they are resampled from noise at generation
    time and must never be read as a result.
  * `nres`, `binder_residue_count` and the `mask` must all agree, or the
    sampler silently generates a different number of residues than scored.
"""

from __future__ import annotations

import numpy as np
import torch

from script_utils.ab_metrics import CHAIN_LABEL

# "H3" -> the chain code `framework_chain_full` carries.  Inverted once rather
# than at each use site.
CHAIN_OF = {v: k for k, v in CHAIN_LABEL.items()}

# Tensors living on the binder axis: dim 1 equals nres.  Listed by name rather
# than detected by shape alone, because target-axis tensors can coincidentally
# share a length and would then be corrupted.
BINDER_AXIS = [
    "chain_breaks_per_residue", "chains", "contact", "contact_mask",
    "coord_mask", "coords", "coords_nm", "framework_cdr_id",
    "framework_chain_full", "framework_is_antibody", "framework_residue_mask",
    "hotspot_mask", "mask", "residue_pdb_idx", "residue_type", "rotations_gt",
    "seq_pos",
]


def loop_span(batch, loop):
    """(start, stop) binder indices of `loop` ('H3', 'L1', ...), or None."""
    chain_want = CHAIN_OF[loop[0]]
    k = int(loop[1])
    cdr = batch["framework_cdr_id"][0].cpu().numpy()
    ch = batch["framework_chain_full"][0].cpu().numpy()
    idx = np.flatnonzero((cdr == k) & (ch == chain_want))
    if not idx.size:
        return None
    # Contiguity is assumed by the splice; a CDR that is not contiguous means
    # the labels are wrong and silently splicing would scatter the loop.
    if idx[-1] - idx[0] + 1 != idx.size:
        raise ValueError(f"{loop} is not contiguous: {idx[:5]}..{idx[-5:]}")
    return int(idx[0]), int(idx[-1]) + 1


def set_cdr_length(batch, loop, new_len):
    """A copy of `batch` with `loop` resized to `new_len` residues.

    Growing inserts placeholder positions marked as designed; shrinking drops
    positions from the loop's interior, never its anchors, so the junction to
    the framework is preserved.
    """
    span = loop_span(batch, loop)
    if span is None:
        raise ValueError(f"{loop} not present in this batch")
    lo, hi = span
    cur = hi - lo
    delta = new_len - cur
    if delta == 0:
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    if new_len < 1:
        raise ValueError(f"{loop}: new_len must be >= 1")

    out = {}
    for k, v in batch.items():
        if k in BINDER_AXIS and torch.is_tensor(v):
            if delta > 0:
                # Duplicate an interior position: it is a placeholder whose
                # coordinates are resampled and whose sequence is designed.
                src = v[:, hi - 1: hi]
                pad = src.repeat(1, delta, *([1] * (v.dim() - 2)))
                out[k] = torch.cat([v[:, :hi], pad, v[:, hi:]], dim=1)
            else:
                keep = torch.cat([torch.arange(0, hi + delta),
                                  torch.arange(hi, v.shape[1])])
                out[k] = v[:, keep]
        elif torch.is_tensor(v):
            out[k] = v.clone()
        else:
            out[k] = v

    n_new = out["mask"].shape[1]
    new_hi = hi + delta

    # The spliced positions are designed, belong to this loop and this chain.
    chain_want = CHAIN_OF[loop[0]]
    sl = slice(lo, new_hi)
    out["framework_residue_mask"][0, sl] = False
    out["framework_cdr_id"][0, sl] = int(loop[1])
    out["framework_chain_full"][0, sl] = chain_want
    out["mask"][0, sl] = True
    if "framework_is_antibody" in out:
        out["framework_is_antibody"][0, sl] = True

    # Renumber each chain consecutively, preserving the per-chain offset that
    # ChainIndexOffsetTransform already applied.
    ch = out["chains"][0]
    idx = out["residue_pdb_idx"][0]
    for c in torch.unique(ch):
        m = ch == c
        base = int(idx[m].min())
        idx[m] = torch.arange(base, base + int(m.sum()), device=idx.device, dtype=idx.dtype)
    out["residue_pdb_idx"][0] = idx
    if "seq_pos" in out:
        out["seq_pos"][0, :, 0] = torch.arange(n_new, device=idx.device, dtype=idx.dtype)

    out["nres"] = n_new
    if "binder_residue_count" in out and torch.is_tensor(out["binder_residue_count"]):
        out["binder_residue_count"] = out["binder_residue_count"] + delta
    for lk in ("chain_id", "residues"):
        if lk in out and isinstance(out[lk], list) and out[lk] and isinstance(out[lk][0], list):
            row = list(out[lk][0])
            if delta > 0:
                row = row[:hi] + [row[hi - 1]] * delta + row[hi:]
            else:
                row = row[:hi + delta] + row[hi:]
            out[lk] = [row]
    return out
