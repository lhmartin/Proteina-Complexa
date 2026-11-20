"""Framework-conditioning metrics.

The question these answer is narrow and it is the one that gates every later
claim: when a framework is supplied as per-residue sequence conditioning, does
the generated structure actually carry that framework?

A model can ignore conditioning and still score well on designability,
diversity and interface metrics, because a plausible antibody-shaped chain is
plausible whether or not it is the chain that was asked for.  Framework
recovery is the metric that fails loudly in that case, so it belongs on the
held-out set and not only in a probe script.

Recovery is exact-match over supplied positions, not a similarity: the
framework is given, so anything below 1.0 means the model overwrote a residue
it was told.  ``framework_recovery_is_exact`` is the bar that stages 0-3 are
expected to clear, and the one that reusing ``mask_dict["residue_type"]``
would have made unmeasurable -- see ``OptionalResidueTypeSeqFeat``.
"""

from __future__ import annotations

import torch


def framework_sequence_recovery(
    pred_residue_type: torch.Tensor,
    true_residue_type: torch.Tensor,
    framework_mask: torch.Tensor,
    sample_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample fraction of supplied framework positions that came back right.

    Args:
        pred_residue_type: [b, n] integer residue types from the generated
            structure (0-19).
        true_residue_type: [b, n] integer residue types that were supplied.
        framework_mask: [b, n] bool/binary, True where the residue type was
            given to the model as conditioning.
        sample_mask: [b, n] bool/binary padding mask.  Positions outside it are
            ignored even if ``framework_mask`` is True there, which is what
            makes this safe to call on a collated batch.

    Returns:
        [b] float tensor in [0, 1].  A sample with no supplied framework
        position scores NaN rather than 1.0, so "nothing was conditioned" can
        never be mistaken for "everything was recovered".
    """
    if pred_residue_type.shape != true_residue_type.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred_residue_type.shape)} vs true {tuple(true_residue_type.shape)}"
        )
    if framework_mask.shape != pred_residue_type.shape:
        raise ValueError(
            f"framework_mask {tuple(framework_mask.shape)} does not match residue types "
            f"{tuple(pred_residue_type.shape)}"
        )

    mask = framework_mask.bool()
    if sample_mask is not None:
        mask = mask & sample_mask.bool()

    correct = (pred_residue_type == true_residue_type) & mask
    n_supplied = mask.sum(dim=-1)
    recovery = correct.sum(dim=-1).float() / n_supplied.clamp(min=1)
    return torch.where(
        n_supplied > 0,
        recovery,
        torch.full_like(recovery, float("nan")),
    )


def framework_recovery_is_exact(
    pred_residue_type: torch.Tensor,
    true_residue_type: torch.Tensor,
    framework_mask: torch.Tensor,
    sample_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """[b] bool: every supplied framework position recovered exactly.

    A sample with no supplied position is False, matching the NaN convention of
    ``framework_sequence_recovery``: an unconditioned sample has not passed.
    """
    rec = framework_sequence_recovery(pred_residue_type, true_residue_type, framework_mask, sample_mask)
    return torch.nan_to_num(rec, nan=0.0) >= 1.0


def framework_recovery_summary(
    pred_residue_type: torch.Tensor,
    true_residue_type: torch.Tensor,
    framework_mask: torch.Tensor,
    sample_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Batch-level summary, shaped for the ``_res_*`` metric columns.

    Returns mean recovery over samples that had conditioning, the exact-match
    rate, and how many samples were scored -- the last so that a silently empty
    mask shows up as ``n_scored: 0`` instead of a flattering mean.
    """
    rec = framework_sequence_recovery(pred_residue_type, true_residue_type, framework_mask, sample_mask)
    scored = ~torch.isnan(rec)
    n_scored = int(scored.sum())
    exact = framework_recovery_is_exact(pred_residue_type, true_residue_type, framework_mask, sample_mask)
    return {
        "_res_framework_seq_rec": float(rec[scored].mean()) if n_scored else float("nan"),
        "_res_framework_seq_rec_exact_rate": float(exact[scored].float().mean()) if n_scored else float("nan"),
        "n_scored": n_scored,
    }
