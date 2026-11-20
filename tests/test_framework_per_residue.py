"""Per-residue framework conditioning: mask routing, dropout, and recovery.

Three properties are load-bearing and each has a test here:

1. ``OptionalResidueTypeSeqFeat`` reads its mask from a key of its own, so
   narrowing the conditioning cannot narrow what the autoencoder's
   ``x1_aatype`` sees.  Both features are ``ResidueTypeSeqFeat``; only one must
   change behaviour.
2. The feature is an exact no-op on batches that carry no framework mask, so
   enabling this path cannot alter any existing config's numbers.
3. Framework recovery scores exact match over supplied positions only, and a
   sample with nothing supplied never scores as a pass.
"""

import torch

from proteinfoundation.metrics.framework_metrics import (
    framework_recovery_is_exact,
    framework_recovery_summary,
    framework_sequence_recovery,
)
from proteinfoundation.nn.feature_factory.seq_feats import (
    OptionalResidueTypeSeqFeat,
    ResidueTypeSeqFeat,
)


def _batch(b=2, n=6, framework=None, flag="use_framework_feature"):
    """A batch with framework conditioning requested by default.

    `flag` picks which mode is asked for: use_framework_feature (supply the
    masked subset) or use_residue_type_feature (inverse folding, supply the
    whole sequence).  They are separate flags on purpose -- see
    OptionalResidueTypeSeqFeat.
    """
    torch.manual_seed(0)
    batch = {
        "residue_type": torch.randint(0, 20, (b, n)),
        "mask": torch.ones(b, n, dtype=torch.bool),
        flag: True,
    }
    if framework is not None:
        batch["framework_residue_mask"] = framework
    return batch


# ---------------------------------------------------------------------------
# 1. mask routing
# ---------------------------------------------------------------------------


def test_framework_mask_restricts_supplied_positions():
    fw = torch.tensor([[1, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    batch = _batch(framework=fw)
    feat = OptionalResidueTypeSeqFeat()(batch)

    assert feat.shape == (2, 6, 20)
    # Exactly the framework rows are one-hot; the rest are all-zero.
    assert torch.equal(feat.sum(-1) > 0, fw)
    rows = feat[fw].argmax(-1)
    assert torch.equal(rows, batch["residue_type"][fw])


def test_mask_dict_framework_key_also_works():
    """Hand-built probe batches supply the mask under mask_dict["framework"]."""
    fw = torch.tensor([[1, 0, 1, 0, 1, 0]], dtype=torch.bool)
    batch = _batch(b=1)
    batch["mask_dict"] = {"framework": fw}
    feat = OptionalResidueTypeSeqFeat()(batch)
    assert torch.equal(feat.sum(-1) > 0, fw)


def test_inverse_folding_is_not_hijacked_by_the_framework_mask():
    """The whole point of the separate flag.

    use_residue_type_feature means inverse folding: the WHOLE sequence is
    supplied.  An antibody example carries a framework mask in every batch, so
    if the two modes shared a flag, every inverse-folding batch drawn on such an
    example would silently become a framework-only batch.
    """
    fw = torch.tensor([[1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    batch = _batch(b=1, framework=fw, flag="use_residue_type_feature")
    feat = OptionalResidueTypeSeqFeat()(batch)
    assert bool((feat.sum(-1) > 0).all()), "inverse folding must still supply every residue"


def test_framework_flag_wins_when_both_are_set():
    fw = torch.tensor([[1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    batch = _batch(b=1, framework=fw)
    batch["use_residue_type_feature"] = True
    assert torch.equal(OptionalResidueTypeSeqFeat()(batch).sum(-1) > 0, fw)


def test_framework_flag_without_a_mask_falls_back_and_warns():
    """Misconfiguration must not look like success.

    With the flag set but no mask in the batch the feature cannot narrow
    anything; it supplies the whole sequence and logs, rather than silently
    conditioning on nothing.
    """
    batch = _batch(b=1)
    feat = OptionalResidueTypeSeqFeat()
    out = feat(batch)
    assert bool((out.sum(-1) > 0).all())
    assert feat._has_logged_missing_mask


def test_mask_dict_without_residue_type_key_does_not_raise():
    """A probe batch may carry mask_dict={"framework": ...} and nothing else."""
    fw = torch.tensor([[1, 0, 1, 0, 1, 0]], dtype=torch.bool)
    batch = _batch(b=1)
    batch["mask_dict"] = {"framework": fw}
    assert torch.equal(OptionalResidueTypeSeqFeat()(batch).sum(-1) > 0, fw)
    # and the base feature falls back to the padding mask rather than KeyError
    assert bool((ResidueTypeSeqFeat()(batch).sum(-1) > 0).all())


def test_shared_key_is_not_narrowed():
    """The base feature (x1_aatype in the AE encoder) ignores the framework mask.

    This is the whole reason for a separate key: ResidueTypeSeqFeat serves the
    autoencoder, and hiding the CDRs from it would corrupt the local_latents
    labels the flow model is trained against.
    """
    fw = torch.tensor([[1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    batch = _batch(b=1, framework=fw)
    base = ResidueTypeSeqFeat()(batch)
    assert bool((base.sum(-1) > 0).all()), "base feature must still supply every residue"


# ---------------------------------------------------------------------------
# 2. no-op on existing configs
# ---------------------------------------------------------------------------


def test_identical_to_base_without_framework_mask():
    batch = _batch(flag="use_residue_type_feature")
    assert torch.equal(OptionalResidueTypeSeqFeat()(batch), ResidueTypeSeqFeat()(batch))


def test_disabled_flag_still_returns_zeros():
    batch = _batch(framework=torch.ones(2, 6, dtype=torch.bool))
    batch["use_framework_feature"] = False
    # The disabled branch needs a coordinate key to size its zeros from.
    batch["coords_nm"] = torch.zeros(2, 6, 37, 3)
    feat = OptionalResidueTypeSeqFeat()(batch)
    assert torch.equal(feat, torch.zeros(2, 6, 20))


def test_dropout_is_off_in_eval_and_by_default():
    fw = torch.ones(4, 6, dtype=torch.bool)
    batch = _batch(b=4, framework=fw)

    # default prob = 0: no dropout even while training
    f = OptionalResidueTypeSeqFeat()
    f.train()
    assert bool((f(batch).sum(-1) > 0).all())

    # prob = 1 but eval mode: sampling must be deterministic
    f = OptionalResidueTypeSeqFeat(framework_dropout_prob=1.0)
    f.eval()
    assert bool((f(batch).sum(-1) > 0).all())


def test_dropout_zeroes_whole_samples_in_training():
    fw = torch.ones(64, 6, dtype=torch.bool)
    batch = _batch(b=64, framework=fw)

    f = OptionalResidueTypeSeqFeat(framework_dropout_prob=1.0)
    f.train()
    assert torch.equal(f(batch), torch.zeros(64, 6, 20)), "p=1 must drop every sample"

    torch.manual_seed(0)
    f = OptionalResidueTypeSeqFeat(framework_dropout_prob=0.5)
    f.train()
    kept = (f(batch).sum(-1) > 0).any(-1)
    # Dropout is per sample, so a kept sample keeps all its positions.
    per_sample = (f(batch).sum(-1) > 0).float().mean(-1)
    assert set(per_sample.unique().tolist()) <= {0.0, 1.0}
    assert 0 < int(kept.sum()) < 64, "p=0.5 over 64 samples should drop some but not all"


# ---------------------------------------------------------------------------
# 3. recovery metric
# ---------------------------------------------------------------------------


def test_recovery_counts_only_supplied_positions():
    true = torch.tensor([[1, 2, 3, 4]])
    pred = torch.tensor([[1, 2, 9, 9]])  # both errors are outside the framework
    fw = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
    assert float(framework_sequence_recovery(pred, true, fw)) == 1.0
    assert bool(framework_recovery_is_exact(pred, true, fw)[0])


def test_recovery_detects_overwritten_framework():
    true = torch.tensor([[1, 2, 3, 4]])
    pred = torch.tensor([[1, 9, 3, 4]])
    fw = torch.ones(1, 4, dtype=torch.bool)
    assert float(framework_sequence_recovery(pred, true, fw)) == 0.75
    assert not bool(framework_recovery_is_exact(pred, true, fw)[0])


def test_padding_is_excluded():
    true = torch.tensor([[1, 2, 0, 0]])
    pred = torch.tensor([[1, 2, 7, 7]])
    fw = torch.ones(1, 4, dtype=torch.bool)
    sample_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
    assert float(framework_sequence_recovery(pred, true, fw, sample_mask)) == 1.0


def test_unconditioned_sample_is_nan_not_pass():
    true = torch.tensor([[1, 2, 3, 4]])
    pred = torch.tensor([[1, 2, 3, 4]])
    fw = torch.zeros(1, 4, dtype=torch.bool)
    rec = framework_sequence_recovery(pred, true, fw)
    assert torch.isnan(rec).all(), "no conditioning must not score 1.0"
    assert not bool(framework_recovery_is_exact(pred, true, fw)[0])


def test_summary_reports_how_many_were_scored():
    true = torch.tensor([[1, 2], [3, 4]])
    pred = torch.tensor([[1, 2], [9, 4]])
    fw = torch.tensor([[1, 1], [0, 0]], dtype=torch.bool)  # second sample unconditioned
    out = framework_recovery_summary(pred, true, fw)
    assert out["n_scored"] == 1
    assert out["_res_framework_seq_rec"] == 1.0
    assert out["_res_framework_seq_rec_exact_rate"] == 1.0


def test_summary_on_empty_mask_is_nan():
    true = torch.tensor([[1, 2]])
    pred = torch.tensor([[1, 2]])
    out = framework_recovery_summary(pred, true, torch.zeros(1, 2, dtype=torch.bool))
    assert out["n_scored"] == 0
    assert out["_res_framework_seq_rec"] != out["_res_framework_seq_rec"]  # NaN


def test_shape_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        framework_sequence_recovery(torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                                    torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError):
        framework_sequence_recovery(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
                                    torch.ones(1, 3, dtype=torch.bool))
