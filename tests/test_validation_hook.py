"""Exercise the validation epoch-end hook directly, without a Trainer.

py_compile cannot catch a NameError, and this hook only runs after a full
validation pass -- which is 1000 training steps away.  A bug here costs an
hour per attempt, so it gets called directly.
"""
import torch
from proteinfoundation.proteina import Proteina


class Fake(Proteina):
    def __init__(self):            # bypass the real __init__
        torch.nn.Module.__init__(self)
        self.validation_output_data = []
        self.logged = {}

    @property
    def device(self):
        return torch.device("cpu")

    def log(self, k, v, **kw):
        self.logged[k] = float(v)


import pytest


@pytest.mark.parametrize("data,skipped", [([1.0, 2.0, 3.0], 0), ([1.0, 2.0], 3)])
def test_val_hook_logs_loss_count_and_skips(data, skipped):
    m = Fake()
    m.validation_output_data = list(data)
    m._skipped_val_batches = skipped
    m.on_validation_epoch_end_data()
    assert m.logged["val/loss"] == sum(data) / len(data)
    assert m.logged["val/n_batches"] == len(data)
    # The count of batches that did NOT contribute belongs beside the loss:
    # a val/loss over 97 of 100 batches is usable, and silently reporting it
    # as if it were over 100 is not.
    assert m.logged["val/skipped_batches"] == skipped


def test_the_skip_counter_is_reset_between_validations():
    # Without the reset, skips accumulate across every validation of the run
    # and the number stops meaning anything.
    m = Fake()
    m.validation_output_data = [1.0]
    m._skipped_val_batches = 4
    m.on_validation_epoch_end_data()
    assert m._skipped_val_batches == 0


def test_a_validation_where_everything_failed_logs_nothing_and_does_not_raise():
    m = Fake()
    m.validation_output_data = []
    m._skipped_val_batches = 5
    m.on_validation_epoch_end_data()
    assert m.logged == {}
    assert m._skipped_val_batches == 0


def test_the_hook_runs_when_no_batch_was_ever_skipped():
    # The regression this file exists for: `skipped` was referenced but never
    # defined, so the hook raised NameError at the END of the first full
    # validation -- 1000 training steps in, which py_compile cannot catch and
    # a smoke test under that length would not reach.
    m = Fake()
    m.validation_output_data = [2.0]
    m.on_validation_epoch_end_data()
    assert m.logged["val/loss"] == 2.0
