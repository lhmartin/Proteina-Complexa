"""``exclude_keys`` must reach nested modules, not just the model's children.

``replace_lora_layers`` recurses, and the recursive call used to drop
``exclude_keys``, so any name passed in was honoured only at the top level.
``pair_update`` survived that because it is matched by name on every call; a
caller's own exclusion did not, which matters as soon as a layer must keep its
initialisation (a zero-initialised conditioning projection, for instance).

Note that ``lora.Linear`` subclasses ``nn.Linear``, so ``type(x).__name__``
cannot tell them apart -- these tests check ``isinstance(x, lora.LoRALayer)``.
"""

import loralib as lora
import torch.nn as nn

from proteinfoundation.utils.lora_utils import replace_lora_layers


def _model():
    m = nn.Module()
    m.top = nn.Linear(4, 4)
    m.inner = nn.Module()
    m.inner.skipme = nn.Linear(4, 4)
    m.inner.other = nn.Linear(4, 4)
    m.inner.deeper = nn.Module()
    m.inner.deeper.skipme = nn.Linear(4, 4)
    return m


def _is_lora(layer):
    return isinstance(layer, lora.LoRALayer)


def test_exclude_keys_reaches_nested_modules():
    m = _model()
    replace_lora_layers(m, 2, 4.0, 0.0, ("skipme",))

    assert _is_lora(m.top)
    assert _is_lora(m.inner.other)
    assert not _is_lora(m.inner.skipme), "exclude_keys must apply one level down"
    assert not _is_lora(m.inner.deeper.skipme), "and at any depth"


def test_no_exclusions_replaces_everything():
    m = _model()
    replace_lora_layers(m, 2, 4.0, 0.0)

    assert all(
        _is_lora(layer)
        for layer in (m.top, m.inner.skipme, m.inner.other, m.inner.deeper.skipme)
    )


def test_frozen_layers_are_left_alone():
    """LoRA skips requires_grad=False layers, which is how the frozen
    autoencoder stays out of the adapter budget."""
    m = _model()
    m.inner.other.weight.requires_grad = False
    replace_lora_layers(m, 2, 4.0, 0.0)

    assert _is_lora(m.top)
    assert not _is_lora(m.inner.other)


def test_pair_update_is_still_skipped():
    m = nn.Module()
    m.pair_update = nn.Linear(4, 4)
    m.keep = nn.Linear(4, 4)
    replace_lora_layers(m, 2, 4.0, 0.0)

    assert not _is_lora(m.pair_update)
    assert _is_lora(m.keep)
