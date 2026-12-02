# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The transformers ``LagunaConfig`` with a ``sliding_window`` that can be ``None``.

Laguna-M.1 sets ``"sliding_window": 0`` in its ``config.json``, and every
layer is a ``full_attention`` layer. vLLM 0.32.0 reads a sliding window of 0
as "no sliding window" and writes ``hf_text_config.sliding_window = None`` in
``ModelConfig.__post_init__`` (``vllm/config/model.py``). The transformers
5.17 ``LagunaConfig`` is a strict dataclass that declares
``sliding_window: int``, so that assignment fails and vLLM cannot build the
model config::

    huggingface_hub.errors.StrictDataclassFieldValidationError: Validation
    error for field 'sliding_window':
        TypeError: Field 'sliding_window' expected int, got NoneType (value: None)

``LagunaNeuronHFConfig`` subclasses the transformers class and declares the
field as ``int | None``. Every other field, default and validation stays the
one of transformers: the subclass is still a strict dataclass, so a value of
a wrong type (for example a string) still fails. ``plugin.register()`` puts
this class into ``transformers.AutoConfig`` for the model type ``laguna``.

The HF reference of the tests does not use this class: it loads the
transformers ``LagunaConfig`` and ``LagunaForCausalLM`` directly.
"""

from huggingface_hub.dataclasses import strict
from transformers.models.laguna.configuration_laguna import LagunaConfig


@strict
class LagunaNeuronHFConfig(LagunaConfig):
    """``LagunaConfig`` of transformers that accepts ``sliding_window=None``.

    Example:
        >>> config = LagunaNeuronHFConfig(sliding_window=0)
        >>> config.sliding_window = None
        >>> config.sliding_window is None
        True
    """

    # The default of the transformers class.
    sliding_window: int | None = 512


__all__ = ["LagunaNeuronHFConfig"]
