# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""transformers config class for the ``molmo2`` model type.

The ``config.json`` of ``allenai/Molmo2-8B`` has ``model_type`` ``molmo2`` and
names its config class (``configuration_molmo2.Molmo2Config``) through
``auto_map``, so ``transformers`` would run the checkpoint's remote code to
parse it. ``plugin.register()`` registers the class below for that model type
with ``transformers.AutoConfig``. ``AutoConfig`` prefers a registered class
from outside the ``transformers`` package over an ``auto_map`` entry, so vLLM,
the tokenizer loader and the tests parse the config with this class, with or
without ``trust_remote_code``.

The class keeps the fields of the checkpoint config. It builds ``text_config``,
``vit_config`` and ``adapter_config`` as plain configs that hold their fields.
Only ``text_config`` is used by the model of this folder. The class always sets
the three sub-configs, also when it is built with no arguments.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class Molmo2TextHFConfig(PretrainedConfig):
    """The fields of the Molmo2 text decoder config (``text_config``)."""

    model_type = "molmo2_text"
    base_config_key = "text_config"


class Molmo2VitHFConfig(PretrainedConfig):
    """The fields of the Molmo2 vision encoder config. Not used by the model."""

    model_type = "molmo2_vit"
    base_config_key = "vit_config"


class Molmo2AdapterHFConfig(PretrainedConfig):
    """The fields of the Molmo2 pooling and projector config. Not used by the model."""

    model_type = "molmo2_adapter"
    base_config_key = "adapter_config"


def _build_sub_config(
    value: dict | PretrainedConfig | None, config_class: type[PretrainedConfig]
) -> PretrainedConfig:
    """Return ``value`` as an instance of ``config_class``."""
    if isinstance(value, config_class):
        return value
    if isinstance(value, PretrainedConfig):
        value = value.to_dict()
    sub = dict(value or {})
    # The checkpoint names its own sub-config types (for example "molmo2_text"
    # for the text decoder and "molmo2" for the vision encoder). The class
    # sets the type.
    sub.pop("model_type", None)
    return config_class.from_dict(sub)


class Molmo2HFConfig(PretrainedConfig):
    """Config of a Molmo2 checkpoint (``molmo2``).

    Example:
        >>> import json
        >>> raw = json.load(open("config.json"))  # doctest: +SKIP
        >>> cfg = Molmo2HFConfig.from_dict(raw)  # doctest: +SKIP
        >>> cfg.get_text_config().hidden_size  # doctest: +SKIP
        4096
    """

    model_type = "molmo2"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {
        "text_config": Molmo2TextHFConfig,
        "vit_config": Molmo2VitHFConfig,
        "adapter_config": Molmo2AdapterHFConfig,
    }

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vit_config: dict | PretrainedConfig | None = None,
        adapter_config: dict | PretrainedConfig | None = None,
        **kwargs: Any,
    ):
        # Set the sub-configs before PretrainedConfig.__init__, which can read
        # text_config.
        self.text_config = _build_sub_config(text_config, Molmo2TextHFConfig)
        self.vit_config = _build_sub_config(vit_config, Molmo2VitHFConfig)
        self.adapter_config = _build_sub_config(adapter_config, Molmo2AdapterHFConfig)
        self.hidden_size = getattr(self.text_config, "hidden_size", None)
        super().__init__(**kwargs)


__all__ = [
    "Molmo2AdapterHFConfig",
    "Molmo2HFConfig",
    "Molmo2TextHFConfig",
    "Molmo2VitHFConfig",
]
