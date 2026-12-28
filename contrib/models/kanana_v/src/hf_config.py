# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""transformers config class for the ``kanana-1.5-v`` model type.

The ``config.json`` of ``kakaocorp/kanana-1.5-v-3b-instruct`` has
``model_type`` ``kanana-1.5-v`` and names its config class
(``configuration.KananaVConfig``) through ``auto_map``, so ``transformers``
would run the checkpoint's remote code to parse it. ``plugin.register()``
registers the class below for that model type with ``transformers.AutoConfig``.
``AutoConfig`` prefers a registered class from outside the ``transformers``
package over an ``auto_map`` entry, so vLLM, the tokenizer loader and the tests
parse the config with this class, with or without ``trust_remote_code``.

The class keeps the fields of the checkpoint config. It builds
``text_config`` as a ``LlamaConfig`` (the checkpoint's text decoder is a Llama
decoder, ``architectures`` ``LlamaForCausalLM``), and ``vision_config`` and
``projector_config`` as plain configs that hold their fields. It always sets
the three sub-configs, also when it is built with no arguments.
"""

from __future__ import annotations

from typing import Any

from transformers import LlamaConfig, PretrainedConfig


class KananaVVisionHFConfig(PretrainedConfig):
    """The fields of the Qwen2-VL vision encoder config. Not used by the model."""

    model_type = "kanana-1.5-v-visual-encoder"
    base_config_key = "vision_config"


class KananaVProjectorHFConfig(PretrainedConfig):
    """The fields of the C-Abstractor projector config. Not used by the model."""

    model_type = "kanana-1.5-v-visual_projector"
    base_config_key = "projector_config"


def _build_sub_config(
    value: dict | PretrainedConfig | None, config_class: type[PretrainedConfig]
) -> PretrainedConfig:
    """Return ``value`` as an instance of ``config_class``."""
    if isinstance(value, PretrainedConfig):
        return value
    sub = dict(value or {})
    # The checkpoint names its own sub-config types (for example
    # "kanana-1.5-3b-instruct" for the text decoder). The class sets the type.
    sub.pop("model_type", None)
    return config_class.from_dict(sub)


class KananaVHFConfig(PretrainedConfig):
    """Config of a Kanana-1.5-V checkpoint (``kanana-1.5-v``).

    Example:
        >>> import json
        >>> raw = json.load(open("config.json"))  # doctest: +SKIP
        >>> cfg = KananaVHFConfig.from_dict(raw)  # doctest: +SKIP
        >>> cfg.get_text_config().hidden_size  # doctest: +SKIP
        2048
    """

    model_type = "kanana-1.5-v"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {
        "text_config": LlamaConfig,
        "vision_config": KananaVVisionHFConfig,
        "projector_config": KananaVProjectorHFConfig,
    }

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vision_config: dict | PretrainedConfig | None = None,
        projector_config: dict | PretrainedConfig | None = None,
        **kwargs: Any,
    ):
        # Set the sub-configs before PretrainedConfig.__init__, which can read
        # text_config.
        self.text_config = _build_sub_config(text_config, LlamaConfig)
        self.vision_config = _build_sub_config(vision_config, KananaVVisionHFConfig)
        self.projector_config = _build_sub_config(
            projector_config, KananaVProjectorHFConfig
        )
        self.hidden_size = self.text_config.hidden_size
        super().__init__(**kwargs)


__all__ = ["KananaVHFConfig", "KananaVProjectorHFConfig", "KananaVVisionHFConfig"]
