# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""transformers config class for the ``Llama_Nemotron_Nano_VL`` model type.

The ``config.json`` of ``nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1`` names its
config class through ``auto_map`` (``configuration.Llama_Nemotron_Nano_VL_Config``),
which is remote code. That class also loads the remote config code of the
vision tower from a second Hub repository (``nvidia/C-RADIOv2-H``).
``plugin.register()`` registers the class below for the model type with
``transformers.AutoConfig``. ``AutoConfig`` prefers a registered class from
outside the ``transformers`` package over an ``auto_map`` entry, so vLLM, the
tokenizer loader and the tests parse the config with this class, with or
without ``trust_remote_code``, and no remote code runs.

The class keeps the text decoder only: ``text_config`` is a ``LlamaConfig``
built from the ``llm_config`` dict of the checkpoint. It drops the fields of
the image path (``IMAGE_PATH_FIELDS``). This folder serves text input only,
and the Neuron platform sets up vision encoder graphs for every config that
has a ``vision_config`` attribute.
"""

from __future__ import annotations

from typing import Any

from transformers import LlamaConfig, PretrainedConfig

#: The ``model_type`` in the checkpoint's ``config.json``.
MODEL_TYPE = "Llama_Nemotron_Nano_VL"

#: Top-level ``config.json`` fields of the vision tower, the pixel shuffle and
#: the projector. The text decoder does not read them.
IMAGE_PATH_FIELDS = (
    "vision_config",
    "force_image_size",
    "downsample_ratio",
    "patch_size",
    "ps_version",
    "image_tag_type",
    "vit_hidden_size",
    "projector_hidden_size",
)


class LlamaNemotronNanoVLConfig(PretrainedConfig):
    """Config of a Llama-3.1-Nemotron-Nano-VL checkpoint, text decoder only.

    ``llm_config`` (the name in ``config.json``) or ``text_config`` becomes
    ``text_config``, a :class:`transformers.LlamaConfig`.

    Example:
        >>> cfg = LlamaNemotronNanoVLConfig(llm_config={"hidden_size": 4096})
        >>> cfg.get_text_config().hidden_size
        4096
        >>> hasattr(LlamaNemotronNanoVLConfig(vision_config={}), "vision_config")
        False
    """

    model_type = MODEL_TYPE
    sub_configs = {"text_config": LlamaConfig}

    def __init__(
        self,
        llm_config: dict[str, Any] | PretrainedConfig | None = None,
        text_config: dict[str, Any] | PretrainedConfig | None = None,
        **kwargs: Any,
    ) -> None:
        for name in IMAGE_PATH_FIELDS:
            kwargs.pop(name, None)
        # The checkpoint asks for flash attention for its HF modeling code.
        # This class builds no HF module, so drop the value.
        kwargs.pop("attn_implementation", None)
        text = text_config if text_config is not None else llm_config
        if isinstance(text, PretrainedConfig):
            self.text_config = text
        else:
            text = dict(text or {})
            text.pop("attn_implementation", None)
            self.text_config = LlamaConfig(**text)
        super().__init__(**kwargs)


__all__ = ["IMAGE_PATH_FIELDS", "MODEL_TYPE", "LlamaNemotronNanoVLConfig"]
