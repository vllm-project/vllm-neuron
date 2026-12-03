# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""transformers config class for the ``hyperclovax_vlm`` model type.

The ``config.json`` of ``naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B``
has ``model_type`` ``hyperclovax_vlm`` and names its config class
(``configuration_hyperclovax.HCXVisionConfig``) through ``auto_map``, so
``transformers`` would run the checkpoint's remote code to parse it.
``plugin.register()`` registers the class below for that model type with
``transformers.AutoConfig``. ``AutoConfig`` prefers a registered class from
outside the ``transformers`` package over an ``auto_map`` entry, so vLLM, the
tokenizer loader and the tests parse the config with this class, with or
without ``trust_remote_code``.

The class keeps the fields of the checkpoint config and the defaults of the
checkpoint's own class. It builds ``text_config`` (a ``LlamaConfig``) and
``vision_config`` (a ``SiglipVisionConfig``) from their nested dicts, and it
always sets both, also when it is built with no arguments.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


def _build_sub_config(
    value: dict | PretrainedConfig | None, default_model_type: str
) -> PretrainedConfig:
    """Return ``value`` as a config object of its own ``model_type``."""
    if isinstance(value, PretrainedConfig):
        return value
    sub = dict(value or {})
    model_type = sub.get("model_type", default_model_type)
    return CONFIG_MAPPING[model_type].from_dict(sub)


class HCXVisionHFConfig(PretrainedConfig):
    """Config of a HyperCLOVAX-SEED-Vision checkpoint (``hyperclovax_vlm``).

    Example:
        >>> import json
        >>> raw = json.load(open("config.json"))  # doctest: +SKIP
        >>> cfg = HCXVisionHFConfig.from_dict(raw)  # doctest: +SKIP
        >>> cfg.get_text_config().hidden_size  # doctest: +SKIP
        3072
    """

    model_type = "hyperclovax_vlm"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {"text_config": AutoConfig, "vision_config": AutoConfig}

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vision_config: dict | PretrainedConfig | None = None,
        use_nth_layer: int = -2,
        img_start_id: int = 100009,
        decoder_max_length: int = 4096,
        anyres: bool = False,
        unpad: bool = False,
        max_num_grids: int = -1,
        num_queries_vis_abstractor: int = -1,
        ignore_index: int = -100,
        proj_pos_emb: bool = True,
        proj_prenorm: bool = False,
        use_1x1_grid: bool = False,
        **kwargs: Any,
    ):
        # Set the sub-configs before PretrainedConfig.__init__, which can read
        # text_config.
        self.text_config = _build_sub_config(text_config, "llama")
        self.vision_config = _build_sub_config(vision_config, "siglip_vision_model")
        self.hidden_size = self.text_config.hidden_size

        self.use_nth_layer = use_nth_layer
        self.img_start_id = img_start_id
        self.decoder_max_length = decoder_max_length
        self.anyres = anyres
        self.unpad = unpad
        self.max_num_grids = max_num_grids
        self.num_queries_vis_abstractor = num_queries_vis_abstractor
        self.ignore_index = ignore_index
        self.proj_pos_emb = proj_pos_emb
        self.proj_prenorm = proj_prenorm
        self.use_1x1_grid = use_1x1_grid
        super().__init__(**kwargs)


__all__ = ["HCXVisionHFConfig"]
