# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry for Inkling 2 Mini: the text decoder, plus the vision tower when images are served.

The class does not implement vLLM's ``IsHybrid`` interface: that would make vLLM allocate a Mamba state cache the
Neuron runner cannot use. The short-convolution windows are declared as KV-cache layers instead (``model.py``).

Images: the class declares vLLM's multimodal interface and carries the Inkling 2 multimodal processor
(``processing.py``; vLLM 0.32 has no Inkling 2 class to take one from). The model with the vision tower
(``multimodal.Inkling2MMForCausalLM``) is built only when the engine serves images: the checkpoint has a
``vision_config``, an ``encoder_neuron_config`` was given in ``additional_config`` and the image limit is not 0
(``register()`` turns images off for an engine without an ``encoder_neuron_config``, so text-only serving is unchanged).
The platform and the runner size the on-device encoder cache through the classmethods below.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal

from vllm_neuron.model.interfaces import SupportsEncoderBudget, SupportsEncoderCacheLayout, SupportsSpatialMerge
from vllm_neuron.model.neuron_config import NeuronConfig

from .processing import register_processor, vision_config

#: An ``encoder_neuron_config`` for the error messages and the README (one 4096-row block: images up to 1023 tokens).
EXAMPLE_ENCODER_CONFIG = '{"num_encoder_input_buckets": [4096], "encoder_attention_block_size": 4096, "tp_size": 8}'


def _current_vllm_config():
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception:  # noqa: BLE001 (no vLLM context, e.g. unit tests)
        return None


def images_enabled() -> bool:
    """Images are on unless ``--language-model-only`` or an image limit of 0."""
    mm = getattr(getattr(_current_vllm_config(), "model_config", None), "multimodal_config", None)
    if mm is None or getattr(mm, "language_model_only", False):
        return False
    return mm.get_limit_per_prompt("image") != 0


def _merge(hf_config) -> int:
    vc = vision_config(hf_config)
    if vc is None:
        return 2
    m = vc.get("spatial_merge_size", vc.get("adapter_merge_size")) if isinstance(vc, dict) else getattr(
        vc, "spatial_merge_size", None)
    return int(m or 2)


class Inkling2ForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsSpatialMerge, SupportsEncoderBudget,
                                       SupportsEncoderCacheLayout):
    """Factory: validates the config and returns the text decoder (or the decoder with the vision tower).

    vLLM inspects the registered class in the API process (its text-generation protocol needs ``__init__`` with
    ``vllm_config``, ``embed_input_ids``, ``forward`` and ``compute_logits``); the Neuron runner only calls
    ``from_configs``.
    """

    is_text_generation_model: ClassVar[bool] = True
    supports_mm_device_do_normalize: ClassVar[bool] = False  # the processor normalizes on the host

    def __init__(self, hf_config: PretrainedConfig | None = None, neuron_config: NeuronConfig | None = None, *,
                 vllm_config=None, prefix: str = "") -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = self.from_configs(hf_config, neuron_config) if hf_config is not None else None

    def embed_input_ids(self, input_ids, *args, **kwargs):
        return self._model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def compute_logits(self, hidden_states):
        raise NotImplementedError("vllm-neuron runs the LM head inside forward()")

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # the chat template writes <|content_image|><|unused_200054|> itself
        if modality.startswith("image"):
            return None
        raise ValueError("Only image modality is supported")

    # -- encoder sizing (the platform and the runner query the registered class) --

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        # ViT rows per image token; an image also has one class-token row (multimodal.vit_rows)
        return _merge(hf_config) ** 2

    @classmethod
    def get_max_encoder_embed_budget(cls, hf_config, encoder_neuron_config) -> int | None:
        """The largest image, in image tokens, one compiled encoder graph takes: its ``4 * tokens + 1`` ViT rows fit
        one attention block and the largest bucket."""
        from .multimodal import max_image_tokens

        return max_image_tokens(encoder_neuron_config, _merge(hf_config))

    @classmethod
    def get_encoder_cache_block_size(cls, hf_config, encoder_neuron_config) -> int:
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return 1
        if block_size < 1:
            raise ValueError(f"encoder_cache_block_size must be >= 1, got {block_size}")
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(cls, hf_config, encoder_neuron_config, encoder_cache_size: int) -> int:
        return math.ceil(encoder_cache_size / cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config))

    # -- construction --

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None, *,
                     text_neuron_config: NeuronConfig | None = None, encoder_neuron_config=None) -> nn.Module:
        if neuron_config is None:
            neuron_config = text_neuron_config
        cls._validate(neuron_config)
        if (encoder_neuron_config is not None and vision_config(hf_config) is not None and images_enabled()
                and not getattr(encoder_neuron_config, "mm_language_model_only", False)):
            if getattr(encoder_neuron_config, "mm_encoder_only", False):
                raise ValueError("Inkling 2 runs the vision tower and the text decoder in one engine; remove "
                                 "--mm-encoder-only")
            from .multimodal import Inkling2MMForCausalLM

            return Inkling2MMForCausalLM.from_configs(hf_config, neuron_config, encoder_neuron_config)
        from .model import Inkling2ForCausalLM

        return Inkling2ForCausalLM.from_configs(hf_config, neuron_config)

    @staticmethod
    def _validate(neuron_config) -> None:
        quantization = getattr(neuron_config, "quantization", None) if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError("the Inkling 2 contrib model serves the checkpoint's experts dequantized to BF16, got "
                             f"quantization={quantization!r}")
        cfg = _current_vllm_config()
        cache = getattr(cfg, "cache_config", None)
        if cache is None:
            return
        if getattr(cache, "enable_prefix_caching", False):
            import os

            mode = os.environ.get("INKLING2_STATE_MODE") or getattr(neuron_config, "state_mode", None) or "sliding"
            if mode == "wide":
                raise ValueError("Inkling 2 state_mode='wide' (decode-optimized) addresses the short-convolution "
                                 "windows by the request's first KV block, which collides across requests under "
                                 "prefix caching; serve with --no-enable-prefix-caching, or use state_mode "
                                 "'sliding'/'hybrid' which support prefix caching.")


register_processor(Inkling2ForConditionalGeneration)


#: The architecture name that selects ``state_mode="swa_state"`` (``--hf-overrides`` sets it, see the README).
SWA_STATE_ARCH = "Inkling2SwaStateForCausalLM"


class Inkling2SwaStateForCausalLM(Inkling2ForConditionalGeneration):
    """Inkling 2 with ``state_mode="swa_state"``: the 40 sliding-window visits as sliding-window KV layers and the
    short-convolution windows as recurrent-state pages (``RecurrentLayerSpec``), read and written in place by the
    plugin's row kernels.

    vLLM reads ``is_hybrid`` from the registered class to give the model a recurrent-state cache (served by Model
    Runner V2), so this mode has its own architecture name; the other modes keep the base class. The state pages
    have the attention page's size, so the platform keeps the requested ``--block-size``. Prefix caching is not
    supported (the record is one state per request, mamba cache mode ``none``)."""

    is_hybrid: ClassVar[bool] = True
    has_inner_state: ClassVar[bool] = True

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None, **kwargs):
        import os

        os.environ["INKLING2_STATE_MODE"] = "swa_state"
        cfg = _current_vllm_config()
        cache = getattr(cfg, "cache_config", None)
        if cache is not None and getattr(cache, "enable_prefix_caching", False):
            raise ValueError("Inkling 2 swa_state keeps one conv-state record per request; serve with "
                             "--no-enable-prefix-caching")
        return super().from_configs(hf_config, neuron_config, **kwargs)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config) -> list:
        """The per-rank state pages; the platform aligns the attention block with the largest page."""
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        from .config import Inkling2Config
        from .model import DTYPE, swa_state_specs

        cfg = Inkling2Config.from_hf(vllm_config.model_config.hf_config)
        cfg.tp_size = vllm_config.parallel_config.tensor_parallel_size
        block = int(vllm_config.cache_config.block_size or 128)
        return [MambaSpec(block_size=-1, shapes=s.state_shapes, dtypes=(DTYPE,),
                          mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
                for s in swa_state_specs(cfg, block)]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator

        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()


register_processor(Inkling2SwaStateForCausalLM)
