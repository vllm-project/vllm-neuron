# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for NVLM-D (``NVLM_D``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string (``NVLM_D_Model``), and the
registration replaces it in every process that loads the plugin. This class
keeps the vLLM multimodal processor of that upstream class (the InternVL-family
tiling and the expansion of ``<image>`` into the tile tags and the
``<|vision_pad|>`` rows) and declares the vLLM multimodal interface, so that
the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Qwen2 text decoder and ``encoder_neuron_config``
for the InternViT-6B vision tower.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.nvlm_d import (
    NVLMDummyInputsBuilder,
    NVLMMultiModalProcessor,
    NVLMProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: One 448x448 tile has 1024 patches and a CLS row: 1025 rows, which pad to an
#: attention block of 1152 rows (a multiple of 128).
TILE_ROWS = 1025
MIN_ENCODER_BLOCK_SIZE = 1152
#: The attention kernel reads the per-row bounds in tiles of 128 rows.
ENCODER_BLOCK_ALIGN = 128

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"tp_size": 8, "num_encoder_input_buckets": [9216], '
    '"encoder_attention_block_size": 1152}'
)


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks (``NF.segmented_attention``). With it off, the prefill
    attention sees only the tokens of the current step. A prompt must then
    prefill in one step, so the token budget of a step must hold
    ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(2048, 2048, False)  # one-step prefill
        >>> check_prefill_chunking(1024, 4096, True)  # segmented prefill
    """
    if segmented_prefill:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or turn on "
            "segmented prefill (kv_segment_size_buckets in neuron_config)."
        )


def check_max_model_len(max_model_len: int, rope_limit: int | None) -> None:
    """Reject a model length past the positions where the default RoPE is exact.

    The checkpoint sets dynamic NTK RoPE scaling, which changes the RoPE base
    only for a sequence longer than ``max_position_embeddings`` (32768). This
    implementation computes the default RoPE.

    Example:
        >>> check_max_model_len(2048, 32768)
    """
    if rope_limit is not None and max_model_len > rope_limit:
        raise ValueError(
            f"max_model_len {max_model_len} is larger than {rope_limit}, the "
            "positions where the dynamic NTK RoPE of the checkpoint equals the "
            "default RoPE. NVLM-D on Neuron computes the default RoPE. Set "
            f"--max-model-len to {rope_limit} or less."
        )


def max_tiles_per_image(hf_config: Any, mm_processor_kwargs: dict | None) -> int:
    """Return the most tiles that vLLM's processor makes of one image.

    This is the rule of vLLM's InternVL-family image processor: without
    ``dynamic_image_size`` an image is one tile. Otherwise it is at most
    ``max_dynamic_patch`` tiles, plus a thumbnail tile when ``use_thumbnail``
    is set and the image has more than one tile. A request-level
    ``mm_processor_kwargs`` can change ``max_dynamic_patch`` again.

    Example:
        >>> max_tiles_per_image({"max_dynamic_patch": 6, "use_thumbnail": True,
        ...                      "dynamic_image_size": True}, None)
        7
    """
    kwargs = mm_processor_kwargs or {}
    dynamic = kwargs.get(
        "dynamic_image_size", _get(hf_config, "dynamic_image_size", False)
    )
    if not dynamic:
        return 1
    max_patch = kwargs.get("max_dynamic_patch", _get(hf_config, "max_dynamic_patch", 6))
    use_thumbnail = kwargs.get("use_thumbnail", _get(hf_config, "use_thumbnail", False))
    return max_patch + 1 if use_thumbnail and max_patch != 1 else max_patch


def check_engine_config(
    vllm_config: Any,
    hf_config: Any = None,
    encoder_neuron_config: EncoderNeuronConfig | None = None,
    rope_limit: int | None = None,
) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A CPU test worker has a default
    config without a model config, so the length, prefill and image checks
    are skipped there.

    Raises:
        ValueError: The KV cache dtype is not BF16, ``max_model_len`` is past
            the exact RoPE range, a prefill in more than one step would run
            without segmented prefill, or an image can have more tiles than
            the largest encoder bucket holds.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"NVLM-D on Neuron keeps the KV cache in bfloat16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_max_model_len(model_config.max_model_len, rope_limit)

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        segmented_prefill_enabled(
            neuron_config_dict,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            cache_dtype,
        ),
    )

    if hf_config is None or encoder_neuron_config is None:
        return
    buckets = encoder_neuron_config.num_encoder_input_buckets or []
    if not buckets:
        return
    from .packing import max_tiles_per_run

    multimodal_config = getattr(model_config, "multimodal_config", None)
    mm_kwargs = getattr(multimodal_config, "mm_processor_kwargs", None)
    tiles = max_tiles_per_image(hf_config, mm_kwargs)
    bucket_tiles = max_tiles_per_run(
        buckets,
        encoder_neuron_config.encoder_attention_block_size,
        encoder_neuron_config.dp_size,
    )
    if tiles > bucket_tiles:
        raise ValueError(
            f"An image can have up to {tiles} tiles, but the largest encoder "
            f"bucket ({max(buckets)} rows) holds {bucket_tiles} tiles of "
            f"{encoder_neuron_config.encoder_attention_block_size} rows. Add a "
            f"bucket of {tiles * encoder_neuron_config.encoder_attention_block_size} "
            "rows, or lower max_dynamic_patch in --mm-processor-kwargs."
        )


def _current_vllm_config() -> Any:
    """Return the vLLM config of this process, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


@MULTIMODAL_REGISTRY.register_processor(
    NVLMMultiModalProcessor,
    info=NVLMProcessingInfo,
    dummy_inputs=NVLMDummyInputsBuilder,
)
class NVLMDForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the NVLM-D model.

    The class extends ``nn.Module``, has the methods that vLLM's model
    registry checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.

    Example:
        >>> model = NVLMDForConditionalGeneration.from_configs(  # doctest: +SKIP
        ...     hf_config, text_neuron_config=nc, encoder_neuron_config=enc
        ... )
    """

    # The same value as vLLM's own class for this architecture: the image
    # processor normalizes on the host.
    supports_mm_device_do_normalize: ClassVar[bool] = False

    def __init__(
        self,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return the image placeholder that vLLM's processor expands.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return "<image>"
        raise ValueError("Only image modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the NVLM-D model."""
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        config = validate_config(hf_config, text_neuron_config, encoder_neuron_config)
        check_engine_config(
            _current_vllm_config(),
            hf_config,
            encoder_neuron_config,
            rope_limit=config.text_config.default_rope_max_positions,
        )
        from .model import NVLMDModel

        return NVLMDModel(config)


def validate_config(
    hf_config: Any,
    text_neuron_config: NeuronConfig | None,
    encoder_neuron_config: EncoderNeuronConfig | None,
):
    """Parse the configs and reject the settings that this model does not implement.

    Without the quantization check, a typo in the quantization string would
    build the BF16 model. The model needs an encoder config, because the
    runner sizes the encoder cache and compiles the vision tower from it, and
    the tower runs one 448x448 tile in each attention block.

    Returns:
        The ``NVLMDConfig``.

    Raises:
        ValueError: For each setting that the implementation does not cover.
    """
    quantization = text_neuron_config.quantization if text_neuron_config else None
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported for NVLM-D. The "
            "checkpoint is BF16. Remove the quantization setting."
        )
    from .config import NVLMDConfig, split_hf_config

    top, text_dict, _ = split_hf_config(hf_config)
    if top.get("quantization_config") or text_dict.get("quantization_config"):
        raise ValueError(
            "NVLM-D on Neuron does not support quantized checkpoints. The config "
            "has a quantization_config. Use the BF16 checkpoint."
        )
    config = NVLMDConfig.from_configs(
        hf_config,
        text_neuron_config=text_neuron_config,
        encoder_neuron_config=encoder_neuron_config,
    )
    if config.ps_version != "v2":
        raise ValueError(
            f"ps_version {config.ps_version!r} is not supported. NVLM-D on Neuron "
            "implements the pixel shuffle 'v2'."
        )
    if config.select_layer != -1:
        raise ValueError(
            f"select_layer {config.select_layer} is not supported. NVLM-D on "
            "Neuron uses the output of the last vision layer (-1)."
        )

    text, vision = config.text_config, config.vision_config
    if text.rope_type not in ("default", "dynamic"):
        raise ValueError(
            f"RoPE type {text.rope_type!r} is not supported for NVLM-D. Supported "
            "types are 'default' and 'dynamic' (within max_position_embeddings)."
        )
    if text.use_sliding_window:
        raise ValueError(
            "NVLM-D on Neuron has no sliding-window attention. The llm_config "
            "sets use_sliding_window. Use a checkpoint with full attention."
        )
    if text.hidden_act != "silu":
        raise ValueError(
            f"The text hidden_act {text.hidden_act!r} is not supported. NVLM-D on "
            "Neuron implements 'silu'."
        )
    if text.tie_word_embeddings:
        raise ValueError(
            "NVLM-D on Neuron loads an untied lm_head (language_model.lm_head). "
            "The config ties the word embeddings."
        )
    if vision.hidden_act != "gelu" or vision.norm_type != "rms_norm":
        raise ValueError(
            f"The vision hidden_act {vision.hidden_act!r} with norm_type "
            f"{vision.norm_type!r} is not supported. NVLM-D on Neuron implements "
            "'gelu' with 'rms_norm'."
        )
    if vision.qkv_bias:
        raise ValueError(
            "The vision config sets qkv_bias. NVLM-D on Neuron implements the "
            "vision QKV projection without a bias."
        )
    if not vision.qk_normalization:
        raise ValueError(
            "The vision config turns qk_normalization off. NVLM-D on Neuron "
            "implements the InternViT QK RMSNorm."
        )
    if (vision.image_size, vision.patch_size) != (448, 14):
        raise ValueError(
            f"The tile size {vision.image_size} with patch size "
            f"{vision.patch_size} is not supported. NVLM-D on Neuron needs "
            "448x448 tiles of 14x14 patches (1024 patches)."
        )
    if vision.downsample_ratio != 0.5:
        raise ValueError(
            f"downsample_ratio {vision.downsample_ratio} is not supported. NVLM-D "
            "on Neuron implements the pixel shuffle with ratio 0.5."
        )

    if encoder_neuron_config is None:
        raise ValueError(
            "NVLM-D needs encoder_neuron_config in additional_config, for example "
            f"{EXAMPLE_ENCODER_CONFIG}."
        )
    if encoder_neuron_config.mm_encoder_only or (
        encoder_neuron_config.mm_language_model_only
    ):
        raise ValueError(
            "NVLM-D on Neuron runs the vision tower and the text decoder in one "
            "engine. Remove mm_encoder_only and mm_language_model_only."
        )
    if encoder_neuron_config.encoder_graph_shapes:
        raise ValueError(
            "NVLM-D on Neuron uses one attention block size. Set "
            "num_encoder_input_buckets and encoder_attention_block_size, not "
            "encoder_graph_shapes."
        )
    block_size = encoder_neuron_config.encoder_attention_block_size
    if block_size < MIN_ENCODER_BLOCK_SIZE or block_size % ENCODER_BLOCK_ALIGN:
        raise ValueError(
            f"encoder_attention_block_size is {block_size}. NVLM-D puts one tile "
            f"of {TILE_ROWS} rows in each attention block. Use a multiple of "
            f"{ENCODER_BLOCK_ALIGN} of at least {MIN_ENCODER_BLOCK_SIZE}, for "
            f"example {EXAMPLE_ENCODER_CONFIG}."
        )
    if not encoder_neuron_config.num_encoder_input_buckets:
        raise ValueError(
            "encoder_neuron_config has no num_encoder_input_buckets. Set the "
            f"buckets in raw rows, for example {EXAMPLE_ENCODER_CONFIG}."
        )
    return config


def _get(config: Any, name: str, default: Any) -> Any:
    """Read ``name`` from an HF config object or a dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)
