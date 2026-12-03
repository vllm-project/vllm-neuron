# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Bee (``BeeForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it in
every process that loads the plugin. This class keeps the vLLM multimodal
processor of that class (``LlavaNextMultiModalProcessor`` with
``BeeProcessingInfo``: the anyres image preprocessing of the checkpoint's HF
processor and the expansion of the ``<image>`` placeholder), and it declares
vLLM's multimodal interface, so that the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Qwen3 text decoder and ``encoder_neuron_config``
for the SigLIP vision tower.

One encoder attention block holds one 384 x 384 tile (729 rows), so the encoder
buckets count rows and a bucket of ``k * 729`` rows holds ``k`` tiles. One
encoder-cache block also holds 729 rows: the plugin's default for a model
without a custom cache layout.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
from vllm.model_executor.models.bee import BeeDummyInputsBuilder, BeeProcessingInfo
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.llava_next import LlavaNextMultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .anyres import max_tiles_per_image

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [2916, 29160], '
    '"encoder_attention_block_size": 729, "tp_size": 16}'
)

#: Neuron component data-parallel fields that this model does not implement.
_COMPONENT_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read a field from an HF config that is a dict or a ``PretrainedConfig``."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def tokens_per_tile(hf_config: Any) -> int:
    """Return the vision tokens of one tile: ``(image_size // patch_size) ** 2``."""
    vision = _cfg_get(hf_config, "vision_config")
    return (
        _cfg_get(vision, "image_size", 384) // _cfg_get(vision, "patch_size", 14)
    ) ** 2


def check_tp_degree(hf_config: Any, tp: int) -> None:
    """Reject a TP degree that does not split the text attention heads.

    Each rank holds ``num_attention_heads / tp`` Q heads. Each rank holds
    ``num_key_value_heads / tp`` KV heads, or one KV head that ``tp /
    num_key_value_heads`` ranks share.

    Raises:
        ValueError: The TP degree does not divide the Q heads, or neither
            divides nor is a multiple of the KV heads.

    Example:
        >>> check_tp_degree({"text_config": {"num_attention_heads": 32,
        ...                                  "num_key_value_heads": 8}}, 16)
    """
    text = _cfg_get(hf_config, "text_config")
    heads = _cfg_get(text, "num_attention_heads", 32)
    kv_heads = _cfg_get(text, "num_key_value_heads", 8)
    if heads % tp != 0 or (tp % kv_heads != 0 and kv_heads % tp != 0):
        raise ValueError(
            f"TP {tp} does not split the {heads} Q heads and {kv_heads} KV heads "
            "of the text decoder. Use a TP degree that divides the Q heads and "
            "divides, or is a multiple of, the KV heads."
        )


def check_prefill(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
    enable_prefix_caching: bool,
) -> None:
    """Reject the settings under which a prefill would miss cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks (``NF.segmented_attention``). With it off, the prefill
    attention sees only the tokens of the current step. A prompt must then
    prefill in one step, and a prefix-cache hit, which skips the cached prefix,
    is not allowed.

    Raises:
        ValueError: Segmented prefill is off, and ``max_num_batched_tokens`` is
            smaller than ``max_model_len`` or prefix caching is on.

    Example:
        >>> check_prefill(8192, 8192, False, False)
    """
    if segmented_prefill:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set --max-num-batched-tokens to --max-model-len, or set "
            "kv_segment_size_buckets in the neuron_config."
        )
    if enable_prefix_caching:
        raise ValueError(
            "Prefix caching needs segmented prefill on Bee: without it, a prefill "
            "after a prefix-cache hit would not attend to the cached prefix. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A CPU test worker can have a default
    config without a model config, and the prefill checks are then skipped.

    Raises:
        ValueError: The KV cache dtype is not BF16, speculative decoding or
            decode context parallelism is set, or a prefill would miss cached
            context.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"Bee on Neuron keeps the KV cache in BF16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("Bee on Neuron does not support speculative decoding.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    if dcp != 1:
        raise ValueError(
            f"Bee on Neuron does not support decode context parallelism "
            f"(decode_context_parallel_size={dcp})."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    neuron_config_dict = (getattr(vllm_config, "additional_config", None) or {}).get(
        "neuron_config"
    ) or {}
    check_prefill(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        segmented_prefill_enabled(
            neuron_config_dict,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            cache_dtype,
        ),
        bool(getattr(cache_config, "enable_prefix_caching", False)),
    )


def _current_vllm_config() -> Any:
    """Return the vLLM config of this process, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


@MULTIMODAL_REGISTRY.register_processor(
    LlavaNextMultiModalProcessor,
    info=BeeProcessingInfo,
    dummy_inputs=BeeDummyInputsBuilder,
)
class BeeForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the Bee model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
    """

    # The same value as vLLM's own class: the processor normalizes on the host.
    supports_mm_device_do_normalize: ClassVar[bool] = False

    def __init__(
        self,
        hf_config: Any = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward pass to the built model."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return the image placeholder of the chat template, as vLLM's class does.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return "<image>"
        raise ValueError("Bee on Neuron supports the image modality only.")

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the Bee model."""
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
        from vllm.distributed.parallel_state import get_tp_group

        cls._validate_config(hf_config, text_neuron_config, encoder_neuron_config)
        check_tp_degree(hf_config, get_tp_group().world_size)
        check_engine_config(_current_vllm_config())
        from .model import BeeForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        """Reject the settings that this model does not implement.

        The text and vision config checks (activation, sliding window, RoPE
        type, feature layer and strategy) run in ``config.py``.

        Raises:
            ValueError: A quantization, a missing or unsupported encoder
                config, or a Neuron feature that this model does not implement.
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Bee. Use None "
                "or 'bf16'."
            )
        if _cfg_get(hf_config, "quantization_config", None):
            raise ValueError(
                "Bee on Neuron does not support quantized checkpoints. The config "
                "has a quantization_config. Use the BF16 checkpoint."
            )
        if _cfg_get(hf_config, "vision_config", None) is None:
            raise ValueError(
                "The config has no vision_config. Bee needs the SigLIP vision "
                "tower config."
            )
        if text_neuron_config is not None:
            for name in _COMPONENT_DP_FIELDS:
                value = getattr(text_neuron_config, name, 1) or 1
                if value != 1:
                    raise ValueError(
                        f"Bee on Neuron does not support {name}={value}. Set it to 1."
                    )
            for name in (
                "fp8_packed_kv",
                "gk_decode",
                "enable_decode_sequence_parallel",
            ):
                if getattr(text_neuron_config, name, False):
                    raise ValueError(
                        f"Bee on Neuron does not support {name}. Remove it from the "
                        "neuron_config."
                    )

        if encoder_neuron_config is None:
            raise ValueError(
                "Bee needs an encoder config. Set additional_config"
                f"['encoder_neuron_config'], for example {EXAMPLE_ENCODER_CONFIG}."
            )
        cls._validate_encoder_config(hf_config, encoder_neuron_config)

    @classmethod
    def _validate_encoder_config(cls, hf_config: Any, enc: EncoderNeuronConfig) -> None:
        """Reject the vision encoder settings that this model does not implement."""
        if enc.mm_encoder_only or enc.mm_language_model_only:
            raise ValueError(
                "Bee on Neuron runs the vision tower and the text decoder in one "
                "engine. Remove mm_encoder_only and mm_language_model_only."
            )
        if enc.encoder_graph_shapes:
            raise ValueError(
                "Bee on Neuron does not use encoder_graph_shapes. Set "
                f"num_encoder_input_buckets, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if enc.dp_size != 1:
            raise ValueError(
                f"Bee on Neuron shards the vision tower over the encoder TP group "
                f"and does not support encoder dp_size {enc.dp_size}. Set tp_size "
                f"to the TP degree, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        tpt = tokens_per_tile(hf_config)
        if enc.encoder_attention_block_size != tpt:
            raise ValueError(
                f"encoder_attention_block_size is {enc.encoder_attention_block_size}. "
                f"Bee needs one tile in each attention block. Set "
                f"encoder_attention_block_size to {tpt}."
            )
        if enc.encoder_cache_block_size not in (None, tpt):
            raise ValueError(
                f"Bee stores the image rows in encoder-cache blocks of {tpt} rows. "
                "Remove encoder_cache_block_size from encoder_neuron_config."
            )
        buckets = enc.num_encoder_input_buckets or []
        if not buckets:
            raise ValueError(
                "num_encoder_input_buckets is empty. Set the encoder buckets, for "
                f"example {EXAMPLE_ENCODER_CONFIG}."
            )
        for bucket in buckets:
            if bucket % tpt != 0:
                raise ValueError(
                    f"Encoder bucket {bucket} is not a multiple of {tpt}. Set each "
                    f"value in num_encoder_input_buckets to a multiple of {tpt}."
                )
        vision = _cfg_get(hf_config, "vision_config")
        pinpoints = _cfg_get(hf_config, "image_grid_pinpoints", None) or []
        if pinpoints:
            needed = max_tiles_per_image(
                [list(p) for p in pinpoints], _cfg_get(vision, "image_size", 384)
            )
            if max(buckets) // tpt < needed:
                raise ValueError(
                    f"The largest encoder bucket ({max(buckets)}) holds "
                    f"{max(buckets) // tpt} tiles, but one image can need {needed}. "
                    f"Add a bucket of at least {needed * tpt} rows, for example "
                    f"{EXAMPLE_ENCODER_CONFIG}."
                )
