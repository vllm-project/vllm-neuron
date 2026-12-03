# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for dots.ocr (``DotsOCRForCausalLM``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it in
every process that loads the plugin. This class keeps the vLLM multimodal
processor of that class (``Qwen2VLMultiModalProcessor`` with
``DotsOCRProcessingInfo``: the image resize and the expansion of the
``<|imgpad|>`` placeholder), and it declares the vLLM multimodal interface, so
that the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Qwen2 text stack and ``encoder_neuron_config``
for the vision tower.
"""

import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.dots_ocr import (
    DotsOCRDummyInputsBuilder,
    DotsOCRProcessingInfo,
)
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsMaxPixels,
    SupportsSpatialMerge,
)
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [2048], '
    '"encoder_attention_block_size": 2048, "tp_size": 2}'
)


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def check_prefill_chunking(
    neuron_config_dict: dict,
    max_num_batched_tokens: int,
    max_model_len: int,
    cache_dtype: str | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks (``NF.segmented_attention``). With it off, the prefill
    attention sees only the tokens of the current step, so a prompt must
    prefill in one step. ``segmented_prefill_enabled`` is the decision of the
    plugin's model runner.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking({}, 2048, 2048, "auto")  # one-step prefill
        >>> check_prefill_chunking({}, 1024, 2048, "auto")  # segmented prefill
    """
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    if max_num_batched_tokens >= max_model_len:
        return
    if segmented_prefill_enabled(
        neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
    ):
        return
    raise ValueError(
        f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
        f"max_model_len ({max_model_len}), but segmented prefill is off. A "
        "prefill chunk would not attend to the earlier chunks of its prompt. "
        "Set max_num_batched_tokens to max_model_len, or set "
        "kv_segment_size_buckets in neuron_config."
    )


def _check_vllm_prefill_config() -> None:
    """Run ``check_prefill_chunking`` on the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the check does not apply.
    ``get_current_vllm_config`` raises ``AssertionError`` in that case.
    """
    from vllm.config import get_current_vllm_config

    try:
        vllm_config = get_current_vllm_config()
    except AssertionError:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    additional = getattr(vllm_config, "additional_config", None) or {}
    check_prefill_chunking(
        additional.get("neuron_config") or {},
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        vllm_config.cache_config.cache_dtype,
    )


# The processor registration is the same as in vLLM's dots.ocr model.
@MULTIMODAL_REGISTRY.register_processor(
    Qwen2VLMultiModalProcessor,
    info=DotsOCRProcessingInfo,
    dummy_inputs=DotsOCRDummyInputsBuilder,
)
class DotsOCRForCausalLM(
    nn.Module,
    SupportsMultiModal,
    SupportsSpatialMerge,
    SupportsMaxPixels,
    SupportsEncoderBudget,
):
    """Factory that validates the configs and builds the dots.ocr model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model.

    The model needs an encoder config
    (``additional_config["encoder_neuron_config"]``): the runner sizes the
    on-device encoder cache and compiles the vision tower from it.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config,
            text_neuron_config if text_neuron_config is not None else neuron_config,
            encoder_neuron_config,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Send the forward pass to the built implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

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
        """Return the image placeholder of vLLM's dots.ocr class."""
        if modality.startswith("image"):
            return "<|img|><|imgpad|><|endofimg|>"
        return None

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Validate the configs and return the dots.ocr model.

        The runner calls ``from_configs(hf_config, neuron_config)`` for a text
        model. For a multimodal model, it calls the function with the
        ``text_neuron_config`` and ``encoder_neuron_config`` keywords.
        """
        return cls._select_implementation(
            hf_config,
            text_neuron_config if text_neuron_config is not None else neuron_config,
            encoder_neuron_config,
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config, encoder_neuron_config)
        _check_vllm_prefill_config()

        from .model import DotsOCRForCausalLM as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    # -- Encoder interfaces ---------------------------------------------------

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        """Return the raw patches that merge into one image token (2x2 = 4)."""
        vision_config = _get(hf_config, "vision_config")
        return _get(vision_config, "spatial_merge_size", 2) ** 2

    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        """Return the merged image tokens of the largest encoder bucket."""
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets) // cls.get_vision_token_merge_factor(hf_config)

    @classmethod
    def get_max_encoder_blocks_per_request(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        """Return the encoder cache blocks that the largest bucket needs."""
        from vllm_neuron.utils.mm_utils import get_encoder_cache_block_size

        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return 0
        merge_factor = cls.get_vision_token_merge_factor(hf_config)
        max_bucket = max(buckets)
        if max_bucket % merge_factor != 0:
            raise ValueError(
                f"The largest encoder bucket ({max_bucket}) is not divisible by "
                f"the merge factor ({merge_factor}). Use a divisible bucket."
            )
        cache_block_size = get_encoder_cache_block_size(
            hf_config, encoder_neuron_config
        )
        return math.ceil((max_bucket // merge_factor) / cache_block_size)

    @classmethod
    def get_max_pixels_token_count(
        cls, hf_config: PretrainedConfig, max_pixels: int
    ) -> int:
        """Return the raw patch count of an image with ``max_pixels`` pixels."""
        patch_size = _get(_get(hf_config, "vision_config"), "patch_size", 14)
        return max_pixels // (patch_size**2)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> None:
        """Reject the configurations that this model does not implement.

        Stop at construction with a clear error. An unsupported config otherwise
        gives a shape mismatch in the kernels or incorrect logits.
        """
        # Only the BF16 dense variant is implemented.
        torch_dtype = _get(hf_config, "torch_dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"dots.ocr on Neuron supports bfloat16 only. The config has "
                f"{torch_dtype!r}. Use the bfloat16 checkpoint."
            )
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for dots.ocr. "
                "Use None or 'bf16'."
            )

        # The attention has no sliding-window path. The dots.ocr config sets
        # use_sliding_window=False, so all layers use full attention.
        if _get(hf_config, "use_sliding_window", False):
            raise ValueError(
                "dots.ocr on Neuron does not support use_sliding_window=True. "
                "Set use_sliding_window to false in the model config."
            )

        # The rotary embedding uses rope_theta only.
        rope_scaling = _get(hf_config, "rope_scaling")
        if rope_scaling and rope_scaling.get(
            "rope_type", rope_scaling.get("type", "default")
        ) not in ("default", None):
            raise ValueError(
                f"dots.ocr on Neuron supports default RoPE only. The config has "
                f"rope_scaling={rope_scaling!r}. Remove rope_scaling from the config."
            )

        # The load mapping reads q/k/v biases. A config without them cannot load.
        if not _get(hf_config, "attention_bias", True):
            raise ValueError(
                "dots.ocr on Neuron needs attention_bias=True, because the Qwen2 "
                "text stack has a bias on Q, K and V. Use the original checkpoint."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"dots.ocr on Neuron supports hidden_act='silu' only. The config "
                f"has {hidden_act!r}."
            )

        if encoder_neuron_config is None:
            raise ValueError(
                "dots.ocr needs encoder_neuron_config in additional_config, for "
                f"example {EXAMPLE_ENCODER_CONFIG}. The runner sizes the encoder "
                "cache and compiles the vision tower from it."
            )
        cls._validate_encoder_config(hf_config, encoder_neuron_config)

    @classmethod
    def _validate_encoder_config(
        cls, hf_config: PretrainedConfig, enc: EncoderNeuronConfig
    ) -> None:
        """Reject the vision encoder settings that this model does not implement."""
        if enc.mm_encoder_only or enc.mm_language_model_only:
            raise ValueError(
                "dots.ocr runs the vision tower and the text stack in one "
                "engine. Remove mm_encoder_only and mm_language_model_only from "
                "encoder_neuron_config."
            )
        if len(enc.get_attention_block_sizes()) != 1:
            raise ValueError(
                "dots.ocr supports one encoder attention block size. Set "
                "num_encoder_input_buckets and encoder_attention_block_size, for "
                f"example {EXAMPLE_ENCODER_CONFIG}."
            )
        if not enc.num_encoder_input_buckets:
            raise ValueError(
                "dots.ocr needs num_encoder_input_buckets in encoder_neuron_config, "
                f"for example {EXAMPLE_ENCODER_CONFIG}."
            )
        merge_factor = cls.get_vision_token_merge_factor(hf_config)
        if enc.encoder_attention_block_size % merge_factor != 0:
            raise ValueError(
                f"encoder_attention_block_size ({enc.encoder_attention_block_size}) "
                f"must be divisible by the merge factor ({merge_factor})."
            )
        if enc.encoder_cache_block_size is not None:
            raise ValueError(
                "The plugin sizes the encoder-cache block of this model from "
                "encoder_attention_block_size and does not read "
                "encoder_cache_block_size. Remove encoder_cache_block_size from "
                "encoder_neuron_config."
            )
