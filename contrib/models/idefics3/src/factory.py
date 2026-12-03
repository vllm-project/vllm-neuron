# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Idefics3 (``Idefics3ForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships
its own class for the same architecture string, and the registration replaces
it in every process that loads the plugin. This class keeps the vLLM
multimodal processor of that upstream class (the ``<image>`` expansion into
the tile tokens, and the dummy inputs), and it declares the vLLM multimodal
interface, so that the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the text decoder and ``encoder_neuron_config`` for
the vision encoder. The ``num_encoder_input_buckets`` of the encoder config
count raw patches: one 364 x 364 tile has 676 patches.
"""

import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.idefics3 import (
    Idefics3DummyInputsBuilder,
    Idefics3MultiModalProcessor,
    Idefics3ProcessingInfo,
)
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsSpatialMerge,
)
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [5408], "encoder_attention_block_size": 676, '
    '"tp_size": 4, "dp_size": 4}'
)


def _patches_per_tile(hf_config: PretrainedConfig) -> int:
    vc = hf_config.vision_config
    return (vc.image_size // vc.patch_size) ** 2


def _merged_tokens_per_tile(hf_config: PretrainedConfig) -> int:
    return _patches_per_tile(hf_config) // (hf_config.scale_factor**2)


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    neuron_config_dict: dict,
    cache_dtype: str | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks. With it off, the prefill attention sees only the tokens of
    the current step, so a prompt must prefill in one step: the token budget
    of a step must hold ``max_model_len`` tokens. The plugin decides whether
    segmented prefill is on (``segmented_prefill_enabled``).

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(2048, 2048, {}, "auto")  # one-step prefill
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
        f"max_model_len ({max_model_len}), but segmented prefill is off (cache "
        f"dtype {cache_dtype!r}). A prefill chunk would not attend to the earlier "
        "chunks of its prompt. Set max_num_batched_tokens to max_model_len or "
        "larger, or set kv_segment_size_buckets in neuron_config."
    )


def check_kv_cache_dtype(cache_dtype: str | None) -> None:
    """Reject a KV cache dtype other than the served BF16.

    The attention writes and reads the KV cache without quantization scales,
    so an FP8 KV cache would store unscaled values.

    Raises:
        ValueError: If ``cache_dtype`` is set and is not ``auto`` or
            ``bfloat16``.

    Example:
        >>> check_kv_cache_dtype("auto")
    """
    if cache_dtype not in (None, "auto", "bfloat16"):
        raise ValueError(
            f"Idefics3 on Neuron does not support the KV cache dtype "
            f"{cache_dtype!r}. Remove --kv-cache-dtype to use the BF16 cache."
        )


def _check_vllm_config() -> None:
    """Check the served dtype, the KV cache dtype and the prefill chunking.

    The checks read the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return
    served_dtype = vllm_config.model_config.dtype
    if served_dtype != torch.bfloat16:
        raise ValueError(
            f"Idefics3 on Neuron supports only the bfloat16 served dtype, not "
            f"{served_dtype}. Set --dtype bfloat16."
        )
    check_kv_cache_dtype(vllm_config.cache_config.cache_dtype)
    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    check_prefill_chunking(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.model_config.max_model_len,
        neuron_config_dict,
        vllm_config.cache_config.cache_dtype,
    )


@MULTIMODAL_REGISTRY.register_processor(
    Idefics3MultiModalProcessor,
    info=Idefics3ProcessingInfo,
    dummy_inputs=Idefics3DummyInputsBuilder,
)
class Idefics3ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsSpatialMerge,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
):
    """Factory that validates the configs and builds the Idefics3 model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.

    Example:
        >>> model = Idefics3ForConditionalGeneration.from_configs(
        ...     hf_config, text_neuron_config, encoder_neuron_config
        ... )  # doctest: +SKIP
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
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
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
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
        """Return the chat placeholder of an image, as vLLM's own class does.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return "<image>"
        raise ValueError("Only image modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Validate the configs and return the Idefics3 model."""
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config, encoder_neuron_config)
        _check_vllm_config()

        from .model import Idefics3ForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    # ── Encoder layout (SupportsSpatialMerge and the budget interfaces) ──
    # vLLM Neuron 0.32 calls these hooks only for the models of its own
    # registry (vllm_neuron/model/registry.py). For this contrib class it uses
    # its defaults: a merge factor of 1, no cap on the encoder budget, and
    # cache blocks of encoder_attention_block_size rows (676).

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        """Return the raw patch count that gives one image embedding (4)."""
        return hf_config.scale_factor**2

    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        """Return the image embeddings that the largest encoder bucket gives."""
        # The buckets count raw patches. merge_factor raw patches give one
        # image embedding.
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets) // cls.get_vision_token_merge_factor(hf_config)

    @classmethod
    def get_encoder_cache_block_size(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        """Return the cache block size. The default is one tile (169 rows)."""
        # Each tile gives 169 embeddings, so a block of 169 rows packs with no
        # padding. embed_multimodal fills the blocks of an image in order, so
        # it takes the block size of the cache it gets, whatever its value.
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return _merged_tokens_per_tile(hf_config)
        if block_size < 1:
            raise ValueError(
                f"encoder_cache_block_size is {block_size}. Set it to 1 or more."
            )
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
        encoder_cache_size: int,
    ) -> int:
        """Return the cache block count for an encoder-cache token budget."""
        block_size = cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)
        return math.ceil(encoder_cache_size / block_size)

    # ── Validation ───────────────────────────────────────────────────────

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        """Reject the settings that this model does not implement.

        Without the quantization check, a typo in the quantization string
        would build the BF16 model and give a wrong baseline. The vision path
        holds one 676-patch tile in each attention block, so the encoder
        config must give patch buckets and that block size. The text and
        vision config checks (activation, bias, RoPE type, patch geometry) run
        in ``config.py``.
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Idefics3. "
                "Use None or 'bf16'."
            )
        if encoder_neuron_config is None or not (
            encoder_neuron_config.num_encoder_input_buckets
        ):
            raise ValueError(
                "Idefics3 needs encoder_neuron_config with "
                "num_encoder_input_buckets (raw patch counts) in "
                f"additional_config, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.encoder_graph_shapes:
            raise ValueError(
                "Idefics3 does not support encoder_graph_shapes. Set "
                "num_encoder_input_buckets and encoder_attention_block_size "
                f"instead, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        patches = _patches_per_tile(hf_config)
        if encoder_neuron_config.encoder_attention_block_size != patches:
            raise ValueError(
                "Idefics3 holds one tile in each encoder attention block. Set "
                f"encoder_attention_block_size to {patches} (one "
                f"{hf_config.vision_config.image_size} x "
                f"{hf_config.vision_config.image_size} tile), not "
                f"{encoder_neuron_config.encoder_attention_block_size}."
            )
        too_small = [
            b for b in encoder_neuron_config.num_encoder_input_buckets if b < patches
        ]
        if too_small:
            raise ValueError(
                f"The encoder buckets {too_small} hold less than one tile "
                f"({patches} patches). Use buckets of at least {patches} patches."
            )
        if encoder_neuron_config.mm_encoder_only or (
            encoder_neuron_config.mm_language_model_only
        ):
            raise ValueError(
                "Idefics3 runs the vision encoder and the text decoder in one "
                "engine. Remove mm_encoder_only and mm_language_model_only."
            )
