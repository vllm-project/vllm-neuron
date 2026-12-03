# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the ERNIE 4.5 VL MoE text decoder.

The registered class for the checkpoint architecture
``Ernie4_5_VLMoeForConditionalGeneration``. It validates the configuration
and builds the BF16 text decoder of ``model.py``. The vision encoder and the
resampler are not implemented, so vLLM serves the checkpoint as a text model.
"""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    kv_segment_size_buckets: list[int] | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on (``kv_segment_size_buckets`` set), a prefill
    chunk attends to the KV cache of the earlier chunks. With it off, the
    prefill attention sees only the tokens of the current step. A prompt must
    then prefill in one step, so the token budget of a step must hold
    ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(1024, 8192, [1024])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or set "
            "kv_segment_size_buckets in neuron_config."
        )


def _check_vllm_prefill_config(neuron_config: NeuronConfig | None) -> None:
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
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )


def _rope_type(hf_config: PretrainedConfig) -> str | None:
    """Return the RoPE type of the config, or None when it sets none."""
    for name in ("rope_parameters", "rope_scaling"):
        params = getattr(hf_config, name, None)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type"))
    return None


class Ernie4_5_VLMoeForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not declare vLLM's multimodal interface, so vLLM creates no
    multimodal config for the model. The Neuron model runner builds the model
    through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder.

        The plugin's platform adds an ``encoder_neuron_config`` to every
        engine whose HF config has a ``vision_config``, and Model Runner V1
        then passes it with the text config as ``text_neuron_config``. The
        text decoder builds no encoder, so it does not use the encoder
        config. Model Runner V2 and a model without a ``vision_config`` make
        the positional call.

        Example:
            >>> model = Ernie4_5_VLMoeForConditionalGeneration.from_configs(
            ...     hf_config,
            ...     text_neuron_config=neuron_config,
            ...     encoder_neuron_config=encoder_neuron_config,
            ... )  # doctest: +SKIP
        """
        if neuron_config is not None and text_neuron_config is not None:
            raise ValueError(
                "from_configs got both neuron_config and text_neuron_config. "
                "Give only one of them."
            )
        if encoder_neuron_config is not None:
            logger.info(
                "ERNIE 4.5 VL MoE in this folder has no vision encoder; the "
                "encoder_neuron_config is not used."
            )
        if text_neuron_config is not None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        _check_vllm_prefill_config(neuron_config)

        from .model import Ernie4_5_VLMoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop at construction if the config is not supported."""
        dtype = getattr(hf_config, "dtype", None) or getattr(
            hf_config, "torch_dtype", None
        )
        if dtype is not None and dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"ERNIE 4.5 VL MoE on Neuron supports bfloat16 checkpoints only, "
                f"but the config has dtype {dtype!r}."
            )
        quant = getattr(hf_config, "quantization_config", None)
        if quant:
            raise ValueError(
                "ERNIE 4.5 VL MoE on Neuron supports the BF16 checkpoint only, "
                f"but the config has quantization_config {quant!r}."
            )
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for ERNIE 4.5 "
                "VL MoE. Use None or 'bf16'. The checkpoint is BF16."
            )
        if not getattr(hf_config, "rope_3d", True):
            raise ValueError(
                "ERNIE 4.5 VL MoE on Neuron needs rope_3d=True. For a text "
                "token, the 3D RoPE of the checkpoint then equals 1D RoPE."
            )
        rope_type = _rope_type(hf_config)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"ERNIE 4.5 VL MoE on Neuron supports the default RoPE only, but "
                f"the config has RoPE type {rope_type!r}."
            )
        if getattr(hf_config, "use_bias", False):
            raise ValueError(
                "ERNIE 4.5 VL MoE on Neuron supports projections without bias "
                "only, but the config sets use_bias."
            )
