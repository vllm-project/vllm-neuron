# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for GPT-2 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import GPT2Config

# The activations that equal GELU with the tanh approximation.
_SUPPORTED_ACTS = ("gelu_new", "gelu_pytorch_tanh", "gelu_fast")


def _tp_size() -> int:
    """Return the tensor-parallel degree, or 1 before vLLM sets the TP group."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group().world_size
    except Exception:
        return 1


def check_prefill_fits_one_step(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
) -> None:
    """Reject a scheduler setup that can split a prompt without segmented prefill.

    The prefill path without segmented prefill attends only to the tokens of
    the current step. When ``max_num_batched_tokens`` is smaller than
    ``max_model_len``, vLLM can prefill one prompt in more than one step, and a
    later step would then ignore the tokens of the earlier steps. Segmented
    prefill reads those tokens from the KV cache, so that setup is valid.

    Raises:
        ValueError: If a prompt can need more than one prefill step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(1024, 1024, segmented_prefill=False)
        >>> check_prefill_fits_one_step(512, 1024, segmented_prefill=True)
    """
    if max_num_batched_tokens >= max_model_len or segmented_prefill:
        return
    raise ValueError(
        f"GPT-2 with max_num_batched_tokens={max_num_batched_tokens} below "
        f"max_model_len={max_model_len} needs segmented prefill: a prompt "
        "longer than max_num_batched_tokens prefills in more than one step, "
        "and without segmented prefill a later step does not attend to the "
        "tokens of the earlier steps. Set max_num_batched_tokens to "
        "max_model_len."
    )


def check_engine_config(max_position_embeddings: int) -> None:
    """Check the engine settings that the model depends on.

    Three settings of the engine being built matter here: the model length
    (the learned position table has ``max_position_embeddings`` rows, so a
    longer model length has no positions), the KV cache dtype (the model writes
    and reads a BF16 cache only, so it rejects an FP8 cache) and the prefill
    steps (``check_prefill_fits_one_step``). The engine builds the model inside
    vLLM's config context. Outside that context (for example a unit test that
    builds the model directly) there is no engine, so there is nothing to
    check.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return
    max_model_len = vllm_config.model_config.max_model_len
    if max_model_len > max_position_embeddings:
        raise ValueError(
            f"GPT-2 with max_model_len={max_model_len} is not supported: the "
            f"learned position table has {max_position_embeddings} rows. Set "
            f"max_model_len to {max_position_embeddings} or less."
        )
    cache_dtype = vllm_config.cache_config.cache_dtype
    if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
        raise ValueError(
            f"GPT-2 does not support kv_cache_dtype={cache_dtype!r}. "
            "Use the default kv_cache_dtype."
        )
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    neuron_config = (vllm_config.additional_config or {}).get("neuron_config") or {}
    check_prefill_fits_one_step(
        max_num_batched_tokens,
        max_model_len,
        segmented_prefill_enabled(
            neuron_config, max_num_batched_tokens, max_model_len, cache_dtype
        ),
    )


class GPT2LMHeadModel(nn.Module):
    """Factory that validates config and selects the GPT-2 implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The factory stores the selected implementation and delegates forward() calls to it.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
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
        """Delegate forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create model from configs. Returns the selected implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config and the engine settings, then make the model."""
        config = cls._validate_config(hf_config, neuron_config, tp_size=_tp_size())
        check_engine_config(config.max_position_embeddings)

        from .model import GPT2LMHeadModel as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        tp_size: int = 1,
    ) -> GPT2Config:
        """Validate that the configuration is supported. Return the parsed config.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives a shape mismatch deep in the kernels, or
        wrong outputs.
        """
        config = GPT2Config.from_configs(hf_config, neuron_config)

        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"GPT-2 on Neuron supports only the bfloat16 model dtype, "
                f"got {config.torch_dtype}. Set --dtype bfloat16."
            )
        if config.hidden_act not in _SUPPORTED_ACTS:
            raise ValueError(
                f"GPT-2 activation {config.hidden_act!r} is not supported. "
                f"Use one of {_SUPPORTED_ACTS}."
            )
        if config.scale_attn_by_inverse_layer_idx:
            raise ValueError(
                "scale_attn_by_inverse_layer_idx=True is not supported. "
                "Use a checkpoint with the standard 1/sqrt(head_dim) scale."
            )
        if not config.scale_attn_weights:
            raise ValueError(
                "scale_attn_weights=False is not supported. "
                "Use a checkpoint with the standard 1/sqrt(head_dim) scale."
            )
        if config.add_cross_attention:
            raise ValueError(
                "add_cross_attention=True is not supported. "
                "Use a decoder-only GPT-2 checkpoint."
            )
        if not config.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=False is not supported. The LM head of "
                "this implementation is the token embedding (wte)."
            )
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({config.hidden_size}) does not divide by "
                f"num_attention_heads ({config.num_attention_heads})."
            )
        heads = config.num_attention_heads
        if heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({heads}) does not divide by the "
                f"tensor-parallel degree ({tp_size}). Use a TP degree that divides it."
            )
        heads_per_rank = heads // tp_size
        if heads_per_rank % 2 != 0:
            raise ValueError(
                f"Heads per rank ({heads_per_rank}) is odd. This implementation "
                f"supports only an even head count per rank. Use a TP degree "
                f"that gives an even head count per rank."
            )
        if config.intermediate_size % tp_size != 0:
            raise ValueError(
                f"intermediate_size ({config.intermediate_size}) does not divide by "
                f"the tensor-parallel degree ({tp_size}). Use a TP degree that divides it."
            )
        return config
