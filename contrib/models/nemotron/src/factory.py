# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Nemotron model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config, name, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def check_tensor_parallel_size(
    tp_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    intermediate_size: int,
    vocab_size: int,
) -> None:
    """Reject a TP size that the head, MLP and vocabulary sharding cannot split.

    Each rank holds ``num_attention_heads / tp_size`` query heads. Below
    ``num_key_value_heads`` ranks, each rank holds ``num_key_value_heads /
    tp_size`` KV heads; from ``num_key_value_heads`` ranks up, each rank holds
    one KV head, replicated ``tp_size / num_key_value_heads`` times. The MLP
    and the vocabulary are split evenly.

    Args:
        tp_size: The tensor-parallel size.
        num_attention_heads: The query heads of the model.
        num_key_value_heads: The KV heads of the model.
        intermediate_size: The MLP intermediate size.
        vocab_size: The vocabulary size.

    Raises:
        ValueError: If the TP size does not split one of them evenly.

    Example:
        >>> check_tensor_parallel_size(8, 48, 8, 16384, 256000)
        >>> check_tensor_parallel_size(16, 48, 8, 16384, 256000)
    """
    if tp_size >= num_key_value_heads:
        kv_ok = tp_size % num_key_value_heads == 0
    else:
        kv_ok = num_key_value_heads % tp_size == 0
    if (
        num_attention_heads % tp_size == 0
        and kv_ok
        and intermediate_size % tp_size == 0
        and vocab_size % tp_size == 0
    ):
        return
    raise ValueError(
        f"Nemotron on Neuron does not support tensor_parallel_size={tp_size} "
        f"with {num_attention_heads} query heads, {num_key_value_heads} KV "
        f"heads, intermediate size {intermediate_size} and vocabulary "
        f"{vocab_size}. The TP size must divide the query heads, the "
        "intermediate size and the vocabulary, and it must divide the KV heads "
        "or be a multiple of them."
    )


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

    Args:
        max_num_batched_tokens: The scheduler token budget of one step.
        max_model_len: The maximum model length.
        segmented_prefill: True when the model runner uses segmented prefill.

    Raises:
        ValueError: If a prompt can need more than one prefill step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048, segmented_prefill=False)
        >>> check_prefill_fits_one_step(1024, 2048, segmented_prefill=True)
    """
    if max_num_batched_tokens >= max_model_len or segmented_prefill:
        return
    raise ValueError(
        f"Nemotron with max_num_batched_tokens={max_num_batched_tokens} below "
        f"max_model_len={max_model_len} needs segmented prefill: a prompt "
        "longer than max_num_batched_tokens prefills in more than one step, "
        "and without segmented prefill a later step does not attend to the "
        "tokens of the earlier steps. Set max_num_batched_tokens to "
        "max_model_len, or to a supported segment size (512, 1024, 2048, 4096 "
        "or 8192) below it, which turns segmented prefill on."
    )


def _check_engine_config(hf_config) -> None:
    """Check the engine settings that the model depends on.

    Three settings of the engine being built matter here: the KV cache dtype
    (the model has no KV cache scales, so it rejects an FP8 cache), the TP
    size (``check_tensor_parallel_size``) and the prefill steps
    (``check_prefill_fits_one_step``). The engine builds the model inside
    vLLM's config context. Outside that context (for example a unit test that
    builds the model directly) there is no engine, so there is nothing to
    check.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return
    cache_dtype = vllm_config.cache_config.cache_dtype
    if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
        raise ValueError(
            f"Nemotron does not support kv_cache_dtype={cache_dtype!r}: the "
            "model has no KV cache scales. Use the default kv_cache_dtype."
        )
    num_heads = _get(hf_config, "num_attention_heads")
    check_tensor_parallel_size(
        vllm_config.parallel_config.tensor_parallel_size,
        num_heads,
        _get(hf_config, "num_key_value_heads") or num_heads,
        _get(hf_config, "intermediate_size"),
        _get(hf_config, "vocab_size"),
    )
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_model_len = vllm_config.model_config.max_model_len
    neuron_config = (vllm_config.additional_config or {}).get("neuron_config") or {}
    check_prefill_fits_one_step(
        max_num_batched_tokens,
        max_model_len,
        segmented_prefill_enabled(
            neuron_config, max_num_batched_tokens, max_model_len, cache_dtype
        ),
    )


class NemotronForCausalLM(nn.Module):
    """Factory that validates the config and selects the Nemotron implementation.

    This class extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
    The factory stores the selected implementation and sends forward() calls to it.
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
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the implementation."""
        cls._validate_config(hf_config, neuron_config)
        _check_engine_config(hf_config)

        from .model import NemotronForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop at construction with a clear error for an unsupported config."""
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Nemotron on Neuron supports bfloat16 only, but the config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        hidden_act = _get(hf_config, "hidden_act", "relu2")
        if hidden_act != "relu2":
            raise ValueError(
                f"Nemotron on Neuron supports hidden_act='relu2' only, but the "
                f"config has {hidden_act!r}."
            )

        for name in ("attention_bias", "mlp_bias"):
            if _get(hf_config, name, False):
                raise ValueError(
                    f"Nemotron on Neuron does not support {name}=True. "
                    "Use a checkpoint without projection bias."
                )

        rope_scaling = _get(hf_config, "rope_scaling")
        rope_parameters = _get(hf_config, "rope_parameters") or {}
        rope_type = (rope_scaling or {}).get("rope_type") or rope_parameters.get(
            "rope_type", "default"
        )
        if rope_type != "default":
            raise ValueError(
                f"Nemotron on Neuron supports the default RoPE only, but the "
                f"config has rope_type={rope_type!r}."
            )

        hidden_size = _get(hf_config, "hidden_size")
        num_heads = _get(hf_config, "num_attention_heads")
        head_dim = _get(hf_config, "head_dim") or (
            hidden_size // num_heads if hidden_size and num_heads else None
        )
        factor = _get(hf_config, "partial_rotary_factor")
        if factor is None:
            factor = rope_parameters.get("partial_rotary_factor", 1.0)
        if head_dim is not None:
            # Accept only an exact even rotary dimension. HF truncates a
            # product with a fraction; this implementation rejects it.
            exact_rotary_dim = head_dim * factor
            if exact_rotary_dim != int(exact_rotary_dim):
                raise ValueError(
                    f"The rotary dimension (head_dim x partial_rotary_factor = "
                    f"{head_dim} x {factor} = {exact_rotary_dim}) is not an even "
                    "integer. Use a partial_rotary_factor that gives an even "
                    "integer rotary dimension."
                )
            rotary_dim = int(exact_rotary_dim)
            pass_dim = head_dim - rotary_dim
            if rotary_dim % 2 != 0 or pass_dim % 2 != 0:
                raise ValueError(
                    f"The rotary dimension ({rotary_dim}) and the pass-through "
                    f"dimension ({pass_dim}) must be even for head_dim={head_dim}."
                )
