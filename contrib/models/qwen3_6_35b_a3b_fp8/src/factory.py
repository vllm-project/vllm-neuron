# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Qwen3.6 MoE text model (Qwen3_5MoeForConditionalGeneration)."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .attention_cte import MAX_HEAD_DIM
from .config import Qwen36MoeConfig

SUPPORTED_TP = (1, 2, 4, 8, 16)


class Qwen36MoeForConditionalGeneration(nn.Module):
    """Validate the config and build the Qwen3.6 MoE text model.

    The class is an ``nn.Module`` so that the vLLM ModelRegistry accepts it.
    It does not implement vLLM's multimodal interface, so vLLM serves the
    checkpoint as a text model. ``from_configs`` returns the implementation
    directly.

    Example::

        >>> model = Qwen36MoeForConditionalGeneration.from_configs(
        ...     hf_config, neuron_config
        ... )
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
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward call to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Return the model implementation for the configs.

        The Neuron platform makes an ``encoder_neuron_config`` for a checkpoint
        config that has a ``vision_config``, and the model runner then passes
        it with ``text_neuron_config``. This model has no vision tower, so it
        does not use ``encoder_neuron_config``.

        Example::

            >>> model = Qwen36MoeForConditionalGeneration.from_configs(
            ...     hf_config, NeuronConfig()
            ... )
        """
        del encoder_neuron_config  # No vision tower.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        validate_model_config(Qwen36MoeConfig.from_configs(hf_config))
        _validate_vllm_config()
        from .model import Qwen36MoeForCausalLM

        return Qwen36MoeForCausalLM.from_configs(hf_config, neuron_config)


def validate_model_config(config: Qwen36MoeConfig) -> None:
    """Reject a text config that this implementation does not compute.

    Example:
        >>> validate_model_config(Qwen36MoeConfig())
    """
    problems = []
    if config.torch_dtype != torch.bfloat16:
        problems.append(f"dtype {config.torch_dtype} (use bfloat16)")
    if config.tie_word_embeddings:
        problems.append("tie_word_embeddings=True (a separate lm_head is required)")
    if not config.attn_output_gate:
        problems.append("attn_output_gate=False (the gated attention is required)")
    if config.rope_type != "default":
        problems.append(f"rope_type {config.rope_type!r} (only 'default' RoPE)")
    if config.head_dim > MAX_HEAD_DIM or config.head_dim % 2:
        problems.append(f"head_dim {config.head_dim} (even and <= {MAX_HEAD_DIM})")
    if config.rotary_dim % 2 or config.rotary_dim > config.head_dim:
        problems.append(f"rotary dim {config.rotary_dim} (even and <= head_dim)")
    if config.linear_num_value_heads % config.linear_num_key_heads:
        problems.append(
            f"linear_num_value_heads {config.linear_num_value_heads} (a multiple "
            f"of linear_num_key_heads {config.linear_num_key_heads})"
        )
    if set(config.layer_types) - {"full_attention", "linear_attention"}:
        problems.append(f"layer_types {sorted(set(config.layer_types))}")
    if problems:
        raise ValueError(
            "This Qwen3.5-MoE text model does not support: " + "; ".join(problems)
        )


def _validate_vllm_config() -> None:
    """Check the vLLM settings that the linear-attention state needs."""
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
    except Exception:
        return
    cache = getattr(vllm_config, "cache_config", None)
    if cache is not None and getattr(cache, "enable_prefix_caching", False):
        raise ValueError(
            "Prefix caching is on. The linear-attention state of this model "
            "cannot reuse cached blocks. Set --no-enable-prefix-caching."
        )
    cache_dtype = getattr(cache, "cache_dtype", "auto") if cache else "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"KV cache dtype {cache_dtype!r} is not supported. Use the BF16 "
            "KV cache (remove --kv-cache-dtype)."
        )
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError("LoRA is not supported. Remove --enable-lora.")
    parallel = getattr(vllm_config, "parallel_config", None)
    tp = getattr(parallel, "tensor_parallel_size", 1) if parallel else 1
    if tp not in SUPPORTED_TP:
        raise ValueError(
            f"Tensor parallel size {tp} is not supported. Use one of {SUPPORTED_TP}."
        )
    if parallel is not None and getattr(parallel, "pipeline_parallel_size", 1) > 1:
        raise ValueError(
            "Pipeline parallelism is not supported. Set --pipeline-parallel-size 1."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "Speculative decoding is not supported. Remove the speculative config."
        )
