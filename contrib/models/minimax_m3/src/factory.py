# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory that validates the configs and builds the MiniMax-M3 text model."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import MiniMaxM3Config, _get, _text_config

logger = logging.getLogger(__name__)


def supported_tp_sizes(config: MiniMaxM3Config) -> list[int]:
    """Return the TP sizes that the model code can shard this config to.

    A TP size must divide the Q heads, the experts, the vocabulary and the
    dense, shared and expert intermediate sizes. Up to the KV head count it
    must also divide the KV heads; above it, it must be a multiple of the KV
    head count (each KV head is replicated). A rank with an odd Q head count
    gets one zero head, which needs one KV head on the rank.

    Example:
        >>> supported_tp_sizes(MiniMaxM3Config(moe_layers=[True] * 60))
        [1, 2, 4, 8, 16, 32, 64]
    """
    sizes = []
    for tp in range(1, config.num_attention_heads + 1):
        dims = (
            config.num_attention_heads,
            config.num_local_experts,
            config.vocab_size,
            config.dense_intermediate_size,
            config.shared_intermediate_size,
        )
        if any(d % tp for d in dims):
            continue
        kv = config.num_key_value_heads
        if tp < kv and kv % tp:
            continue
        if tp >= kv and tp % kv:
            continue
        heads = config.num_attention_heads // tp
        if heads % 2 and tp < kv:
            continue
        sizes.append(tp)
    return sizes


class MiniMaxM3ForCausalLM(nn.Module):
    """Factory for the MiniMax-M3 text model.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. It keeps
    the selected implementation and sends forward() calls to it.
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
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Create the text model from the configs. Return the implementation.

        The Neuron platform adds an ``encoder_neuron_config`` for every
        checkpoint config that has a ``vision_config``, and the model runner
        then passes it with ``text_neuron_config``. The model has no vision
        tower, so it does not use ``encoder_neuron_config``.

        Example:
            >>> model = MiniMaxM3ForCausalLM.from_configs(hf_config, neuron_config)
        """
        del encoder_neuron_config  # No vision tower.
        if neuron_config is not None and text_neuron_config is not None:
            raise ValueError(
                "Both neuron_config and text_neuron_config have a value. "
                "Give only one of them."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import MiniMaxM3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop at construction if the model does not support the config.

        Raises:
            ValueError: The config has a feature that the model does not
                implement.
        """
        quant_cfg = _get(hf_config, "quantization_config") or _get(
            _text_config(hf_config), "quantization_config"
        )
        if quant_cfg:
            if not isinstance(quant_cfg, dict):
                quant_cfg = quant_cfg.to_dict()
            if quant_cfg.get("quant_method"):
                raise ValueError(
                    "MiniMax-M3 on Neuron supports the BF16 checkpoint only. The "
                    f"config has a quantization_config "
                    f"({quant_cfg.get('quant_method')!r})."
                )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"MiniMax-M3 on Neuron computes in bfloat16. neuron_config has "
                f"quantization={quantization!r}. Leave it unset or set it to 'bf16'."
            )

        config = MiniMaxM3Config.from_configs(hf_config, neuron_config)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"MiniMax-M3 on Neuron supports bfloat16 only. The checkpoint "
                f"dtype is {config.torch_dtype}. Use the original BF16 checkpoint."
            )
        if len(config.moe_layers) != config.num_hidden_layers:
            raise ValueError(
                f"The MoE layer pattern has {len(config.moe_layers)} entries. "
                f"The model has {config.num_hidden_layers} layers. Use the "
                "original checkpoint config.json."
            )
        if config.rotary_dim % 2 != 0 or config.rotary_dim > config.head_dim:
            raise ValueError(
                f"The rotary dim {config.rotary_dim} is not valid for the head "
                f"dim {config.head_dim}. Use the original checkpoint config.json."
            )
        if config.rope_type != "default":
            raise ValueError(
                f"MiniMax-M3 on Neuron supports only the default RoPE. The config "
                f"has rope_type={config.rope_type!r}."
            )
        if config.tie_word_embeddings:
            raise ValueError(
                "MiniMax-M3 on Neuron does not support tie_word_embeddings=True. "
                "The model loads a separate lm_head.weight."
            )
        if config.scoring_func != "sigmoid" or not config.use_routing_bias:
            raise ValueError(
                "MiniMax-M3 on Neuron supports only the sigmoid router with the "
                f"score correction bias. The config has scoring_func="
                f"{config.scoring_func!r} and use_routing_bias="
                f"{config.use_routing_bias}."
            )
        if config.n_shared_experts != 1:
            raise ValueError(
                f"MiniMax-M3 on Neuron supports one shared expert. The config has "
                f"n_shared_experts={config.n_shared_experts}."
            )
        if not config.use_qk_norm or config.qk_norm_type != "per_head":
            raise ValueError(
                "MiniMax-M3 on Neuron applies the per-head QK norm. The config has "
                f"use_qk_norm={config.use_qk_norm} and qk_norm_type="
                f"{config.qk_norm_type!r}."
            )
        if config.attention_output_gate:
            raise ValueError(
                "MiniMax-M3 on Neuron does not implement the attention output "
                "gate (attention_output_gate=True)."
            )
        if config.swiglu_alpha != 1.702 or config.swiglu_beta != 1.0:
            raise ValueError(
                f"The SwiGLU alpha {config.swiglu_alpha} and beta "
                f"{config.swiglu_beta} are not supported. The MLP and MoE kernels "
                "use alpha 1.702 and beta 1.0."
            )

    @classmethod
    def _validate_engine_config(
        cls, hf_config, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a config without a model config; the checks that need it are skipped.

        Raises:
            ValueError: The TP size, the model length, the model dtype, the KV
                cache dtype, the prefill chunking, decode context parallelism
                or speculative decoding is not supported.
        """
        if vllm_config is None:
            return
        config = MiniMaxM3Config.from_configs(hf_config, neuron_config)

        parallel_config = getattr(vllm_config, "parallel_config", None)
        tp = getattr(parallel_config, "tensor_parallel_size", None)
        if tp is not None:
            supported = supported_tp_sizes(config)
            if tp not in supported:
                raise ValueError(
                    f"MiniMax-M3 does not support tensor_parallel_size={tp} for "
                    f"this config. Use one of {supported}."
                )
        pp = getattr(parallel_config, "pipeline_parallel_size", 1) or 1
        if pp > 1:
            raise ValueError(
                "MiniMax-M3 on Neuron does not support pipeline parallelism. "
                "Set --pipeline-parallel-size 1."
            )
        dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp > 1:
            raise ValueError(
                "MiniMax-M3 on Neuron does not support decode context "
                "parallelism. Set --decode-context-parallel-size 1."
            )

        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "MiniMax-M3 on Neuron does not support speculative decoding. "
                "Remove the speculative decoding configuration."
            )

        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"MiniMax-M3 on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return
        dtype = getattr(model_config, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype != torch.bfloat16:
            raise ValueError(
                f"MiniMax-M3 on Neuron computes in bfloat16. The engine has "
                f"dtype={dtype}. Pass --dtype bfloat16 (dtype='bfloat16')."
            )
        cls._validate_model_len(config, model_config.max_model_len)

        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_model_len(config: MiniMaxM3Config, max_model_len: int) -> None:
        """Refuse a model length past the window where dense attention is exact.

        The checkpoint's sparse attention keeps the top ``sparse_topk_blocks``
        key blocks of ``sparse_block_size`` tokens for each query (16 blocks of
        128 tokens). Up to that many tokens it keeps every block, so dense
        causal attention gives the same result. The model implements the
        dense attention only.

        Raises:
            ValueError: ``max_model_len`` is larger than the sparse window.

        Example:
            >>> MiniMaxM3ForCausalLM._validate_model_len(MiniMaxM3Config(), 2048)
        """
        window = config.sparse_window
        if window and max_model_len > window:
            raise ValueError(
                f"MiniMax-M3 on Neuron runs dense attention, which matches the "
                f"checkpoint's sparse attention for a context of {window} tokens "
                f"or less. max_model_len is {max_model_len}. Set --max-model-len "
                f"to {window} or less."
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Refuse a chunked prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV cache.
        With it off, a prefill step runs flash attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> MiniMaxM3ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"MiniMax-M3 on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
