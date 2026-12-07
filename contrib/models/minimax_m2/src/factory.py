# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the MiniMax-M2 model. It validates the configs and builds the model."""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import MiniMaxM2Config, supported_tp_sizes


def _get(hf_config, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def _rope_type(hf_config) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class MiniMaxM2ForCausalLM(nn.Module):
    """Factory that validates the configs and selects the MiniMax-M2 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
    """

    def __init__(
        self,
        hf_config,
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
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the configs, then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import MiniMaxM2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config: NeuronConfig | None) -> None:
        """Make sure that the implementation supports the checkpoint config.

        The checks stop a bad configuration at construction time with a clear
        message. Without them, the failure is a shape mismatch in a kernel or
        a missing checkpoint key.

        Raises:
            ValueError: The config has a feature that the implementation does
                not have.
        """
        # vLLM turns the cleared ``quantization_config`` ({}) into
        # {"quant_method": ""}, so check for a quantization method.
        quant_cfg = _get(hf_config, "quantization_config") or {}
        if not isinstance(quant_cfg, dict):
            quant_cfg = quant_cfg.to_dict()
        if quant_cfg.get("quant_method"):
            raise ValueError(
                "MiniMax-M2 on Neuron converts the FP8 checkpoint weights to "
                "bfloat16 at load time and does not set up vLLM quantization. "
                'Pass --hf-overrides with "quantization_config": {} (in Python, '
                'hf_overrides={"quantization_config": {}}).'
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"MiniMax-M2 on Neuron computes in bfloat16. neuron_config has "
                f"quantization={quantization!r}. Leave it unset or set it to 'bf16'."
            )

        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "MiniMax-M2 on Neuron does not support tie_word_embeddings=True. "
                "The implementation loads a separate lm_head.weight."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"MiniMax-M2 on Neuron supports only hidden_act='silu'. The config "
                f"has {hidden_act!r}."
            )

        scoring_func = _get(hf_config, "scoring_func", "sigmoid")
        if scoring_func != "sigmoid":
            raise ValueError(
                f"MiniMax-M2 on Neuron supports only the sigmoid router. The "
                f"config has scoring_func={scoring_func!r}."
            )
        if not _get(hf_config, "use_routing_bias", True):
            raise ValueError(
                "MiniMax-M2 on Neuron needs the router correction bias "
                "(use_routing_bias=True)."
            )
        if _get(hf_config, "shared_intermediate_size", 0):
            raise ValueError(
                "MiniMax-M2 on Neuron has no shared expert. The config has "
                f"shared_intermediate_size={_get(hf_config, 'shared_intermediate_size')}."
            )

        if not _get(hf_config, "use_qk_norm", True):
            raise ValueError(
                "MiniMax-M2 on Neuron always applies the QK norm. The config has "
                "use_qk_norm=False."
            )
        qk_norm_type = _get(hf_config, "qk_norm_type", "per_layer")
        if qk_norm_type != "per_layer":
            raise ValueError(
                f"MiniMax-M2 on Neuron supports only the full-width QK norm "
                f"(qk_norm_type='per_layer'). The config has {qk_norm_type!r}."
            )
        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "MiniMax-M2 on Neuron does not support attention_bias=True."
            )
        if _get(hf_config, "sliding_window"):
            raise ValueError(
                "MiniMax-M2 on Neuron supports only full attention. The config "
                f"has sliding_window={_get(hf_config, 'sliding_window')}."
            )
        # MiniMax-M2 marks each layer as full attention (1) in attn_type_list.
        attn_types = _get(hf_config, "attn_type_list") or []
        if any(t != 1 for t in attn_types):
            raise ValueError(
                "MiniMax-M2 on Neuron supports only full attention in every layer "
                "(attn_type_list of all 1). The config has other attention types."
            )

        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"MiniMax-M2 on Neuron supports only the default RoPE. The config "
                f"has rope_type={rope_type!r}."
            )

        # The FP8 loaders read each head as one 128-row block of the checkpoint.
        head_dim = _get(hf_config, "head_dim", 128)
        if head_dim % 128 != 0:
            raise ValueError(
                f"MiniMax-M2 on Neuron needs a head_dim that is a multiple of 128 "
                f"(the FP8 block size). The config has head_dim={head_dim}."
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
            ValueError: The TP size, the model dtype, the KV cache dtype, the
                prefill chunking, decode context parallelism or speculative
                decoding is not supported.
        """
        if vllm_config is None:
            return

        parallel_config = getattr(vllm_config, "parallel_config", None)
        tp = getattr(parallel_config, "tensor_parallel_size", None)
        if tp is not None:
            supported = supported_tp_sizes(MiniMaxM2Config.from_configs(hf_config))
            if tp not in supported:
                raise ValueError(
                    f"MiniMax-M2 does not support tensor_parallel_size={tp} for this "
                    f"config. Use one of {supported}."
                )
        dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp > 1:
            raise ValueError(
                "MiniMax-M2 on Neuron does not support decode context parallelism. "
                "Set --decode-context-parallel-size 1."
            )

        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "MiniMax-M2 on Neuron does not support speculative decoding. "
                "Remove the speculative decoding configuration."
            )

        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"MiniMax-M2 on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return
        dtype = getattr(model_config, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype != torch.bfloat16:
            raise ValueError(
                f"MiniMax-M2 on Neuron computes in bfloat16. The engine has "
                f"dtype={dtype}. Pass --dtype bfloat16 (dtype='bfloat16')."
            )

        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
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
            >>> MiniMaxM2ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"MiniMax-M2 on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
