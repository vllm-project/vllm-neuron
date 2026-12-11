# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for AliceAI model selection based on platform and configuration."""

from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import AliceAIConfig, kda_state_geometry

_SUPPORTED_DTYPES = (None, torch.bfloat16, "bfloat16")


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def check_tp_size(config: AliceAIConfig, tp_size: int) -> None:
    """Refuse a tensor-parallel size that does not shard the model evenly.

    Raises:
        ValueError: A sharded size does not divide by ``tp_size``, or the query
            heads of a rank do not line up with the KV head groups.

    Example:
        >>> check_tp_size(AliceAIConfig(), 16)
    """
    sizes = {
        "num_attention_heads": config.num_attention_heads,
        "linear_num_key_heads": config.linear_num_key_heads,
        "num_experts": config.num_experts,
        "shared_expert_intermediate_size": config.shared_expert_intermediate_size,
        "vocab_size": config.vocab_size,
    }
    for name, value in sizes.items():
        if value % tp_size != 0:
            raise ValueError(
                f"AliceAI {name}={value} does not divide by the tensor parallel "
                f"size {tp_size}. Use a --tensor-parallel-size that divides {value}."
            )
    q_heads = config.num_attention_heads // tp_size
    group = config.num_attention_heads // config.num_key_value_heads
    if q_heads % group != 0 and group % q_heads != 0:
        raise ValueError(
            f"TP {tp_size} gives {q_heads} query heads on each rank, which do not "
            f"line up with the KV groups of {group} query heads. Use a "
            "--tensor-parallel-size that keeps whole KV groups on a rank or "
            "whole ranks in a KV group."
        )


class AliceAIForCausalLM(nn.Module):
    """Factory that validates the config and selects the AliceAI implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory stores the selected implementation and sends forward() calls to it.

    AliceAI is a hybrid model (KDA and full attention layers). vLLM reads the
    class attributes and the class methods below to give each KDA layer a
    recurrent state page and to size the attention block so that one attention
    page holds one state page.
    """

    # vLLM reads these class attributes to configure a hybrid model.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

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

    # -- Hybrid state interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: Any) -> list:
        """Return the per-rank state page of each KDA layer.

        The platform sizes the attention block from the largest page. The
        model declares the same geometry in its ``RecurrentLayerSpec``.
        """
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        config = AliceAIConfig.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        shapes, dtypes = kda_state_geometry(config, tp_size)
        return [
            MambaSpec(
                block_size=-1,
                shapes=shapes,
                dtypes=dtypes,
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            )
            for layer_type in config.layer_types
            if layer_type == "linear_attention"
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: Any):
        """Return the state shapes of one KDA layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: Any):
        """Return the state dtypes of one KDA layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    # -- Construction ---------------------------------------------------------

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import AliceAIForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Reject a configuration that this implementation does not support.

        A clear error at construction replaces a shape mismatch deep in the
        forward pass.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"AliceAI dtype {torch_dtype!r} is not supported. Set --dtype bfloat16."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "AliceAI on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"AliceAI on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "AliceAI on Neuron loads a separate lm_head.weight. The config "
                "sets tie_word_embeddings=True."
            )

        num_layers = _get(hf_config, "num_hidden_layers")
        layer_types = _get(hf_config, "layer_types")
        if layer_types is not None and num_layers is not None:
            if len(layer_types) != num_layers:
                raise ValueError(
                    f"The layer_types list has {len(layer_types)} entries, but "
                    f"num_hidden_layers is {num_layers}. Correct config.json."
                )
            unknown = set(layer_types) - {"full_attention", "linear_attention"}
            if unknown:
                raise ValueError(
                    f"The layer_types list has unknown entries {sorted(unknown)}. "
                    "Use full_attention or linear_attention."
                )
            if "full_attention" not in layer_types:
                raise ValueError(
                    "The layer_types list has no full_attention layer. The "
                    "model reads the token slots from a full attention layer."
                )
            if "linear_attention" not in layer_types:
                raise ValueError(
                    "The layer_types list has no linear_attention layer. This "
                    "implementation serves the hybrid layout only."
                )

        key_heads = _get(hf_config, "linear_num_key_heads")
        value_heads = _get(hf_config, "linear_num_value_heads")
        if key_heads is not None and value_heads is not None:
            if key_heads != value_heads:
                raise ValueError(
                    f"KDA key heads ({key_heads}) and value heads ({value_heads}) "
                    "are different. This implementation needs equal head counts."
                )

        score_fn = _get(hf_config, "router_score_function", "sigmoid")
        if score_fn != "sigmoid":
            raise ValueError(
                f"Router score function {score_fn!r} is not supported. "
                "This implementation supports sigmoid only."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Activation {hidden_act!r} is not supported. "
                "This implementation supports silu only."
            )

        head_dim = _get(hf_config, "head_dim", 256)
        factor = _get(hf_config, "partial_rotary_factor", 0.25)
        if int(head_dim * factor) % 2:
            raise ValueError(
                f"The rotary dimension {int(head_dim * factor)} is odd. "
                "Use a head_dim and partial_rotary_factor with an even product."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the model checks are skipped there.

        Raises:
            ValueError: The KV cache dtype or the model dtype is not bfloat16,
                prefix caching or segmented prefill is on, a speculative
                config is set, or a prompt can prefill in more than one step.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"AliceAI on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )
        if bool(getattr(cache_config, "enable_prefix_caching", False)):
            raise ValueError(
                "AliceAI on Neuron does not support prefix caching. Pass "
                "--no-enable-prefix-caching."
            )
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "AliceAI on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from neuron_config."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "AliceAI on Neuron does not support speculative decoding. "
                "Remove --speculative-config."
            )
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return
        if model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"AliceAI on Neuron runs in bfloat16. The engine has dtype "
                f"{model_config.dtype}. Set --dtype bfloat16."
            )
        # Without segmented prefill, Model Runner V2 stops on a prefill step
        # that follows an earlier chunk of the same prompt, so each prompt
        # must fit in the step budget.
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        max_batched = getattr(scheduler_config, "max_num_batched_tokens", None)
        if max_batched is not None and max_batched < model_config.max_model_len:
            raise ValueError(
                f"AliceAI on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_batched} is smaller than "
                f"max_model_len={model_config.max_model_len}. Set "
                "--max-num-batched-tokens to at least --max-model-len."
            )
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if parallel_config is not None:
            check_tp_size(
                AliceAIConfig.from_configs(model_config.hf_config),
                parallel_config.tensor_parallel_size,
            )
