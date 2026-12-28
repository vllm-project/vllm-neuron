# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for MiMo-V2 model selection and configuration checks."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def _rope_types(hf_config) -> set[str]:
    """Return the RoPE types of the config. No RoPE parameters means default."""
    params = _get(hf_config, "rope_parameters") or _get(hf_config, "rope_scaling")
    if not isinstance(params, dict) or not params:
        return {"default"}
    if "rope_type" in params or "type" in params:
        params = {"all": params}
    return {
        p.get("rope_type", p.get("type", "default"))
        for p in params.values()
        if isinstance(p, dict)
    } or {"default"}


def tp_layout_problem(hf_config, tp: int) -> str | None:
    """Return why the model cannot shard over ``tp`` ranks, or None.

    The degree must divide the query heads, the dense MLP width, the expert
    count and the vocabulary. It must divide each KV head count or be a
    multiple of it. The full and the sliding-window layers must give the same
    KV head count on each rank, because the KV cache has one layout.

    Example:
        >>> tp_layout_problem({"num_attention_heads": 64, ...}, 64) is None
        True
    """
    heads = _get(hf_config, "num_attention_heads")
    swa_heads = _get(hf_config, "swa_num_attention_heads") or heads
    kv = _get(hf_config, "num_key_value_heads")
    swa_kv = _get(hf_config, "swa_num_key_value_heads") or kv
    checks = {
        "num_attention_heads": heads,
        "swa_num_attention_heads": swa_heads,
        "intermediate_size": _get(hf_config, "intermediate_size"),
        "n_routed_experts": _get(hf_config, "n_routed_experts"),
        "vocab_size": _get(hf_config, "vocab_size"),
    }
    for name, value in checks.items():
        if value is not None and value % tp != 0:
            return (
                f"{name} ({value}) is not divisible by the tensor-parallel "
                f"degree ({tp})."
            )
    per_rank = set()
    for name, value in (
        ("num_key_value_heads", kv),
        ("swa_num_key_value_heads", swa_kv),
    ):
        if value % tp != 0 and tp % value != 0:
            return (
                f"{name} ({value}) and the tensor-parallel degree ({tp}) do not "
                "divide each other."
            )
        per_rank.add(max(1, value // tp))
    if len(per_rank) != 1:
        return (
            f"The tensor-parallel degree {tp} gives a different KV head count on "
            "each rank for the full and the sliding-window layers."
        )
    return None


def supported_tp_sizes(hf_config, limit: int = 64) -> list[int]:
    """Return the tensor-parallel degrees up to ``limit`` that the model can use.

    Example:
        >>> supported_tp_sizes(hf_config)  # MiMo-V2.5
        [8, 16, 32, 64]
    """
    return [
        tp for tp in range(1, limit + 1) if tp_layout_problem(hf_config, tp) is None
    ]


def validate_tp_layout(hf_config, tp: int) -> None:
    """Raise ``ValueError`` if the model cannot shard over ``tp`` ranks.

    Example:
        >>> validate_tp_layout(hf_config, 64)
    """
    problem = tp_layout_problem(hf_config, tp)
    if problem is not None:
        raise ValueError(
            f"{problem} Use one of the tensor-parallel degrees "
            f"{supported_tp_sizes(hf_config)}."
        )


def validate_scheduling(vllm_config) -> None:
    """Reject the scheduler settings that the prefill attention cannot serve.

    The prefill attends to the tokens of one step only. A chunked prefill or a
    prefix-cache hit would leave out the context that is already in the cache,
    so both must be off. ``vllm_config`` None (no engine) skips the check.

    Example:
        >>> validate_scheduling(None)
    """
    if vllm_config is None:
        return
    cache = getattr(vllm_config, "cache_config", None)
    if cache is not None and getattr(cache, "enable_prefix_caching", False):
        raise ValueError(
            "MiMo-V2 on Neuron does not support prefix caching. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )
    scheduler = getattr(vllm_config, "scheduler_config", None)
    model = getattr(vllm_config, "model_config", None)
    tokens = getattr(scheduler, "max_num_batched_tokens", None)
    length = getattr(model, "max_model_len", None)
    if tokens is not None and length is not None and tokens < length:
        raise ValueError(
            f"MiMo-V2 on Neuron does not support chunked prefill. "
            f"max_num_batched_tokens ({tokens}) is less than max_model_len "
            f"({length}). Set max_num_batched_tokens to at least max_model_len."
        )


class MiMoV2ForCausalLM(nn.Module):
    """Factory that validates the config and builds the MiMo-V2 model.

    The class extends nn.Module to satisfy the vLLM ModelRegistry. It stores
    the selected implementation and delegates forward() to it.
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
        """Delegate the forward pass to the selected implementation."""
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
        """Create the model from configs. Return the implementation directly.

        The Neuron platform adds an ``encoder_neuron_config`` for every
        checkpoint config that has a ``vision_config`` attribute (the MiMo-V2
        config class always has one), and the model runner then passes it
        with ``text_neuron_config``. This text model has no encoder, so it
        does not use ``encoder_neuron_config``.
        """
        del encoder_neuron_config  # No vision or audio tower.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none
        from vllm.distributed.parallel_state import get_tp_group

        validate_tp_layout(hf_config, get_tp_group().world_size)
        validate_scheduling(get_current_vllm_config_or_none())

        from .model import MiMoV2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Check the routing, RoPE and dtype settings that the model implements."""
        torch_dtype = _get(hf_config, "torch_dtype")
        if torch_dtype is not None and torch_dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"MiMo-V2 on Neuron supports bfloat16 only. The config has "
                f"{torch_dtype!r}. Set the dtype to bfloat16."
            )
        expected = {
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "n_group": 1,
            "topk_group": 1,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
        }
        for name, value in expected.items():
            actual = _get(hf_config, name, value)
            if actual != value:
                raise ValueError(
                    f"MiMo-V2 on Neuron supports {name}={value!r} only. "
                    f"The config has {actual!r}."
                )
        if not _get(hf_config, "norm_topk_prob", True):
            raise ValueError(
                "MiMo-V2 on Neuron supports norm_topk_prob=True only. "
                "The config has False."
            )
        if _get(hf_config, "attention_projection_layout", "fused_qkv") != "fused_qkv":
            raise ValueError(
                "MiMo-V2 on Neuron loads the fused qkv_proj weights only. The "
                "config has attention_projection_layout="
                f"{_get(hf_config, 'attention_projection_layout')!r}."
            )
        rope_types = _rope_types(hf_config)
        if rope_types != {"default"}:
            raise ValueError(
                f"MiMo-V2 on Neuron supports the default RoPE only. The config "
                f"has the RoPE types {sorted(rope_types)}."
            )
