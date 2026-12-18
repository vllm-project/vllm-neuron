# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory that validates the configuration of DeepSeek-V4-Flash.

The factory rejects each configuration that the model does not compute
exactly, before the model builds. The checks use the HF config, and the vLLM
config of the engine when one is current (the Neuron worker loads the model
under ``set_current_vllm_config``).
"""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import DeepseekV4FlashConfig
from .weights import check_attn_layout

logger = logging.getLogger(__name__)

# The compression ratio of a CSA layer. A CSA layer has one compressed entry
# for each CSA_RATIO tokens.
CSA_RATIO = 4

# Token count up to which the decode MoE kernel runs. A prefill bucket above it
# runs the blockwise prefill MoE kernel (see moe.TKG_MAX_TOKENS).
_TKG_MAX_TOKENS = 128

# Prefill buckets above _TKG_MAX_TOKENS that the blockwise token mapping of
# vLLM Neuron 0.32.0.1.3.0 (``NF.build_blockwise_mapping``) can serve with 256
# token blocks. Its flatten tile is ``min(128, T // 16)``, and the kernel needs
# a tile that divides the 256-token block and the padded output. Powers of two
# meet both constraints. A bucket such as 1536 gives a tile of 96, which does
# not.
_PREFILL_BUCKETS = (256, 512, 1024, 2048)


def max_model_len_limit(hf_config) -> int:
    """Return the largest model length that the model computes exactly.

    The CSA indexer selects ``index_topk`` compressed entries. Up to
    ``CSA_RATIO * index_topk`` tokens, a CSA layer has at most ``index_topk``
    entries, so the indexer selects every visible entry, and the model, which
    does not run the indexer, gives the same result.

    Example:
        >>> from types import SimpleNamespace
        >>> max_model_len_limit(SimpleNamespace(index_topk=512))
        2048
    """
    return CSA_RATIO * int(getattr(hf_config, "index_topk", 512))


class DeepseekV4ForCausalLM(nn.Module):
    """Validate the configuration and build the DeepSeek-V4-Flash model.

    This class extends ``nn.Module`` for the vLLM model registry. It stores
    the model and sends each ``forward()`` call to it.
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
        """Send the forward call to the model."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Build the model from the configurations and return it."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)

        from .model import DeepseekV4ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Raise ``ValueError`` if the model does not support the configuration."""
        cfg = DeepseekV4FlashConfig.from_configs(hf_config, neuron_config)
        if cfg.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"DeepSeek-V4-Flash on Neuron supports bfloat16 only, not "
                f"{cfg.torch_dtype}. Set --dtype bfloat16."
            )
        vllm_config = _current_vllm_config()
        if vllm_config is None or vllm_config.model_config is None:
            return
        validate_engine_config(vllm_config, cfg, max_model_len_limit(hf_config))


def validate_engine_config(vllm_config, cfg: DeepseekV4FlashConfig, limit: int):
    """Raise ``ValueError`` for an engine setting that the model does not support.

    Example:
        >>> validate_engine_config(vllm_config, cfg, 2048)  # doctest: +SKIP
    """
    model_config = vllm_config.model_config
    max_len = model_config.max_model_len
    if max_len > limit:
        raise ValueError(
            f"max_model_len {max_len} is larger than {limit}. The model does not "
            f"run the CSA indexer, so it is exact only up to {CSA_RATIO} * "
            f"index_topk = {limit} tokens. Set --max-model-len {limit} or less."
        )

    parallel = vllm_config.parallel_config
    tp = parallel.tensor_parallel_size
    check_attn_layout(tp, cfg.num_attention_heads, cfg.o_groups)
    for name, size in (
        ("n_routed_experts", cfg.n_routed_experts),
        ("moe_intermediate_size", cfg.moe_intermediate_size),
        ("vocab_size", cfg.vocab_size),
    ):
        if size % tp != 0:
            raise ValueError(
                f"{name} {size} is not divisible by tensor parallel size {tp}. "
                f"Use a tensor parallel size that divides {cfg.num_attention_heads}."
            )
    if parallel.pipeline_parallel_size > 1 or parallel.data_parallel_size > 1:
        raise ValueError(
            "DeepSeek-V4-Flash supports tensor parallelism only. Set "
            "--pipeline-parallel-size 1 and --data-parallel-size 1."
        )
    if getattr(parallel, "decode_context_parallel_size", 1) > 1:
        raise ValueError(
            "DeepSeek-V4-Flash does not support decode context parallelism. Set "
            "--decode-context-parallel-size 1."
        )
    if vllm_config.speculative_config is not None:
        raise ValueError(
            "DeepSeek-V4-Flash does not support speculative decoding. Remove the "
            "speculative configuration."
        )

    cache = vllm_config.cache_config
    if cache.enable_prefix_caching:
        raise ValueError(
            "DeepSeek-V4-Flash does not support prefix caching. Its prefill "
            "attends to the tokens of the current step only. Set "
            "--no-enable-prefix-caching."
        )
    if cache.cache_dtype not in (None, "auto"):
        raise ValueError(
            f"DeepSeek-V4-Flash keeps its KV cache in bfloat16. The cache dtype "
            f"{cache.cache_dtype!r} is not supported. Remove --kv-cache-dtype."
        )

    budget = vllm_config.scheduler_config.max_num_batched_tokens
    if budget < max_len:
        raise ValueError(
            f"max_num_batched_tokens {budget} is smaller than max_model_len "
            f"{max_len}. The prefill must run in one step, because it attends to "
            f"the tokens of the current step only. Set --max-num-batched-tokens "
            f"to {max_len} or more."
        )
    neuron = (vllm_config.additional_config or {}).get("neuron_config", {}) or {}
    buckets = list(neuron.get("num_batched_tokens_buckets") or []) + [budget]
    bad = sorted(
        {b for b in buckets if b > _TKG_MAX_TOKENS and b not in _PREFILL_BUCKETS}
    )
    if bad:
        raise ValueError(
            f"The prefill token buckets {bad} are not supported. Each prefill "
            f"bucket above {_TKG_MAX_TOKENS} tokens must be one of "
            f"{list(_PREFILL_BUCKETS)}, because the blockwise MoE token mapping "
            f"needs a power-of-two bucket. Set --max-num-batched-tokens and "
            f"num_batched_tokens_buckets to these values."
        )


def _current_vllm_config():
    """Return the current vLLM config, or None outside an engine."""
    from vllm.config import get_current_vllm_config

    try:
        return get_current_vllm_config()
    except (AssertionError, RuntimeError) as exc:
        logger.debug("No current vLLM config for the DeepSeek-V4-Flash checks: %s", exc)
        return None
