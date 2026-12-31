# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the GLM-5.3-Flash text model on the Neuron backend.

The factory validates the config, gives vLLM the hybrid-model interface
(``is_hybrid`` and the recurrent state geometry of the KDA layers), and builds
the text model. The vision tower, the multi-token-prediction (MTP) layer and
the sparse-attention indexer are not implemented. See README.md for the
modality coverage.

This module has no heavy import at module level. The front-end process
imports it to read the recurrent state geometry before the model loads.
"""

import math
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The only checkpoint quantization that the loader reads: FP8 E4M3 weights
# with one FP32 inverse scale for each 128 x 128 block.
_FP8_BLOCK = [128, 128]


def _get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _text_config(hf_config):
    """Return the text config of an HF config or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get("text_config", hf_config)
    get_text_config = getattr(hf_config, "get_text_config", None)
    return get_text_config() if get_text_config is not None else hf_config


def validate_tp_size(config, tp_size: int) -> None:
    """Raise ValueError if ``tp_size`` cannot shard the text model.

    Each rank keeps whole MLA and KDA heads. The routed experts use
    ``gcd(tp_size, n_routed_experts)`` expert groups, and the ranks of a group
    split the expert intermediate dimension.

    Example:
        >>> from glm5_next_neuron.config import Glm5NextConfig  # doctest: +SKIP
        >>> validate_tp_size(Glm5NextConfig(), 64)  # doctest: +SKIP
    """
    divisible = {
        "num_attention_heads": config.num_attention_heads,
        "linear_num_heads": config.linear_num_heads,
        "vocab_size": config.vocab_size,
        "intermediate_size": config.intermediate_size,
        "moe_intermediate_size * n_shared_experts": config.moe_intermediate_size
        * config.n_shared_experts,
    }
    for name, value in divisible.items():
        if value % tp_size != 0:
            raise ValueError(
                f"{name} ({value}) is not divisible by the tensor-parallel size "
                f"({tp_size}). Use a tensor-parallel size that divides {value}."
            )
    split = tp_size // math.gcd(tp_size, config.n_routed_experts)
    if config.moe_intermediate_size % split != 0:
        raise ValueError(
            f"At tensor-parallel size {tp_size}, {split} ranks share each "
            f"expert, and moe_intermediate_size ({config.moe_intermediate_size}) "
            f"is not divisible by {split}. Use a different tensor-parallel size."
        )


class Glm5NextForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the GLM-5.3-Flash text model.

    Extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
    """

    # <-- MODEL-SPECIFIC: The KDA layers keep a recurrent state. vLLM reads
    # these flags to build a hybrid cache config, and vLLM Neuron then serves
    # the model on Model Runner V2.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

    # vLLM finds a generative model by the ``vllm_config`` keyword of
    # ``__init__``, ``forward(input_ids, positions)``, ``embed_input_ids`` and
    # ``compute_logits``.
    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        vllm_config: "VllmConfig | None" = None,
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
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        text_neuron_config=None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        """Build the text model from the HF config and the Neuron config.

        The checkpoint config has a ``vision_config``, so the runner can pass
        ``text_neuron_config`` and ``encoder_neuron_config``. This class is the
        text model only and refuses an encoder config.
        """
        if encoder_neuron_config is not None:
            raise ValueError(
                "This GLM-5.3-Flash implementation has no vision encoder. Remove "
                "the encoder neuron config and send text-only requests."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config) -> None:
        """Accept the GLM-5.3-Flash text model in BF16 or with FP8 block weights.

        Raises:
            ValueError: The text config is not ``glm5_next_text``, uses RoPE in
                the MLA layers, has a quantization other than FP8 with
                128 x 128 blocks, or neuron_config sets a quantization.
        """
        from .config import TEXT_MODEL_TYPE, Glm5NextConfig

        text = _text_config(hf_config)
        text_type = _get(text, "model_type")
        if text_type != TEXT_MODEL_TYPE:
            raise ValueError(
                f"The text config has model_type {text_type!r}. This "
                f"implementation supports the GLM-5.3-Flash text model "
                f"({TEXT_MODEL_TYPE!r}) only."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for "
                "GLM-5.3-Flash. The loader dequantizes the FP8 checkpoint to "
                "BF16. Remove the quantization setting."
            )
        for quant_cfg in (
            _get(hf_config, "quantization_config"),
            _get(text, "quantization_config"),
        ):
            if not quant_cfg:
                continue
            method = _get(quant_cfg, "quant_method")
            block = list(_get(quant_cfg, "weight_block_size") or [])
            if method != "fp8" or block != _FP8_BLOCK:
                raise ValueError(
                    f"The checkpoint quantization {method!r} with blocks "
                    f"{block} is not supported. The loader reads FP8 weights "
                    "with 128 x 128 block scales only."
                )
        config = Glm5NextConfig.from_configs(hf_config)
        if config.qk_rope_head_dim != 0:
            raise ValueError(
                f"qk_rope_head_dim is {config.qk_rope_head_dim}. This "
                "implementation supports NoPE MLA only. Set qk_rope_head_dim to 0."
            )
        if config.num_key_value_heads != config.num_attention_heads:
            raise ValueError(
                f"num_key_value_heads ({config.num_key_value_heads}) differs from "
                f"num_attention_heads ({config.num_attention_heads}). MLA expands "
                "the latent to one key and one value for each query head."
            )
        if config.q_lora_rank is None:
            raise ValueError(
                "q_lora_rank is None. This implementation needs the low-rank "
                "query projection of GLM-5.3-Flash."
            )
        if config.scoring_func != "sigmoid":
            raise ValueError(
                f"scoring_func {config.scoring_func!r} is not supported. The "
                "router of GLM-5.3-Flash uses sigmoid scores."
            )
        if config.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings is True. GLM-5.3-Flash has a separate "
                "lm_head weight."
            )
        if config.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {config.hidden_act!r} is not supported. The MLPs "
                "and the KDA convolution of GLM-5.3-Flash use silu."
            )
        if config.attention_bias:
            raise ValueError(
                "attention_bias is True. The MLA projections of GLM-5.3-Flash "
                "have no bias."
            )
        if config.torch_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"The config dtype {config.torch_dtype} is not supported. Use bfloat16."
            )

    @classmethod
    def _validate_engine_config(cls, hf_config, neuron_config, vllm_config) -> None:
        """Refuse the engine settings that the model does not support.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config; the model checks are then
        skipped.

        Raises:
            ValueError: Speculative decoding, expert parallelism, a dtype other
                than bfloat16, prefix caching, an FP8 KV cache, a recurrent
                state dtype other than the model's, segmented prefill, a prompt
                that can prefill in more than one step, a TP size that does not
                shard the model, or ``max_model_len`` above ``index_topk``.
        """
        if vllm_config is None:
            return
        from .config import Glm5NextConfig

        if vllm_config.speculative_config is not None:
            raise ValueError(
                "Speculative decoding is not supported for GLM-5.3-Flash. Remove "
                "the speculative config."
            )
        parallel_config = vllm_config.parallel_config
        if parallel_config is not None:
            if getattr(parallel_config, "enable_expert_parallel", False):
                raise ValueError(
                    "Expert parallelism is not supported for GLM-5.3-Flash. The "
                    "experts are sharded over the tensor-parallel ranks. Remove "
                    "--enable-expert-parallel."
                )
            validate_tp_size(
                Glm5NextConfig.from_configs(hf_config),
                parallel_config.tensor_parallel_size,
            )
        cache_config = vllm_config.cache_config
        if cache_config is not None:
            if getattr(cache_config, "mamba_cache_mode", "none") not in (None, "none"):
                raise ValueError(
                    "Prefix caching is not supported for GLM-5.3-Flash: the KDA "
                    "layers do not save recurrent checkpoints. Pass "
                    "--no-enable-prefix-caching."
                )
            if cache_config.cache_dtype not in ("auto", "bfloat16"):
                raise ValueError(
                    f"KV cache dtype {cache_config.cache_dtype!r} is not supported. "
                    "Use the BF16 KV cache (--kv-cache-dtype auto)."
                )
            allowed_state_dtypes = {
                "mamba_cache_dtype": ("auto", "bfloat16"),
                "mamba_ssm_cache_dtype": ("auto", "float32"),
            }
            for name, allowed in allowed_state_dtypes.items():
                value = getattr(cache_config, name, "auto")
                if value not in allowed:
                    raise ValueError(
                        f"{name}={value!r} is not supported. The model keeps the "
                        "conv state in bfloat16 and the KDA state in float32. "
                        "Leave the option at 'auto'."
                    )
        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config
        if model_config is None or scheduler_config is None:
            return
        if model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"GLM-5.3-Flash on Neuron supports bfloat16 only, not "
                f"{model_config.dtype}. Serve with --dtype bfloat16."
            )
        cls._validate_serving_config(
            hf_config,
            neuron_config,
            max_model_len=model_config.max_model_len,
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
        )

    @staticmethod
    def _validate_serving_config(
        hf_config,
        neuron_config,
        max_model_len: int,
        max_num_batched_tokens: int,
    ) -> None:
        """Refuse a context or a prefill schedule that the model code does not cover.

        - The MLA layers use dense causal attention in place of the sparse
          attention indexer. The indexer selects ``index_topk`` keys for each
          query, so with at most ``index_topk`` tokens it selects every causal
          key, and the two are equal. ``max_model_len`` must therefore be at
          most ``index_topk``.
        - Each prompt prefills in one step: ``max_num_batched_tokens`` must be
          at least ``max_model_len``, and segmented prefill is not supported.

        Example:
            >>> Glm5NextForConditionalGeneration._validate_serving_config(
            ...     {"text_config": {"model_type": "glm5_next_text"}}, None,
            ...     max_model_len=2048, max_num_batched_tokens=2048)
        """
        from .config import Glm5NextConfig

        config = Glm5NextConfig.from_configs(hf_config)
        if max_model_len > config.index_topk:
            raise ValueError(
                f"max_model_len {max_model_len} is larger than index_topk "
                f"{config.index_topk}. This implementation uses dense causal "
                "attention in place of the sparse attention indexer, which is "
                f"exact only up to {config.index_topk} tokens. Set "
                f"--max-model-len to {config.index_topk} or less."
            )
        if getattr(neuron_config, "kv_segment_size_buckets", None):
            raise ValueError(
                "Segmented prefill is not supported for GLM-5.3-Flash. Remove "
                "kv_segment_size_buckets from neuron_config."
            )
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"GLM-5.3-Flash on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set --max-num-batched-tokens to "
                f"at least --max-model-len."
            )

    # -- vLLM hybrid interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: "VllmConfig") -> list:
        """Return the per-rank state geometry of each KDA layer.

        The platform aligns the attention block to the largest state page. The
        model declares the same geometry in ``get_kv_spec``.
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from .config import Glm5NextConfig, kda_recurrent_layer_spec

        config = Glm5NextConfig.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        specs = []
        for i in range(config.num_hidden_layers):
            if not config.is_linear_layer(i):
                continue
            layer = kda_recurrent_layer_spec(f"layers.{i}.self_attn", config, tp_size)
            specs.append(
                MambaSpec(
                    block_size=-1,
                    shapes=layer.state_shapes,
                    dtypes=layer.state_dtypes,
                    mamba_type=layer.state_backend_type,
                    num_prefill_checkpoint_blocks=layer.state_num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=layer.state_prefill_checkpoint_alignment,
                    num_heads=layer.state_num_heads,
                    tokens_per_state=layer.state_tokens_per_state,
                    tp_replicated=layer.state_tp_replicated,
                )
            )
        return specs

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: "VllmConfig"):
        """Return the (conv, recurrent) state shapes of a KDA layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: "VllmConfig"):
        """Return the (conv, recurrent) state dtypes of a KDA layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes
