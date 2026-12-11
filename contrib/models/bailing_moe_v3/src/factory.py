# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the BailingMoeV3 model: config checks and the hybrid interface."""

from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import BailingMoeV3Config, _get, kda_state_layout, resolve_default_rope

_SUPPORTED_DTYPES = (None, torch.bfloat16, "bfloat16")


class BailingMoeV3ForCausalLM(nn.Module):
    """Factory that validates the config and builds the BailingMoeV3 implementation.

    Extends nn.Module to satisfy vLLM's ModelRegistry requirements.

    The model is a hybrid of Kimi delta attention (KDA) and multi-latent
    attention (MLA) layers. vLLM reads the class attributes and the class
    methods below to give each KDA layer a recurrent state page and to size
    the attention block so that one attention page holds one state page.
    """

    # vLLM reads these class attributes to configure a hybrid model.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

    def __init__(
        self,
        hf_config: Any = None,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        # vLLM finds a generative model by the ``vllm_config`` keyword of
        # ``__init__``. The Neuron runner builds the model with
        # ``from_configs``.
        del prefix
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        if hf_config is None:
            raise ValueError(
                "BailingMoeV3ForCausalLM needs hf_config. Build the model with "
                "BailingMoeV3ForCausalLM.from_configs."
            )
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, input_ids, positions, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids):
        raise NotImplementedError(
            "BailingMoeV3 applies the token embedding inside forward. Call "
            "forward with input_ids."
        )

    def compute_logits(self, hidden_states):
        raise NotImplementedError(
            "BailingMoeV3 computes the logits inside forward. Call forward with "
            "sampling_positions."
        )

    # -- Hybrid state interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: Any) -> list:
        """Return the per-rank state page of each KDA layer.

        The platform sizes the attention block from the largest page. The
        model declares the same geometry in its ``RecurrentLayerSpec`` entries
        (both read ``kda_state_layout``).
        """
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        config = BailingMoeV3Config.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        shapes, dtypes = kda_state_layout(config, tp_size)
        return [
            MambaSpec(
                block_size=-1,
                shapes=shapes,
                dtypes=dtypes,
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            )
            for _ in config.kda_layers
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
        cls,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
        **kwargs: Any,
    ) -> nn.Module:
        """Build the model from configs. Returns the implementation directly."""
        if kwargs:
            raise RuntimeError(
                f"BailingMoeV3 got the arguments {sorted(kwargs)}. The model runs "
                "on Model Runner V2 only."
            )
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import BailingMoeV3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the checkpoint config.

        Each check stops at construction with a clear error. Without the
        check, an unsupported value gives a shape error or a silent accuracy
        error later.

        Raises:
            ValueError: The config has a value that the implementation does
                not cover (see the README of this folder).
        """
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for BailingMoeV3. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "BailingMoeV3 on Neuron has no quantized weight path. The config "
                "has a quantization_config. Use a BF16 checkpoint."
            )
        torch_dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
        if torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"BailingMoeV3 on Neuron supports BF16 checkpoints only. The config "
                f"has {torch_dtype!r}."
            )
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "BailingMoeV3 on Neuron needs a separate LM head. The config sets "
                "tie_word_embeddings=True."
            )
        if _get(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError(
                f"BailingMoeV3 on Neuron supports hidden_act='silu' only. The config "
                f"has {_get(hf_config, 'hidden_act')!r}."
            )
        if _get(hf_config, "use_qkv_bias", False) or _get(hf_config, "use_bias", False):
            raise ValueError(
                "BailingMoeV3 on Neuron has no projection bias. The config sets "
                "use_qkv_bias or use_bias."
            )

        # MLA. transformers >= 5 gives default RoPE as a dict with rope_type
        # "default"; resolve_default_rope accepts it and refuses other types.
        resolve_default_rope(hf_config)
        if not _get(hf_config, "rope_interleave", False):
            raise ValueError(
                "BailingMoeV3 on Neuron supports rope_interleave=True only. The "
                "HF code does not implement the other layout."
            )
        if _get(hf_config, "q_lora_rank") is None:
            raise ValueError(
                "BailingMoeV3 on Neuron needs q_lora_rank (a low-rank query "
                "projection). The config has q_lora_rank=None."
            )
        gate_type = _get(hf_config, "gated_attention_proj_granularity_type")
        if gate_type != "head_wise":
            raise ValueError(
                f"BailingMoeV3 on Neuron supports the head_wise attention gate "
                f"only. The config has {gate_type!r}."
            )

        # KDA.
        if not _get(hf_config, "no_kda_lora", False):
            raise ValueError(
                "BailingMoeV3 on Neuron supports no_kda_lora=True only. The config "
                "has low-rank KDA gate projections."
            )
        if _get(hf_config, "kda_lower_bound") is None:
            raise ValueError(
                "BailingMoeV3 on Neuron needs kda_lower_bound: the chunked KDA "
                "prefill relies on a bounded decay. The config has none."
            )

        # MoE.
        num_experts = _get(hf_config, "num_experts")
        if num_experts is not None:
            n_group = _get(hf_config, "n_group", 1)
            topk_group = _get(hf_config, "topk_group", 1)
            top_k = _get(hf_config, "num_experts_per_tok", 1)
            if num_experts % n_group != 0:
                raise ValueError(
                    f"num_experts ({num_experts}) is not divisible by n_group "
                    f"({n_group})."
                )
            if topk_group > n_group or top_k > topk_group * (num_experts // n_group):
                raise ValueError(
                    f"The router cannot select {top_k} experts from {topk_group} "
                    f"of {n_group} groups of {num_experts // n_group} experts."
                )
            score = _get(hf_config, "score_function", "sigmoid")
            if score != "sigmoid":
                raise ValueError(
                    f"BailingMoeV3 on Neuron supports the sigmoid router only. "
                    f"The config has score_function={score!r}."
                )
        for key in ("expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
            limits = _get(hf_config, key)
            if limits is not None and any(limits):
                raise ValueError(
                    f"BailingMoeV3 on Neuron has no SwiGLU clamp. The config sets "
                    f"{key}."
                )

        if _get(hf_config, "num_nextn_predict_layers", 0):
            raise ValueError(
                "BailingMoeV3 on Neuron has no MTP layer. The config sets "
                "num_nextn_predict_layers."
            )

        config = BailingMoeV3Config.from_configs(hf_config)
        if not config.mla_layers or not config.kda_layers:
            raise ValueError(
                "BailingMoeV3 on Neuron needs at least one MLA layer and one KDA "
                f"layer. The config gives the MLA layers {config.mla_layers}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the engine checks are skipped there.

        Raises:
            ValueError: The serving dtype is not BF16, the KV cache or a state
                cache dtype is not the default, prefix caching or speculative
                decoding is on, or a prompt can prefill in more than one step.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"BailingMoeV3 on Neuron keeps the MLA cache in BF16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )
        for name, allowed in (
            ("mamba_cache_dtype", ("auto", "bfloat16")),
            ("mamba_ssm_cache_dtype", ("auto", "float32")),
        ):
            value = getattr(cache_config, name, None) or "auto"
            if value not in allowed:
                raise ValueError(
                    f"BailingMoeV3 on Neuron keeps the KDA conv state in BF16 and "
                    f"the recurrent state in FP32. The engine has {name}="
                    f"{value!r}. Leave it unset."
                )
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
        if getattr(model_config, "dtype", torch.bfloat16) != torch.bfloat16:
            raise ValueError(
                f"BailingMoeV3 on Neuron serves BF16. The engine has dtype="
                f"{model_config.dtype}. Pass --dtype bfloat16."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "BailingMoeV3 on Neuron does not support speculative decoding. "
                "Remove the speculative config."
            )
        cls._validate_serving_config(
            neuron_config,
            max_model_len=model_config.max_model_len,
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
            enable_prefix_caching=bool(
                getattr(cache_config, "enable_prefix_caching", False)
            ),
        )

    @staticmethod
    def _validate_serving_config(
        neuron_config: NeuronConfig | None,
        max_model_len: int,
        max_num_batched_tokens: int,
        enable_prefix_caching: bool,
    ) -> None:
        """Refuse a serving setup that the model code does not cover.

        A prefill step attends to its own tokens only, and each KDA layer keeps
        one state for each request. So a prompt must prefill in one step
        (``max_num_batched_tokens >= max_model_len``), with no segmented
        prefill and no prefix caching.

        Example:
            >>> BailingMoeV3ForCausalLM._validate_serving_config(
            ...     None, 2048, 2048, False)
        """
        if enable_prefix_caching:
            raise ValueError(
                "BailingMoeV3 on Neuron does not support prefix caching. Pass "
                "--no-enable-prefix-caching."
            )
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "BailingMoeV3 on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from neuron_config."
            )
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"BailingMoeV3 on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set --max-num-batched-tokens to "
                f"at least --max-model-len."
            )
