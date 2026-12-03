# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the ZDTaichu5.0 model (text decoder only)."""

from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import ZDTaichu5_0Config, gdn_state_layout

_SUPPORTED_DTYPES = (None, torch.bfloat16, "bfloat16")


def _get(config: Any, key: str, default=None):
    """Read one field of a config object or of a config dict."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class ZDTaichu5_0_ForConditionalGeneration(nn.Module):
    """Factory that validates the config and selects the ZDTaichu5.0 implementation.

    Extends nn.Module to satisfy vLLM's ModelRegistry requirements.

    The checkpoint is a vision-language model. This implementation serves the
    text decoder only: the vision tower and the projector stay unloaded, and
    the model accepts token inputs only.

    The text decoder is a hybrid of gated delta net (GDN) and attention
    layers. vLLM reads the class attributes and the class methods below to
    give each GDN layer a recurrent state page and to size the attention block
    so that one attention page holds one state page.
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
                "ZDTaichu5_0_ForConditionalGeneration needs hf_config. Build the "
                "model with ZDTaichu5_0_ForConditionalGeneration.from_configs."
            )
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, input_ids, positions, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids):
        raise NotImplementedError(
            "ZDTaichu5.0 applies the token embedding inside forward. Call "
            "forward with input_ids."
        )

    def compute_logits(self, hidden_states):
        raise NotImplementedError(
            "ZDTaichu5.0 computes the logits inside forward. Call forward with "
            "sampling_positions."
        )

    # -- Hybrid state interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: Any) -> list:
        """Return the per-rank state page of each GDN layer.

        The platform sizes the attention block from the largest page. The
        model declares the same geometry in its ``RecurrentLayerSpec``
        entries (both read ``gdn_state_layout``).
        """
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        config = ZDTaichu5_0Config.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        shapes, dtypes = gdn_state_layout(config, tp_size)
        return [
            MambaSpec(
                block_size=-1,
                shapes=shapes,
                dtypes=dtypes,
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            )
            for _ in config.linear_attention_layers
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: Any):
        """Return the state shapes of one GDN layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: Any):
        """Return the state dtypes of one GDN layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    # -- Construction ---------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
        **kwargs: Any,
    ) -> nn.Module:
        # The V1 runner gives text_neuron_config and encoder_neuron_config.
        # This model has no V1 path, so give a clear error.
        if kwargs:
            raise RuntimeError(
                f"ZDTaichu5.0 got the V1 runner arguments {sorted(kwargs)}. The "
                "model runs on Model Runner V2 only."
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

        from .model import ZDTaichu5_0ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the checkpoint config.

        Raises:
            ValueError: The checkpoint is quantized, its text decoder dtype is
                not BF16, ``neuron_config`` sets a quantization other than
                ``bf16``, or the text decoder config has a field that
                ``ZDTaichu5_0Config`` refuses (tied embeddings, an attention
                bias, RoPE scaling, an activation other than SiLU).
        """
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for ZDTaichu5.0. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "A quantized ZDTaichu5.0 checkpoint is not supported. Use the "
                "BF16 checkpoint."
            )
        config = ZDTaichu5_0Config.from_configs(hf_config)
        if config.torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"ZDTaichu5.0 on Neuron supports BF16 checkpoints. The text "
                f"config has {config.torch_dtype!r}."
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
                f"ZDTaichu5.0 on Neuron keeps the KV cache in BF16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )
        for name, allowed in (
            ("mamba_cache_dtype", ("auto", "bfloat16")),
            ("mamba_ssm_cache_dtype", ("auto", "float32")),
        ):
            value = getattr(cache_config, name, None) or "auto"
            if value not in allowed:
                raise ValueError(
                    f"ZDTaichu5.0 on Neuron keeps the GDN conv state in BF16 and "
                    f"the recurrent state in FP32. The engine has {name}="
                    f"{value!r}. Leave it unset."
                )
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
        if getattr(model_config, "dtype", torch.bfloat16) != torch.bfloat16:
            raise ValueError(
                f"ZDTaichu5.0 on Neuron serves BF16. The engine has dtype="
                f"{model_config.dtype}. Pass --dtype bfloat16."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "ZDTaichu5.0 on Neuron does not support speculative decoding. "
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

        A prefill step attends to its own tokens only, and each GDN layer keeps
        one state for each request. So a prompt must prefill in one step
        (``max_num_batched_tokens >= max_model_len``), with no segmented
        prefill and no prefix caching.

        Example:
            >>> ZDTaichu5_0_ForConditionalGeneration._validate_serving_config(
            ...     None, 2048, 2048, False)
        """
        if enable_prefix_caching:
            raise ValueError(
                "ZDTaichu5.0 on Neuron does not support prefix caching. Pass "
                "--no-enable-prefix-caching."
            )
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "ZDTaichu5.0 on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from neuron_config."
            )
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"ZDTaichu5.0 on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set --max-num-batched-tokens to "
                f"at least --max-model-len."
            )
