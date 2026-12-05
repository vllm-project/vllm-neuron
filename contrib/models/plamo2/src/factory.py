# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for PLaMo-2 model selection based on platform and configuration."""

from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SUPPORTED_DTYPES = (None, torch.float32, torch.bfloat16, "float32", "bfloat16")


def _get(hf_config, key: str, default=None):
    """Read one field of an HF config object or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def mamba_state_geometry(
    hf_config, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank (conv, SSM) state shapes and dtypes of one Mamba layer.

    The shapes are the ones of ``Plamo2Mamba.state_shapes``. Both states are
    float32.

    Example:
        >>> cfg = {"mamba_num_heads": 32, "hidden_size_per_head": 128,
        ...        "mamba_d_state": 64, "mamba_d_conv": 4}
        >>> mamba_state_geometry(cfg, 8)[0]
        ((512, 3), (4, 128, 64))
    """
    head_dim = _get(hf_config, "hidden_size_per_head") or _get(hf_config, "head_dim")
    heads = _get(hf_config, "mamba_num_heads") // tp_size
    shapes = (
        (heads * head_dim, _get(hf_config, "mamba_d_conv") - 1),
        (heads, head_dim, _get(hf_config, "mamba_d_state")),
    )
    return shapes, (torch.float32, torch.float32)


class Plamo2ForCausalLM(nn.Module):
    """Factory that validates the config and selects the PLaMo-2 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.

    PLaMo-2 is a hybrid model (Mamba-2 and attention layers). vLLM reads the
    class attributes and the class methods below to give each Mamba layer a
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
        """Return the per-rank state page of each Mamba layer.

        The platform sizes the attention block from the largest page. The
        model declares the same geometry in its ``RecurrentLayerSpec``.
        """
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        from .config import is_mamba

        hf_config = vllm_config.model_config.hf_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        shapes, dtypes = mamba_state_geometry(hf_config, tp_size)
        num_layers = _get(hf_config, "num_hidden_layers")
        step = _get(hf_config, "mamba_step")
        return [
            MambaSpec(
                block_size=-1,
                shapes=shapes,
                dtypes=dtypes,
                mamba_type=MambaAttentionBackendEnum.MAMBA2,
            )
            for i in range(num_layers)
            if is_mamba(i, num_layers, step)
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: Any):
        """Return the state shapes of one Mamba layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: Any):
        """Return the state dtypes of one Mamba layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    # -- Construction ---------------------------------------------------------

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
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import Plamo2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the checkpoint config.

        Raises:
            ValueError: The checkpoint dtype is not float32 or bfloat16, the
                model has no Mamba layers, uses full attention layers,
                quantized evaluation, an image projector or a quantization
                config, or neuron_config sets a quantization.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"PLaMo-2 on Neuron supports float32 and bfloat16 checkpoints. "
                f"The config has {torch_dtype!r}."
            )
        if not _get(hf_config, "mamba_enabled", True):
            raise ValueError(
                "PLaMo-2 on Neuron needs mamba_enabled=True. Use a checkpoint "
                "with Mamba layers."
            )
        if _get(hf_config, "full_attention_idx"):
            raise ValueError(
                "PLaMo-2 on Neuron does not support full_attention_idx. Every "
                "attention layer uses rope_local_theta."
            )
        for name in ("eval_attention_n_bit", "eval_mlp_n_bit"):
            if _get(hf_config, name) is not None:
                raise ValueError(
                    f"PLaMo-2 on Neuron does not support quantized evaluation "
                    f"({name}={_get(hf_config, name)!r}). Set it to None."
                )
        if _get(hf_config, "image_feature_size") is not None:
            raise ValueError(
                "PLaMo-2 on Neuron supports the text model only. The config sets "
                "image_feature_size."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "PLaMo-2 on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"PLaMo-2 on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

    @classmethod
    def _validate_engine_config(
        cls, hf_config, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the engine checks are skipped there.

        Raises:
            ValueError: The KV cache dtype is not bfloat16, ``max_model_len``
                is larger than the attention window, prefix caching is on, or a
                prompt can prefill in more than one step.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"PLaMo-2 on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
        cls._validate_serving_config(
            hf_config,
            neuron_config,
            max_model_len=model_config.max_model_len,
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
            enable_prefix_caching=bool(
                getattr(cache_config, "enable_prefix_caching", False)
            ),
        )

    @staticmethod
    def _validate_serving_config(
        hf_config,
        neuron_config: NeuronConfig | None,
        max_model_len: int,
        max_num_batched_tokens: int,
        enable_prefix_caching: bool,
    ) -> None:
        """Refuse a serving setup that the model code does not cover.

        - The attention layers apply no sliding-window mask. A context that
          fits in ``attention_window_size`` does not need the mask, so
          ``max_model_len`` must fit in the window.
        - Each prefill step attends to its own tokens only, and each Mamba
          layer keeps one state for each request. So a prompt must prefill in
          one step (``max_num_batched_tokens >= max_model_len``), with no
          segmented prefill and no prefix caching.

        Example:
            >>> Plamo2ForCausalLM._validate_serving_config(
            ...     {"attention_window_size": 2048}, None, 2048, 2048, False)
        """
        window = _get(hf_config, "attention_window_size")
        if window is not None and max_model_len > window:
            raise ValueError(
                f"max_model_len={max_model_len} is larger than the PLaMo-2 "
                f"attention window ({window}). The attention layers apply no "
                f"window mask. Set --max-model-len to {window} or less."
            )
        if enable_prefix_caching:
            raise ValueError(
                "PLaMo-2 on Neuron does not support prefix caching. Pass "
                "--no-enable-prefix-caching."
            )
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "PLaMo-2 on Neuron does not support segmented prefill. Remove "
                "kv_segment_size_buckets from neuron_config."
            )
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"PLaMo-2 on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set --max-num-batched-tokens to "
                f"at least --max-model-len."
            )
