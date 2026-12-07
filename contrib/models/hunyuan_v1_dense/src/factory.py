# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for HunYuan Dense V1 model selection based on configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class HunYuanDenseV1ForCausalLM(nn.Module):
    """Factory that validates config and selects the HunYuan Dense V1 implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The factory stores the selected implementation and delegates forward() calls to it.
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
        """Delegate forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create model from configs. Returns the selected implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Select and instantiate the implementation based on config."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import HunYuanDenseV1ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the model supports the configuration.

        Stop at construction with a clear error. A configuration that the model
        does not support otherwise gives a shape error deep in the kernels.
        """
        from .config import _rope_alpha

        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"HunYuan Dense V1 on Neuron supports only bfloat16, got "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        # Cross-layer attention shares KV between layers. This implementation
        # does not support it.
        if getattr(hf_config, "use_cla", False):
            raise ValueError(
                "HunYuan Dense V1 with use_cla=True is not supported. "
                "Use a checkpoint with use_cla=False."
            )
        if not getattr(hf_config, "use_qk_norm", True):
            raise ValueError(
                "HunYuan Dense V1 with use_qk_norm=False is not supported. "
                "Use a checkpoint with use_qk_norm=True."
            )
        for flag in ("attention_bias", "mlp_bias"):
            if getattr(hf_config, flag, False):
                raise ValueError(
                    f"HunYuan Dense V1 with {flag}=True is not supported. "
                    f"Use a checkpoint with {flag}=False."
                )

        rope = getattr(hf_config, "rope_parameters", None) or getattr(
            hf_config, "rope_scaling", None
        )
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type", "default"))
            if rope_type not in ("default", "dynamic"):
                raise ValueError(
                    f"HunYuan Dense V1 RoPE type {rope_type!r} is not supported. "
                    "Use the 'default' or the 'dynamic' NTK-alpha RoPE."
                )
            if rope_type == "dynamic" and _rope_alpha(rope) is None:
                raise ValueError(
                    "Dynamic RoPE without an alpha value is not supported. "
                    "Set rope_scaling.alpha in the model config."
                )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the prefill path depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the check is skipped there.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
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
        step attends to the tokens of the earlier steps through the paged KV
        cache (``NF.segmented_attention``). With it off, a prefill step runs
        causal attention over its own tokens only (``NF.flash_attention``). A
        prompt longer than ``max_num_batched_tokens`` then prefills in more
        than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> HunYuanDenseV1ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"HunYuan Dense V1 on Neuron needs segmented prefill when a "
                f"prompt can prefill in more than one step "
                f"(max_num_batched_tokens={max_num_batched_tokens} < "
                f"max_model_len={max_model_len}). Set kv_segment_size_buckets "
                f"in neuron_config, or set max_num_batched_tokens to "
                f"max_model_len."
            )
