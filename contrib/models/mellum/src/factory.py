# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Mellum model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# RoPE types that ``model.compute_rope_inv_freq`` implements.
SUPPORTED_ROPE_TYPES = ("default", "yarn")


def _get(config, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class MellumForCausalLM(nn.Module):
    """Factory that validates the config and selects the Mellum implementation.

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
        """Select and instantiate the appropriate implementation based on config."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import MellumForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Fail at construction with a clear error. A wrong config otherwise gives a
        shape mismatch deep in the kernels.

        Raises:
            ValueError: The checkpoint or the config is not supported.
        """
        # Only the BF16 checkpoint is implemented. Keep the original weights.
        torch_dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Mellum on Neuron supports bfloat16 only, but the dtype is "
                f"{torch_dtype!r}. Use the bfloat16 checkpoint."
            )

        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Mellum on Neuron does not support a quantized checkpoint. "
                "Use the bfloat16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Mellum on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Mellum on Neuron loads a separate lm_head.weight, but the "
                "config ties the word embeddings. Use a checkpoint with "
                "tie_word_embeddings=false."
            )

        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "Mellum on Neuron has no attention bias, but the config sets "
                "attention_bias=true. Use a config without attention bias."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Mellum on Neuron supports SiLU-gated experts only, but "
                f"hidden_act is {hidden_act!r}. Use a config with hidden_act='silu'."
            )

        if not _get(hf_config, "norm_topk_prob", True):
            raise ValueError(
                "Mellum on Neuron renormalizes the top-k router weights, but the "
                "config sets norm_topk_prob=false. Use a config with "
                "norm_topk_prob=true."
            )

        layer_types = _get(hf_config, "layer_types")
        num_hidden_layers = _get(hf_config, "num_hidden_layers")
        if (
            layer_types is not None
            and num_hidden_layers is not None
            and len(layer_types) != num_hidden_layers
        ):
            raise ValueError(
                f"layer_types length ({len(layer_types)}) is not equal to "
                f"num_hidden_layers ({num_hidden_layers}). Correct the config."
            )
        unknown_types = sorted(
            set(layer_types or ()) - {"sliding_attention", "full_attention"}
        )
        if unknown_types:
            raise ValueError(
                f"Mellum on Neuron supports the layer types sliding_attention "
                f"and full_attention, but layer_types has {unknown_types}."
            )

        # The transformers Mellum model applies the window on every sliding
        # layer and has no use_sliding_window switch. A config that turns the
        # window off would get a different model here and in the reference.
        if not _get(hf_config, "use_sliding_window", True):
            raise ValueError(
                "Mellum on Neuron applies sliding_window on the sliding_attention "
                "layers, but the config sets use_sliding_window=false. Use a "
                "config with use_sliding_window=true."
            )

        mlp_layer_types = _get(hf_config, "mlp_layer_types")
        if mlp_layer_types is not None and any(t != "sparse" for t in mlp_layer_types):
            raise ValueError(
                "Mellum on Neuron supports sparse MLP layers only, but "
                f"mlp_layer_types is {mlp_layer_types}. Use a config with "
                "sparse MLP layers."
            )

        from .config import _split_rope_parameters

        config_dict = (
            hf_config.to_dict()
            if isinstance(hf_config, PretrainedConfig)
            else dict(hf_config)
        )
        for name, params in zip(
            ("full_attention", "sliding_attention"),
            _split_rope_parameters(config_dict),
        ):
            rope_type = params.get("rope_type", "default")
            if rope_type not in SUPPORTED_ROPE_TYPES:
                raise ValueError(
                    f"Mellum on Neuron supports the RoPE types "
                    f"{SUPPORTED_ROPE_TYPES}, but the {name} layers use "
                    f"{rope_type!r}."
                )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a default config without a model config, so the prefill check is
        skipped there.

        Raises:
            ValueError: A prefill in more than one step would run without
                segmented prefill.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is not None and scheduler_config is not None:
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
        step attends to the tokens of earlier steps through the paged KV cache
        (``NF.segmented_attention``). With it off, a prefill step runs flash
        attention over its own tokens only. A prompt longer than
        ``max_num_batched_tokens`` then prefills in more than one step, and
        each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> MellumForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Mellum on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
