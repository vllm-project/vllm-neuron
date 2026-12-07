# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Phi-4-multimodal text decoder on Neuron."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


def _get(config, key: str, default=None):
    """Read ``key`` from an HF config object or from a config dict."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _current_vllm_config():
    """Return the active vLLM config, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


def select_long_rope(hf_config: PretrainedConfig, max_model_len: int | None) -> bool:
    """Return True if the engine must use the LongRoPE long factors.

    vLLM selects the factor set once per engine: its
    ``Phi3LongRoPEScaledRotaryEmbedding``
    (``vllm/model_executor/layers/rotary_embedding/phi3_long_rope_scaled_rope.py``)
    uses the long factors when ``max_model_len`` is larger than
    ``original_max_position_embeddings``. This function makes the same choice.
    Without a vLLM config (``max_model_len`` is None) the short factors apply.

    Example:
        >>> select_long_rope({"original_max_position_embeddings": 4096}, 4096)
        False
        >>> select_long_rope({"original_max_position_embeddings": 4096}, 8192)
        True
    """
    original_max = _get(hf_config, "original_max_position_embeddings")
    if original_max is None:
        rope_parameters = _get(hf_config, "rope_parameters") or {}
        original_max = rope_parameters.get("original_max_position_embeddings")
    if original_max is None or max_model_len is None:
        return False
    return max_model_len > original_max


class Phi4MMForCausalLM(nn.Module):
    """Factory that validates the config and builds the text decoder.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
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
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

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
        """Validate the configs, then build the BF16 text decoder."""
        cls._validate_config(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        vllm_config = _current_vllm_config()
        cls._validate_engine_config(neuron_config, vllm_config)

        from .model import Phi4MMForCausalLM as Model

        model_config = getattr(vllm_config, "model_config", None)
        use_long_rope = select_long_rope(
            hf_config, getattr(model_config, "max_model_len", None)
        )
        logger.info(
            "Phi-4-multimodal text decoder. LongRoPE factor set: %s.",
            "long" if use_long_rope else "short",
        )
        return Model.from_configs(hf_config, neuron_config, use_long_rope=use_long_rope)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Reject a model configuration that this implementation does not support.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives wrong outputs or a shape error deep in the
        kernels.
        """
        from .config import SUPPORTED_ROPE_TYPES, Phi4MMConfig

        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Phi-4-multimodal on Neuron supports only bfloat16, got "
                f"{torch_dtype!r}. Set --dtype bfloat16."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Phi-4-multimodal on Neuron does not support quantized "
                "checkpoints. The config has a quantization_config. Use the BF16 "
                "checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Phi-4-multimodal on Neuron does not support neuron_config "
                f"quantization {quantization!r}. Leave it unset or set it to 'bf16'."
            )
        for flag in ("attention_bias", "mlp_bias", "lm_head_bias"):
            if _get(hf_config, flag, False):
                raise ValueError(
                    f"Phi-4-multimodal on Neuron does not support {flag}=True. "
                    f"Use a checkpoint without this bias."
                )
        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Phi-4-multimodal on Neuron supports only hidden_act='silu', "
                f"got {hidden_act!r}."
            )
        if not _get(hf_config, "tie_word_embeddings", True):
            raise ValueError(
                "Phi-4-multimodal on Neuron reads the LM head from "
                "model.embed_tokens.weight, so it needs tie_word_embeddings=True."
            )
        sliding_window = _get(hf_config, "sliding_window")
        max_pos = _get(hf_config, "max_position_embeddings")
        if sliding_window is not None and max_pos is not None:
            if sliding_window < max_pos:
                raise ValueError(
                    f"sliding_window ({sliding_window}) is smaller than "
                    f"max_position_embeddings ({max_pos}). This implementation "
                    f"supports only full causal attention."
                )
        rope_type = Phi4MMConfig.from_configs(hf_config).rope_type
        if rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"Phi-4-multimodal on Neuron does not support rope_type "
                f"{rope_type!r}. Use one of {SUPPORTED_ROPE_TYPES}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the prefill check is skipped
        there.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, or a prefill
                in more than one step would run without segmented prefill.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"Phi-4-multimodal on Neuron keeps the KV cache in bfloat16. The "
                f"engine has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype "
                f"unset."
            )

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
        step attends to the tokens of earlier steps through the paged KV cache.
        With it off, a prefill step runs causal attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> Phi4MMForCausalLM._validate_prefill_config(None, 4096, 4096)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Phi-4-multimodal on Neuron needs segmented prefill when a "
                f"prompt can prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). Set "
                f"kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
