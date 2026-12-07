# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Limite model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(config, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class LimiteForCausalLM(nn.Module):
    """Factory that validates the config and selects the Limite implementation.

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
        """Validate the config, then make the implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import LimiteForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. Do not let an unsupported
        configuration fail later as a shape mismatch.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Limite on Neuron supports bfloat16 only, but the dtype is "
                f"{torch_dtype!r}. Set the dtype to bfloat16."
            )

        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "Limite on Neuron has no quantized weight path. "
                "Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Limite on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        num_layers = int(_get(hf_config, "num_hidden_layers"))
        head_dim = int(_get(hf_config, "head_dim"))

        softcap = dict(_get(hf_config, "softcap_logits") or {})
        if softcap.get("kind", "sigmoid") != "sigmoid" or not {"a", "b", "c"} <= set(
            softcap
        ):
            raise ValueError(
                f"softcap_logits {softcap!r} is not supported. "
                "Limite on Neuron supports the sigmoid soft cap with a, b and c."
            )

        mode = _get(hf_config, "lm_head_precision_mode", "oracle_exact")
        if mode != "oracle_exact":
            raise ValueError(
                f"lm_head_precision_mode {mode!r} is not supported. "
                "Use 'oracle_exact' (BF16 LM head, then float32 soft cap)."
            )

        if _get(hf_config, "ve_layers") and int(_get(hf_config, "ve_dim")) > head_dim:
            raise ValueError(
                f"ve_dim ({_get(hf_config, 've_dim')}) is larger than head_dim "
                f"({head_dim}). This value embedding layout is not supported."
            )

        hidden_size = int(_get(hf_config, "hidden_size"))
        for name in ("attn_gate_channels", "ve_gate_channels"):
            channels = int(_get(hf_config, name, 0) or 0)
            if channels > hidden_size:
                raise ValueError(
                    f"{name} ({channels}) is larger than hidden_size ({hidden_size}). "
                    "Check the checkpoint config."
                )

        mudd_taps = int(_get(hf_config, "mudd_taps", 0) or 0)
        tap_idx = dict(_get(hf_config, "mudd_tap_idx") or {})
        if tap_idx and not _get(hf_config, "mudd_mlp", True):
            raise ValueError(
                "mudd_mlp is false. Limite on Neuron supports the paired MUDD "
                "mix only. Use a checkpoint with mudd_mlp true."
            )
        for layer, taps in tap_idx.items():
            layer = int(layer)
            if not 0 <= layer < num_layers or len(taps) > mudd_taps:
                raise ValueError(
                    f"mudd_tap_idx entry {layer}: {taps} is not valid for "
                    f"{num_layers} layers and {mudd_taps} taps. Check the config."
                )
            if any(int(t) > layer or int(t) < 0 for t in taps):
                raise ValueError(
                    f"mudd_tap_idx entry {layer}: {taps} reads a later layer. "
                    "Each tap must be in the range [0, layer]."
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
                f"Limite on Neuron keeps the KV cache in bfloat16. The engine has "
                f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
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
        With it off, a prefill step runs flash attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> LimiteForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Limite on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
