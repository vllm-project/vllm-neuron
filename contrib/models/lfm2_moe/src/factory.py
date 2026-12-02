# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for LFM2-MoE model selection.

vLLM inspects the registered class when it builds the model config, in the
front-end process, before any Neuron worker exists. Its text-generation
interface requires ``__init__`` with ``vllm_config``, ``embed_input_ids``,
``forward(input_ids, positions, ...)`` and ``compute_logits``. The Neuron
runner builds the model through ``from_configs``, so the other methods only
satisfy these checks.

The class does not declare vLLM's ``IsHybrid`` interface (vLLM's own
``Lfm2MoeForCausalLM`` does). vLLM therefore treats the model as an attention
model, and the conv state of each ShortConv layer lives in normal KV-cache
blocks (see ``model.py``).
"""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_LAYER_TYPES = ("conv", "full_attention")


def _get(hf_config: PretrainedConfig | dict, key: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def _config_dtype(hf_config: PretrainedConfig | dict) -> Any:
    """Return the checkpoint dtype. transformers 5 names the field ``dtype``."""
    dtype = _get(hf_config, "dtype")
    if dtype is None and isinstance(hf_config, dict):
        dtype = hf_config.get("torch_dtype")
    return dtype


def _rope_type(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class Lfm2MoeForCausalLM(nn.Module):
    """Factory that validates the config and selects the LFM2-MoE implementation.

    Extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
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
        raise NotImplementedError("vllm-neuron embeds the tokens inside forward()")

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("vllm-neuron runs the LM head inside forward()")

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config. Then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_scheduler_config()
        from .model import Lfm2MoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        LFM2-MoE supports BF16 checkpoints with default RoPE only. Stop at
        construction with a clear error: an unsupported configuration otherwise
        fails with a shape error deep in the kernels, or gives wrong results.
        """
        torch_dtype = _config_dtype(hf_config)
        if torch_dtype is not None and torch_dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"LFM2-MoE on Neuron supports only bfloat16 checkpoints. The "
                f"config has dtype {torch_dtype!r}."
            )
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for LFM2-MoE. "
                "Use None or 'bf16'."
            )
        quant_cfg = _get(hf_config, "quantization_config")
        if quant_cfg is None and hasattr(hf_config, "to_dict"):
            quant_cfg = hf_config.to_dict().get("quantization_config")
        if quant_cfg is not None:
            raise ValueError(
                "Quantized LFM2-MoE checkpoints are not supported. "
                "Use a BF16 checkpoint."
            )
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"LFM2-MoE on Neuron supports only the default RoPE. The config "
                f"has rope_type={rope_type!r}."
            )
        layer_types = _get(hf_config, "layer_types") or []
        unknown = sorted({t for t in layer_types if t not in _LAYER_TYPES})
        if unknown:
            raise ValueError(
                f"LFM2-MoE on Neuron supports the layer types {list(_LAYER_TYPES)}. "
                f"The config has {unknown}."
            )
        if _get(hf_config, "conv_bias", False):
            raise ValueError(
                "LFM2-MoE ShortConv with conv_bias=True is not supported. "
                "Use a checkpoint with conv_bias=False."
            )

    @classmethod
    def _validate_scheduler_config(cls) -> None:
        """Reject a prefill that splits a prompt without segmented prefill.

        Read the token budget, the context length and the KV-cache dtype from
        the current vLLM config. Outside an engine (no current config), skip
        the check.
        """
        from vllm.config.vllm import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        cls._validate_prefill_chunking(
            (vllm_config.additional_config or {}).get("neuron_config") or {},
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
            cache_dtype=vllm_config.cache_config.cache_dtype,
        )

    @staticmethod
    def _validate_prefill_chunking(
        neuron_config_dict: dict,
        max_num_batched_tokens: int,
        max_model_len: int,
        cache_dtype: str | None = "auto",
    ) -> None:
        """Stop when a prefill step can miss the earlier tokens of its prompt.

        Without segmented prefill, the prefill attention reads only the tokens
        of the current step. A prompt longer than ``max_num_batched_tokens``
        then prefills in more than one step, and each later step ignores the
        tokens before it. The plugin's ``segmented_prefill_enabled`` gives the
        decision of the model runner.

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and
                segmented prefill is off.
        """
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        if max_num_batched_tokens >= max_model_len:
            return
        if segmented_prefill_enabled(
            neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
        ):
            return
        raise ValueError(
            f"LFM2-MoE on Neuron needs max_num_batched_tokens >= max_model_len "
            f"when segmented prefill is off. max_num_batched_tokens is "
            f"{max_num_batched_tokens} and max_model_len is {max_model_len}, so "
            f"a long prompt prefills in more than one step, and the prefill "
            f"attention of a later step does not read the earlier tokens. Set "
            f"max_num_batched_tokens to max_model_len, or turn segmented "
            f"prefill on (kv_segment_size_buckets in neuron_config)."
        )
