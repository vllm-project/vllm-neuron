# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for ChatGLM model selection based on configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def validate_chatglm_config(hf_config, tp_size: int) -> None:
    """Check that the implementation supports a ChatGLM config at a TP size.

    Args:
        hf_config: The HF config object or a config dict.
        tp_size: The tensor parallel size.

    Raises:
        ValueError: If the TP size or the architecture is not supported.

    Example:
        >>> validate_chatglm_config({"num_attention_heads": 32,
        ...     "multi_query_group_num": 2, "ffn_hidden_size": 13696,
        ...     "padded_vocab_size": 65024, "kv_channels": 128}, 8)
    """
    heads = _get(hf_config, "num_attention_heads")
    mqa = _get(hf_config, "multi_query_attention", True)
    kv = _get(hf_config, "multi_query_group_num", 1) if mqa else heads
    ffn = _get(hf_config, "ffn_hidden_size")
    vocab = _get(hf_config, "padded_vocab_size")
    head_dim = _get(hf_config, "kv_channels")

    if not _get(hf_config, "original_rope", True):
        raise ValueError(
            "ChatGLM with original_rope=False is not supported on Neuron. "
            "Use a checkpoint with original_rope=True."
        )
    if not _get(hf_config, "rmsnorm", True):
        raise ValueError(
            "ChatGLM with rmsnorm=False (LayerNorm) is not supported on Neuron. "
            "Use a checkpoint with rmsnorm=True."
        )
    if not _get(hf_config, "post_layer_norm", True):
        raise ValueError(
            "ChatGLM with post_layer_norm=False is not supported on Neuron. "
            "Use a checkpoint with post_layer_norm=True."
        )
    if _get(hf_config, "apply_residual_connection_post_layernorm", False):
        raise ValueError(
            "ChatGLM with apply_residual_connection_post_layernorm=True is not "
            "supported on Neuron. Use a checkpoint with the value False."
        )
    if _get(hf_config, "add_bias_linear", False):
        raise ValueError(
            "ChatGLM with add_bias_linear=True is not supported on Neuron. "
            "Use a checkpoint with the value False."
        )
    if _get(hf_config, "quantization_bit", 0):
        raise ValueError(
            "ChatGLM int quantization (quantization_bit) is not supported on "
            "Neuron. Use the original unquantized checkpoint."
        )
    if _get(hf_config, "quantization_config", None):
        raise ValueError(
            "Quantized ChatGLM checkpoints (quantization_config) are not "
            "supported on Neuron. Use the original unquantized checkpoint."
        )
    if _get(hf_config, "pre_seq_len", None):
        raise ValueError(
            "ChatGLM P-tuning prefix (pre_seq_len) is not supported on Neuron. "
            "Use a checkpoint without pre_seq_len."
        )
    if head_dim is None or head_dim > 128 or head_dim % 4 != 0:
        raise ValueError(
            f"kv_channels ({head_dim}) is not supported. Use a value that is "
            "a multiple of 4 and not larger than 128."
        )
    if heads % tp_size != 0 or (heads // tp_size) % 2 != 0:
        raise ValueError(
            f"num_attention_heads ({heads}) does not fit TP size {tp_size}. "
            "Use a TP size that gives an even number of heads on each rank."
        )
    if not (kv % tp_size == 0 or tp_size % kv == 0):
        raise ValueError(
            f"multi_query_group_num ({kv}) does not fit TP size {tp_size}. "
            "Use a TP size that divides the group count or is a multiple of it."
        )
    if (heads // kv) % max(1, tp_size // kv) != 0:
        raise ValueError(
            f"The Q heads of one KV group ({heads // kv}) do not divide across "
            f"TP size {tp_size}. Use a smaller TP size."
        )
    if ffn % tp_size != 0:
        raise ValueError(
            f"ffn_hidden_size ({ffn}) is not divisible by TP size {tp_size}. "
            "Use a TP size that divides ffn_hidden_size."
        )
    if vocab % tp_size != 0:
        raise ValueError(
            f"padded_vocab_size ({vocab}) is not divisible by TP size {tp_size}. "
            "Use a TP size that divides padded_vocab_size."
        )


def check_prefill_fits_one_step(
    max_model_len: int, max_num_batched_tokens: int, segmented_prefill: bool
) -> None:
    """Reject a prefill that can split into steps without segmented prefill.

    Without segmented prefill, the prefill path attends only to the tokens of
    the current step (``NF.flash_attention`` over the K/V it just projected).
    A prompt that is longer than ``max_num_batched_tokens`` prefills in more
    than one step, and the later steps would then ignore the earlier tokens.
    A prompt prefills in one step when ``max_num_batched_tokens`` is at least
    ``max_model_len``.

    Args:
        max_model_len: The maximum model length of the engine.
        max_num_batched_tokens: The token budget of one scheduler step.
        segmented_prefill: True when the engine runs segmented prefill.

    Raises:
        ValueError: If a prompt can prefill in more than one step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048, segmented_prefill=False)
    """
    if segmented_prefill or max_num_batched_tokens >= max_model_len:
        return
    raise ValueError(
        f"ChatGLM with max_num_batched_tokens ({max_num_batched_tokens}) smaller "
        f"than max_model_len ({max_model_len}) needs segmented prefill, and "
        "segmented prefill is off for this configuration. A prompt longer than "
        "one step would attend only to its last chunk. Set "
        "--max-num-batched-tokens to max_model_len or more, or enable "
        "segmented prefill with neuron_config kv_segment_size_buckets."
    )


def _validate_engine_config() -> None:
    """Apply ``check_prefill_fits_one_step`` to the current vLLM config.

    The model runner builds the model inside ``set_current_vllm_config``. A
    model built outside that context (for example in a unit test) has no
    engine config, and the check does not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    max_model_len = model_config.max_model_len
    budget = scheduler_config.max_num_batched_tokens
    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    segmented = segmented_prefill_enabled(
        neuron_config_dict,
        budget,
        max_model_len,
        vllm_config.cache_config.cache_dtype,
    )
    check_prefill_fits_one_step(max_model_len, budget, segmented)


class ChatGLMForCausalLM(nn.Module):
    """Factory that validates the config and selects the ChatGLM implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory stores the selected implementation and sends forward() calls
    to it.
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
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config. Then make the BF16 implementation."""
        from vllm.distributed.parallel_state import get_tp_group

        validate_chatglm_config(hf_config, get_tp_group().world_size)
        _validate_engine_config()

        from .model import ChatGLMForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)
