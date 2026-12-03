# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for TeleChat2 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import TeleChat2Config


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
        f"TeleChat2 with max_num_batched_tokens ({max_num_batched_tokens}) smaller "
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
    from vllm.config.vllm import get_current_vllm_config_or_none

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


class TeleChatForCausalLM(nn.Module):
    """Factory that validates config and selects the TeleChat2 implementation.

    The checkpoint ``architectures`` field is ``TeleChatForCausalLM``. This
    class extends nn.Module to satisfy vLLM's ModelRegistry requirements. The
    factory stores the selected implementation and delegates forward() calls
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
        _validate_engine_config()

        from .model import TeleChatForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @staticmethod
    def _tp_world_size() -> int:
        from vllm.distributed.parallel_state import get_tp_group

        try:
            return get_tp_group().world_size
        except AssertionError:
            # The TP group is not initialized (for example, in a config-only test).
            return 1

    @staticmethod
    def _max_model_len() -> int | None:
        from vllm.config.vllm import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        model_config = getattr(vllm_config, "model_config", None)
        return getattr(model_config, "max_model_len", None)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Fail at construction with a clear error. A misconfigured model can
        otherwise show only as a shape mismatch in the kernels.
        """
        config = TeleChat2Config.from_configs(hf_config, neuron_config)

        # Only the BF16 dense variant is implemented.
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "TeleChat2 on Neuron supports only unquantized BF16 checkpoints. "
                "Use a checkpoint without quantization_config."
            )
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"TeleChat2 on Neuron does not support quantization {quantization!r}. "
                "Set quantization to 'bf16' or leave it unset."
            )
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"TeleChat2 on Neuron supports only bfloat16, got {config.torch_dtype}. "
                "Use --dtype bfloat16."
            )

        if config.embed_layernorm:
            raise ValueError(
                "TeleChat2 with embed_layernorm=True is not supported. "
                "Use a checkpoint with embed_layernorm=False."
            )
        if config.apply_residual_connection_post_layernorm:
            raise ValueError(
                "TeleChat2 with apply_residual_connection_post_layernorm=True is "
                "not supported. Use a checkpoint with the value False."
            )
        if config.tie_word_embeddings:
            raise ValueError(
                "TeleChat2 with tied word embeddings is not supported. "
                "Use a checkpoint with a separate lm_head."
            )
        if config.num_attention_heads % config.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({config.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({config.num_key_value_heads})."
            )

        tp = cls._tp_world_size()
        for name, value in (
            ("num_attention_heads", config.num_attention_heads),
            ("intermediate_size", config.intermediate_size),
            ("vocab_size", config.vocab_size),
        ):
            if value % tp != 0:
                raise ValueError(
                    f"{name} ({value}) is not divisible by the TP degree ({tp}). "
                    "Use a TP degree that divides it, for example 16."
                )
        kv = config.num_key_value_heads
        if kv % tp != 0 and tp % kv != 0:
            raise ValueError(
                f"num_key_value_heads ({kv}) and the TP degree ({tp}) do not divide "
                "each other. Use a TP degree that divides the KV head count."
            )

        # The HF RoPE changes its base (NTK scaling) for a sequence longer than
        # training_seqlen. This implementation has only the unscaled RoPE.
        max_model_len = cls._max_model_len()
        if max_model_len is not None and max_model_len > config.training_seqlen:
            raise ValueError(
                f"max_model_len ({max_model_len}) is larger than training_seqlen "
                f"({config.training_seqlen}). TeleChat2 NTK RoPE scaling is not "
                f"supported. Set --max-model-len to {config.training_seqlen} or less."
            )
