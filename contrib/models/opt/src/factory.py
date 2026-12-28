# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for OPT model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _cfg(hf_config, name, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def check_prefill_fits_one_step(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
) -> None:
    """Reject a scheduler setup that can split a prompt without segmented prefill.

    The prefill path without segmented prefill attends only to the tokens of
    the current step. When ``max_num_batched_tokens`` is smaller than
    ``max_model_len``, vLLM can prefill one prompt in more than one step, and a
    later step would then ignore the tokens of the earlier steps. Segmented
    prefill reads those tokens from the KV cache, so that setup is valid.

    Raises:
        ValueError: If a prompt can need more than one prefill step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048, segmented_prefill=False)
        >>> check_prefill_fits_one_step(512, 2048, segmented_prefill=True)
    """
    if max_num_batched_tokens >= max_model_len or segmented_prefill:
        return
    raise ValueError(
        f"OPT with max_num_batched_tokens={max_num_batched_tokens} below "
        f"max_model_len={max_model_len} needs segmented prefill: a prompt "
        "longer than max_num_batched_tokens prefills in more than one step, "
        "and without segmented prefill a later step does not attend to the "
        "tokens of the earlier steps. Set max_num_batched_tokens to "
        "max_model_len."
    )


def check_engine_config(max_position_embeddings: int) -> None:
    """Check the engine settings that the model depends on.

    Four settings of the engine being built matter here: the model dtype (the
    implementation computes in BF16 only), the model length (the learned
    position table has ``max_position_embeddings`` positions, so a longer
    model length has no positions), the KV cache dtype (the model writes and
    reads a BF16 cache only, so it rejects an FP8 cache) and the prefill steps
    (``check_prefill_fits_one_step``). The engine builds the model inside
    vLLM's config context. Outside that context (for example a unit test that
    builds the model directly) there is no engine, so there is nothing to
    check.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return
    dtype = vllm_config.model_config.dtype
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, dtype)
    if dtype != torch.bfloat16:
        raise ValueError(
            f"OPT on Neuron supports only the bfloat16 model dtype, got {dtype}. "
            "Set --dtype bfloat16."
        )
    max_model_len = vllm_config.model_config.max_model_len
    if max_model_len > max_position_embeddings:
        raise ValueError(
            f"OPT with max_model_len={max_model_len} is not supported: the "
            f"learned position table has {max_position_embeddings} positions. "
            f"Set max_model_len to {max_position_embeddings} or less."
        )
    cache_dtype = vllm_config.cache_config.cache_dtype
    if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
        raise ValueError(
            f"OPT does not support kv_cache_dtype={cache_dtype!r}. "
            "Use the default kv_cache_dtype."
        )
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    neuron_config = (vllm_config.additional_config or {}).get("neuron_config") or {}
    check_prefill_fits_one_step(
        max_num_batched_tokens,
        max_model_len,
        segmented_prefill_enabled(
            neuron_config, max_num_batched_tokens, max_model_len, cache_dtype
        ),
    )


class OPTForCausalLM(nn.Module):
    """Factory that validates the config and selects the OPT implementation.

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
        """Validate the config and the engine settings, then make the model."""
        cls._validate_config(hf_config, neuron_config)
        check_engine_config(_cfg(hf_config, "max_position_embeddings", 2048))

        from .model import OPTForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        An unsupported variant raises a ValueError at construction. Otherwise it
        can fail later as a shape mismatch in a kernel.
        """
        # The implementation has the pre-LayerNorm path only (opt-350m is post-LN).
        if not _cfg(hf_config, "do_layer_norm_before", True):
            raise ValueError(
                "OPT with do_layer_norm_before=False is not supported. "
                "Use an OPT variant with pre-LayerNorm."
            )
        hidden_size = _cfg(hf_config, "hidden_size")
        proj_dim = _cfg(hf_config, "word_embed_proj_dim", hidden_size)
        if proj_dim != hidden_size:
            raise ValueError(
                f"OPT word_embed_proj_dim ({proj_dim}) is not equal to hidden_size "
                f"({hidden_size}). The project_in/project_out layers are not "
                "supported."
            )
        act = _cfg(hf_config, "activation_function", "relu")
        if act != "relu":
            raise ValueError(
                f"OPT activation_function {act!r} is not supported. Use 'relu'."
            )
        if not _cfg(hf_config, "enable_bias", True):
            raise ValueError(
                "OPT with enable_bias=False is not supported. Use a biased variant."
            )
        if not _cfg(hf_config, "layer_norm_elementwise_affine", True):
            raise ValueError(
                "OPT with layer_norm_elementwise_affine=False is not supported."
            )
        if not _cfg(hf_config, "tie_word_embeddings", True):
            raise ValueError(
                "OPT with tie_word_embeddings=False is not supported. The LM head "
                "of this implementation loads the token embedding."
            )
