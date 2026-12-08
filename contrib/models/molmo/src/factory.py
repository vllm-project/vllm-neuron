# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Molmo text decoder.

The registered class for the checkpoint architecture ``MolmoForCausalLM``. It
validates the configuration and builds the BF16 text decoder of ``model.py``.
The model serves text generation only: the vision backbone is not
implemented, and the class does not implement vLLM's multimodal interface, so
vLLM serves the checkpoint as a text model.

vLLM ships its own class for ``MolmoForCausalLM``, which takes text and image
input. Registering this factory replaces it, so with this folder installed
vLLM does not accept image input for the architecture.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import MolmoTextConfig


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    kv_segment_size_buckets: list[int] | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on (``kv_segment_size_buckets`` set), a prefill
    chunk attends to the KV cache of the earlier chunks. With it off, the
    prefill attention sees only the tokens of the current step. A prompt must
    then prefill in one step, so the token budget of a step must hold
    ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(1024, 4096, [1024])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or set "
            "kv_segment_size_buckets in neuron_config."
        )


def check_kv_cache_dtype(cache_dtype: str) -> None:
    """Reject a KV cache dtype other than the BF16 compute dtype.

    The checkpoint has no KV cache scales, and this model writes and reads a
    BF16 KV cache only.

    Example:
        >>> check_kv_cache_dtype("auto")
    """
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"KV cache dtype {cache_dtype!r} is not supported for the Molmo text "
            "decoder. Use --kv-cache-dtype auto."
        )


def check_model_dtype(dtype: torch.dtype) -> None:
    """Reject a serving dtype other than BF16.

    The model computes in BF16 and casts the FP32 checkpoint weights to BF16,
    so another ``--dtype`` would not take effect.

    Example:
        >>> check_model_dtype(torch.bfloat16)
    """
    if dtype != torch.bfloat16:
        raise ValueError(
            f"dtype {dtype} is not supported for the Molmo text decoder. Use "
            "--dtype bfloat16."
        )


def check_decode_context_parallel(dcp_size: int) -> None:
    """Reject decode context parallelism, which this model does not implement.

    Example:
        >>> check_decode_context_parallel(1)
    """
    if dcp_size > 1:
        raise ValueError(
            f"decode_context_parallel_size {dcp_size} is not supported for the "
            "Molmo text decoder. Set it to 1."
        )


def check_prompt_embeds(enable_prompt_embeds: bool) -> None:
    """Reject prompt embeddings, which this model does not implement.

    Example:
        >>> check_prompt_embeds(False)
    """
    if enable_prompt_embeds:
        raise ValueError(
            "Prompt embeddings are not supported for the Molmo text decoder. "
            "Unset --enable-prompt-embeds."
        )


def _check_vllm_config(text_config: MolmoTextConfig) -> None:
    """Run the vLLM config checks of this model in the current vLLM process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    neuron_config = text_config.neuron_config
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )
    check_model_dtype(model_config.dtype)
    check_prompt_embeds(bool(getattr(model_config, "enable_prompt_embeds", False)))
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None:
        check_kv_cache_dtype(str(cache_config.cache_dtype))
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if parallel_config is not None:
        check_decode_context_parallel(
            int(getattr(parallel_config, "decode_context_parallel_size", 1) or 1)
        )


class MolmoForCausalLM(nn.Module):
    """Factory that validates the config and builds the text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not declare vLLM's multimodal interface, so vLLM creates no
    multimodal config and no multimodal processor for the model. The Neuron
    model runner builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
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
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder.

        The Neuron model runner passes ``text_neuron_config`` and
        ``encoder_neuron_config`` when it builds a multimodal model. This model
        has no encoder, so it does not use ``encoder_neuron_config``.
        """
        del encoder_neuron_config  # No vision backbone.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        text_config = MolmoTextConfig.from_configs(hf_config, neuron_config)
        _check_vllm_config(text_config)

        from .model import MolmoTextForCausalLM as Model

        return Model(text_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject the Neuron options that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model. The text config checks (norm type, bias, RoPE, dtype) run
        in ``MolmoTextConfig``, and the TP checks in the model.
        """
        if neuron_config is None:
            return
        quantization = neuron_config.quantization
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for the Molmo "
                "text decoder. Use None or 'bf16'."
            )
        for name in (
            "attention_dp_size",
            "mlp_dp_size",
            "embedding_dp_size",
            "lm_head_dp_size",
        ):
            value = getattr(neuron_config, name, 1)
            if value != 1:
                raise ValueError(
                    f"{name} {value} is not supported for the Molmo text decoder. "
                    f"Set {name} to 1."
                )
        if getattr(neuron_config, "fp8_packed_kv", False):
            raise ValueError(
                "fp8_packed_kv is not supported for the Molmo text decoder. Unset "
                "fp8_packed_kv."
            )
