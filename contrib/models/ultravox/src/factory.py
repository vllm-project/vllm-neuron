# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Ultravox text decoder.

The registered class for the checkpoint architecture ``UltravoxModel``. It
validates the configuration and builds the BF16 text decoder of ``model.py``.
The model serves text generation only: the Whisper audio encoder and the
projector are not implemented, so vLLM serves the checkpoint as a text model.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import ULTRAVOX_COMPUTE_DTYPE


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
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
        >>> check_prefill_chunking(512, 2048, [512])  # segmented prefill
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


def check_serving_dtypes(dtype: torch.dtype | None, cache_dtype: str | None) -> None:
    """Reject an engine dtype or a KV cache dtype other than BF16.

    Raises:
        ValueError: If ``dtype`` is set and is not ``torch.bfloat16``, or if
            ``cache_dtype`` is not ``"auto"`` or ``"bfloat16"``.

    Example:
        >>> check_serving_dtypes(torch.bfloat16, "auto")
    """
    if dtype is not None and dtype != ULTRAVOX_COMPUTE_DTYPE:
        raise ValueError(
            f"The engine dtype is {dtype}, but the Ultravox text decoder computes "
            "in torch.bfloat16. Pass --dtype bfloat16 (or auto)."
        )
    if (cache_dtype or "auto") not in ("auto", "bfloat16"):
        raise ValueError(
            f"The Ultravox text decoder keeps the KV cache in bfloat16. The engine "
            f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )


def _check_vllm_config(neuron_config: NeuronConfig | None) -> None:
    """Run the engine-level checks on the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    if model_config is None:
        return
    check_serving_dtypes(
        getattr(model_config, "dtype", None),
        getattr(cache_config, "cache_dtype", None),
    )
    if getattr(model_config, "enable_prompt_embeds", False):
        raise ValueError(
            "Ultravox on Neuron does not support prompt embeddings. Unset "
            "--enable-prompt-embeds."
        )
    if scheduler_config is not None:
        check_prefill_chunking(
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            neuron_config.kv_segment_size_buckets if neuron_config else None,
        )


class UltravoxModel(nn.Module):
    """Factory that validates the config and builds the text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not declare vLLM's multimodal interface, so vLLM creates no
    multimodal config for the model and accepts no audio input. The Neuron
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

        The model runner passes ``text_neuron_config`` and
        ``encoder_neuron_config`` when ``--additional-config`` has an
        ``encoder_neuron_config``. This model has no audio encoder, so it
        rejects one.

        Raises:
            ValueError: If an ``encoder_neuron_config`` is given, or for a
                setting that the model does not implement.
        """
        if encoder_neuron_config is not None:
            raise ValueError(
                "The Ultravox model of this folder implements the text decoder "
                "only and has no audio encoder. Remove encoder_neuron_config "
                "from --additional-config."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        _check_vllm_config(neuron_config)

        from .model import UltravoxForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model and give a wrong baseline. The text config checks (model
        type, RoPE type, activation, bias, text LoRA) run in
        ``UltravoxConfig`` and ``LlamaTextConfig``.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Ultravox. "
                "Use None or 'bf16'."
            )
