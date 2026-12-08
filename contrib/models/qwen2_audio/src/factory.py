# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Qwen2-Audio (``Qwen2AudioForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it
in every process that loads the plugin. This class keeps the multimodal
processor of that upstream class (the expansion of the ``<|AUDIO|>``
placeholder, the 30-second Whisper features and the dummy inputs), and it
declares vLLM's multimodal interface, so that the front end accepts audio
inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Qwen2 text decoder and ``encoder_neuron_config``
for the audio encoder.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen2_audio import (
    Qwen2AudioDummyInputsBuilder,
    Qwen2AudioMultiModalProcessor,
    Qwen2AudioProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .config import Qwen2AudioConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = '{"encoder_graph_shapes": [[1536, 1]], "tp_size": 4}'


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


def check_tensor_parallel_size(
    tp_size: int, num_attention_heads: int, num_key_value_heads: int
) -> None:
    """Reject a TP degree that does not split the text attention heads.

    Each rank needs a whole number of Q heads and of KV heads. The model does
    not replicate KV heads.

    Raises:
        ValueError: If ``tp_size`` does not divide the head counts.

    Example:
        >>> check_tensor_parallel_size(4, 32, 32)
    """
    if num_attention_heads % tp_size != 0 or num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"Tensor parallel size {tp_size} does not split {num_attention_heads} "
            f"Q heads and {num_key_value_heads} KV heads. Use "
            "--tensor-parallel-size 4, the tested setup."
        )


def _check_vllm_config(
    hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
) -> None:
    """Check the engine settings of this process that the model code needs.

    Outside of a vLLM engine (for example a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)

    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"Qwen2-Audio on Neuron keeps the KV cache in bfloat16. The engine "
            f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if model_config is not None:
        dtype = getattr(model_config, "dtype", torch.bfloat16)
        if dtype != torch.bfloat16:
            raise ValueError(
                f"Qwen2-Audio on Neuron serves bfloat16 only. The engine has "
                f"dtype={dtype}. Set --dtype bfloat16."
            )
        if scheduler_config is not None:
            check_prefill_chunking(
                scheduler_config.max_num_batched_tokens,
                model_config.max_model_len,
                neuron_config.kv_segment_size_buckets if neuron_config else None,
            )
    if parallel_config is not None:
        text = hf_config.text_config
        check_tensor_parallel_size(
            parallel_config.tensor_parallel_size,
            text.num_attention_heads,
            text.num_key_value_heads,
        )


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2AudioMultiModalProcessor,
    info=Qwen2AudioProcessingInfo,
    dummy_inputs=Qwen2AudioDummyInputsBuilder,
)
class Qwen2AudioForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that validates the configs and builds the Qwen2-Audio model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return the audio placeholder that a chat message gets for clip ``i``.

        The string is the one of vLLM's own class for this architecture. The
        processor expands its ``<|AUDIO|>`` token to one token for each audio
        embedding of the clip.

        Raises:
            ValueError: For a modality other than audio.
        """
        if modality.startswith("audio"):
            return f"Audio {i}: <|audio_bos|><|AUDIO|><|audio_eos|>"
        raise ValueError("Only audio modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Validate the configs and return the Qwen2-Audio model."""
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config, encoder_neuron_config)
        _check_vllm_config(hf_config, text_neuron_config)

        from .model import Qwen2AudioForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        """Reject the settings that this model does not implement.

        The model needs an encoder config, because the runner sizes the
        encoder cache and compiles the audio encoder from it. The config
        dataclasses check the checkpoint config (``Qwen2AudioConfig``).

        Raises:
            ValueError: For a quantization other than BF16, a quantized
                checkpoint, a missing encoder config, or an encoder TP size
                that does not split the encoder.
        """
        # Reject an unknown quantization string. Without this check a typo
        # selects BF16 and gives a wrong baseline.
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Qwen2-Audio. "
                "Use None or 'bf16'."
            )
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "Qwen2-Audio on Neuron does not support quantized checkpoints. "
                "Use the BF16 checkpoint."
            )
        if encoder_neuron_config is None:
            raise ValueError(
                "Qwen2-Audio needs an encoder_neuron_config in --additional-config, "
                f'for example "encoder_neuron_config": {EXAMPLE_ENCODER_CONFIG}.'
            )
        config = Qwen2AudioConfig.from_configs(
            hf_config, text_neuron_config, encoder_neuron_config
        )
        audio = config.audio_config
        encoder_tp = encoder_neuron_config.tp_size
        for name, size in (
            ("audio encoder_attention_heads", audio.encoder_attention_heads),
            ("audio encoder_ffn_dim", audio.encoder_ffn_dim),
        ):
            if size % encoder_tp != 0:
                raise ValueError(
                    f"The encoder tp_size {encoder_tp} does not divide the {name} "
                    f"({size}). Use the encoder config {EXAMPLE_ENCODER_CONFIG}."
                )
