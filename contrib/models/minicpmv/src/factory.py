# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the MiniCPM-V 4 text decoder.

The registered class for the checkpoint architecture ``MiniCPMV``. It
validates the configuration and builds the BF16 text decoder of ``model.py``.
The model serves text generation only: the SigLIP vision tower and the
resampler are not implemented, so vLLM serves the checkpoint as a text model.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# neuron_config fields of data-parallel sharding that the model does not have.
_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "lm_head_dp_size",
    "mlp_dp_size",
)


class MiniCPMV(nn.Module):
    """Factory that validates the config and builds the MiniCPM-V text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not implement vLLM's multimodal interface. The Neuron model runner
    builds the model through ``from_configs``.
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
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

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

        ``encoder_neuron_config`` is not used. The Neuron platform makes one
        for every checkpoint config that has a ``vision_config``, as the
        MiniCPM-V config does, and the model runner then passes it with
        ``text_neuron_config``. This model builds no vision tower.
        """
        del encoder_neuron_config  # No vision tower.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import MiniCPMVTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives wrong outputs or a shape error deep in the
        kernels. ``MiniCPMVTextConfig`` refuses a MiniCPM-V version other than
        4.0 and a RoPE type or LongRoPE settings that the model does not
        implement.

        Raises:
            ValueError: The checkpoint or the neuron_config has a setting that
                this implementation does not implement.
        """
        from .config import MiniCPMVTextConfig

        config = MiniCPMVTextConfig.from_configs(hf_config)

        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron supports only bfloat16. "
                f"The config has {config.torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        if config.hidden_act != "silu":
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron supports only "
                f"hidden_act='silu'. The config has {config.hidden_act!r}."
            )

        if isinstance(hf_config, dict):
            quantization_config = hf_config.get("quantization_config")
        else:
            quantization_config = getattr(hf_config, "quantization_config", None)
            if quantization_config is None and hasattr(hf_config, "to_dict"):
                quantization_config = hf_config.to_dict().get("quantization_config")
        if quantization_config:
            raise ValueError(
                "The MiniCPM-V text decoder on Neuron does not support quantized "
                "checkpoints. The config has a quantization_config. Use the BF16 "
                "checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron does not support "
                f"neuron_config quantization {quantization!r}. Leave it unset or "
                f"set it to 'bf16'."
            )

        # <-- MODEL-SPECIFIC: the Llama bias flags.
        for flag in ("attention_bias", "mlp_bias"):
            if getattr(config, flag):
                raise ValueError(
                    f"The MiniCPM-V text decoder on Neuron does not support "
                    f"{flag}=True. Use a checkpoint without biases."
                )

        if config.tie_word_embeddings:
            raise ValueError(
                "The MiniCPM-V text decoder on Neuron supports only an untied LM "
                "head (tie_word_embeddings=False). It loads llm.lm_head.weight."
            )

        for name in _DP_FIELDS:
            size = getattr(neuron_config, name, 1) if neuron_config else 1
            if size != 1:
                raise ValueError(
                    f"The MiniCPM-V text decoder on Neuron does not implement "
                    f"neuron_config {name}={size}. Leave it at 1."
                )
        if neuron_config is not None and getattr(neuron_config, "fp8_packed_kv", False):
            raise ValueError(
                "The MiniCPM-V text decoder on Neuron keeps the KV cache in "
                "bfloat16. Leave neuron_config fp8_packed_kv unset."
            )

    @classmethod
    def _validate_engine_config(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        vllm_config,
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the checks that need the
        model length are skipped there.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, decode
                context parallelism is on, the model length is longer than the
                exact range of the RoPE tables, or a prefill in more than one
                step would run without segmented prefill.
        """
        from .config import MiniCPMVTextConfig

        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron keeps the KV cache in "
                f"bfloat16. The engine has kv_cache_dtype={cache_dtype!r}. Leave "
                f"--kv-cache-dtype unset."
            )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp_size != 1:
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron does not implement decode "
                f"context parallelism (decode_context_parallel_size={dcp_size})."
            )

        model_config = getattr(vllm_config, "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        if max_model_len is not None:
            cls._validate_model_len(
                MiniCPMVTextConfig.from_configs(hf_config), max_model_len
            )

        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if max_model_len is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=max_model_len,
            )

    @staticmethod
    def _validate_model_len(config, max_model_len: int) -> None:
        """Refuse a model length beyond the exact range of the RoPE tables.

        <-- MODEL-SPECIFIC: The model uses the LongRoPE short factors. HF
        switches to the long factors for a sequence longer than
        ``original_max_position_embeddings``. MiniCPM-V 4 has equal short and
        long factors, so it has no such limit
        (``config.rope_exact_positions`` is None).

        Raises:
            ValueError: ``max_model_len`` is larger than that range.
        """
        limit = config.rope_exact_positions
        if limit is not None and max_model_len > limit:
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron uses the LongRoPE short "
                f"factors, which HF uses only up to {limit} positions. The engine "
                f"has max_model_len={max_model_len}. Set --max-model-len to "
                f"{limit} or less."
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
            >>> MiniCPMV._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"The MiniCPM-V text decoder on Neuron needs segmented prefill "
                f"when a prompt can prefill in more than one step "
                f"(max_num_batched_tokens={max_num_batched_tokens} < "
                f"max_model_len={max_model_len}). Set kv_segment_size_buckets in "
                f"neuron_config, or set max_num_batched_tokens to max_model_len."
            )
