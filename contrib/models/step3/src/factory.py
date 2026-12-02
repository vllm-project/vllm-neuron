# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Step3 text model.

The registered class for the checkpoint architecture
``Step3VLForConditionalGeneration``. It validates the configuration and builds
the BF16 text model of ``model.py``. The model serves text generation only:
the vision encoder and the projector of the checkpoint are not implemented,
and the class does not implement vLLM's multimodal interface, so vLLM serves
the checkpoint as a text model.

vLLM ships its own class for ``Step3VLForConditionalGeneration``. Registering
this factory replaces it, so with this folder installed the architecture
serves text prompts only.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import Step3Config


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
        >>> check_prefill_chunking(512, 2048, [512])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set kv_segment_size_buckets in neuron_config to turn segmented "
            "prefill on, or set max_num_batched_tokens to max_model_len or larger."
        )


def check_kv_cache_dtype(cache_dtype: str | None) -> None:
    """Reject a KV cache dtype other than the BF16 of the model.

    The checkpoint ships no K/V scales, and this folder implements the BF16
    KV cache only.

    Raises:
        ValueError: If ``cache_dtype`` is set to a dtype other than BF16.

    Example:
        >>> check_kv_cache_dtype("auto")
    """
    if (cache_dtype or "auto") not in ("auto", "bfloat16"):
        raise ValueError(
            f"kv_cache_dtype {cache_dtype!r} is not supported. Step3 on Neuron "
            "keeps the KV cache in bfloat16. Leave --kv-cache-dtype unset."
        )


def _check_vllm_config(neuron_config: NeuronConfig | None) -> None:
    """Run the engine checks of this model on the vLLM config of this process.

    The model runner resolves ``kv_segment_size_buckets`` (its default or the
    configured value) on the NeuronConfig before it builds the model. Outside
    of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    check_kv_cache_dtype(getattr(cache_config, "cache_dtype", None))
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "Speculative decoding is not supported for Step3 on Neuron. Remove "
            "--speculative-config."
        )
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )


class Step3VLForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the Step3 text model.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. The
    Neuron model runner builds the model through ``from_configs``.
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
        """Validate the configs and return the text model.

        The Neuron platform adds an ``encoder_neuron_config`` for every
        checkpoint config that has a ``vision_config``, and the model runner
        then passes it with ``text_neuron_config``. This model has no encoder,
        so it does not use ``encoder_neuron_config``.

        Example:
            model = Step3VLForConditionalGeneration.from_configs(
                hf_config, neuron_config
            )
        """
        del encoder_neuron_config  # No vision encoder.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the configs, then build the implementation."""
        config = Step3Config.from_configs(hf_config, neuron_config)
        cls._validate_config(config)
        _check_vllm_config(neuron_config)

        from .model import Step3ForCausalLM as Model

        return Model(config)

    @classmethod
    def _validate_config(cls, config: Step3Config) -> None:
        """Validate that this folder implements the configuration.

        Fail at construction with a clear error. Do not let an unsupported
        configuration cause a shape error in the kernels. The TP and EP
        degrees are checked when the model is built, against the process
        groups.
        """
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Step3 on Neuron supports only bfloat16, but got "
                f"{config.torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        quantization = (
            config.neuron_config.quantization if config.neuron_config else None
        )
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Step3. "
                "Use None or 'bf16'."
            )
        if config.num_attention_groups != 1:
            raise ValueError(
                f"Step3 on Neuron supports only 1 KV head, but got "
                f"num_attention_groups={config.num_attention_groups}."
            )
        if config.rope_scaling:
            rope_type = config.rope_scaling.get(
                "rope_type", config.rope_scaling.get("type")
            )
            if rope_type not in (None, "default"):
                raise ValueError(
                    f"Step3 on Neuron supports only default RoPE, but got "
                    f"rope_type={rope_type!r}."
                )
        if config.norm_expert_weight:
            raise ValueError(
                "Step3 on Neuron does not support norm_expert_weight=True. "
                "The supported checkpoint sets it to False."
            )
        if not 1 <= config.moe_top_k <= config.moe_num_experts:
            raise ValueError(
                f"moe_top_k={config.moe_top_k} must be between 1 and "
                f"moe_num_experts={config.moe_num_experts}."
            )
        bad_layers = [
            i for i in config.moe_layers_enum if not 0 <= i < config.num_hidden_layers
        ]
        if bad_layers:
            raise ValueError(
                f"moe_layers_enum has layer indices {bad_layers} outside "
                f"[0, {config.num_hidden_layers}). Correct the checkpoint config."
            )
