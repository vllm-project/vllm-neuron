# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Step-3.7-Flash text model on the native backend.

The checkpoint architecture is ``Step3p7ForConditionalGeneration``. This
folder serves the text decoder only. It does not load the vision tower, the
vision projector or the MTP layers.
"""

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import Step3p7Config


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
        >>> check_prefill_chunking(1024, 8192, [1024])  # segmented prefill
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


def _check_vllm_prefill_config(neuron_config: NeuronConfig | None) -> None:
    """Run ``check_prefill_chunking`` on the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
    directly) no vLLM config is set, and the check does not apply.
    ``get_current_vllm_config`` raises ``AssertionError`` in that case.
    """
    from vllm.config import get_current_vllm_config

    try:
        vllm_config = get_current_vllm_config()
    except AssertionError:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        getattr(neuron_config, "kv_segment_size_buckets", None),
    )


class Step3p7ForConditionalGeneration(nn.Module):
    """Validate the config and build the Step-3.7-Flash text model.

    The class is an ``nn.Module`` with the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not declare vLLM's multimodal interface, so vLLM creates no
    multimodal config for the model. The Neuron model runner builds the model
    through ``from_configs``.
    """

    def __init__(
        self,
        hf_config,
        neuron_config: NeuronConfig | None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward call to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Create the model from configs. Return the implementation directly.

        The plugin's platform adds an ``encoder_neuron_config`` to every engine
        whose HF config has a ``vision_config``, and Model Runner V1 (the
        default runner of vLLM Neuron 0.32.0.1.3.0 for a MoE model) then passes
        the Neuron config of the decoder as ``text_neuron_config``. The text
        decoder builds no encoder, so it does not use
        ``encoder_neuron_config``.

        Example:
            >>> model = Step3p7ForConditionalGeneration.from_configs(
            ...     hf_config, NeuronConfig()
            ... )
        """
        del encoder_neuron_config
        if text_neuron_config is not None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        _check_vllm_prefill_config(neuron_config)
        from .model import Step3p7ForCausalLM

        return Step3p7ForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config: NeuronConfig | None) -> None:
        """Stop early on a config that this model does not support."""
        config = Step3p7Config.from_configs(hf_config, neuron_config)
        if config.quantization_config:
            raise ValueError(
                "Step-3.7-Flash on Neuron runs the BF16 checkpoint only. The "
                "checkpoint has a quantization_config. Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Step-3.7-Flash on Neuron does not support quantization "
                f"{quantization!r}. Remove it from neuron_config."
            )
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Step-3.7-Flash on Neuron supports bfloat16 only, not "
                f"{config.torch_dtype}. Use --dtype bfloat16."
            )
        unsupported = {
            "use_head_wise_attn_gate": not config.use_head_wise_attn_gate,
            "use_moe_router_bias": not config.use_moe_router_bias,
            "moe_router_activation": config.moe_router_activation != "sigmoid",
            "sink": config.sink,
            "zero_centered": not config.zero_centered,
            "use_qk_norm": not config.use_qk_norm,
            "tie_word_embeddings": config.tie_word_embeddings,
        }
        bad = sorted(name for name, is_bad in unsupported.items() if is_bad)
        if bad:
            raise ValueError(
                f"Step-3.7-Flash on Neuron does not support the config values of "
                f"{bad}. The model implements the published Step-3.7-Flash "
                "config: a head-wise attention gate, a sigmoid router with a "
                "selection bias, zero-centered norms, QK norm, no attention "
                "sinks and an untied LM head."
            )
        n = config.num_hidden_layers
        for name in ("layer_types", "mlp_layer_types", "swiglu_limits"):
            if len(getattr(config, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(config, name))} entries, but the "
                    f"model has {n} layers. Check the checkpoint config."
                )
        if neuron_config is not None and neuron_config.attention_dp_size != 1:
            raise ValueError(
                "Step-3.7-Flash on Neuron does not support attention data "
                "parallelism. Set attention_dp_size to 1."
            )
