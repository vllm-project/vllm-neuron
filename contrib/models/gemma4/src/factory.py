# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry for Gemma 4 and Google Gemma 3 (text decoder only)."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class Gemma4ForConditionalGeneration(nn.Module):
    """Factory: validates config, returns the text-decoder implementation.

    Registered for ``Gemma4ForConditionalGeneration`` (the HF checkpoint
    architecture), ``Gemma4ForCausalLM`` (a text-only config) and
    ``Gemma3ForConditionalGeneration`` (gemma-3-4b/12b/27b-it). ``Gemma3ForCausalLM``
    is NOT registered here (``contrib/models/gemma3`` owns it); a text-only Gemma 3
    checkpoint (gemma-3-1b-it) runs on this definition with
    ``--hf-overrides '{"architectures": ["Gemma3ForConditionalGeneration"]}'``.
    Only the text decoder is implemented; vision/audio tower weights are skipped at
    load time.

    vLLM inspects the registered class when it builds ModelConfig (in the API
    process, before any Neuron worker exists). Its VllmModelForTextGeneration
    protocol (vLLM 0.29 interfaces_base.py) requires ``__init__`` accepting
    ``vllm_config``, ``embed_input_ids``, ``forward(input_ids, positions, ...)``
    and ``compute_logits``. The Neuron runner never instantiates this factory
    (it calls ``from_configs``), so those methods only exist to satisfy the checks.
    """

    is_text_generation_model = True
    # Packed prefill (plugins that support it, VLLM_NEURON_MAX_PREFILLS_PER_BATCH > 1): the full-prefill attention reads
    # the per-token packed_bound_min / packed_bound_max segment bounds, and the MoE padding mask reads packed_real_tokens.
    supports_packed_prefill = True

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
        self._model = (
            self.from_configs(hf_config, neuron_config)
            if hf_config is not None
            else None
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._model.model.embed_tokens(input_ids)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        return self._model(input_ids, positions, *args, **kwargs)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("vllm-neuron runs the LM head inside forward()")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        if neuron_config is None:
            neuron_config = text_neuron_config
        cls._validate_config(hf_config, neuron_config)

        from .model import Gemma4ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        quantization = (
            getattr(neuron_config, "quantization", None) if neuron_config else None
        )
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Gemma 4 contrib model supports BF16 only, got quantization={quantization!r}"
            )
        if hf_config is None:
            return
        from .config import (
            GEMMA3_MODEL_TYPES,
            Gemma4Config,
            _model_type,
            unsupported_gemma4_reasons,
        )

        reasons = unsupported_gemma4_reasons(hf_config)
        if reasons:
            # These checkpoints load and then produce wrong output, so fail here instead.
            raise ValueError(
                "This Gemma 4 variant is not supported by the gemma4 contrib model (the dense layouts are "
                "implemented: 31B, E2B, E4B, 26B-A4B): " + "; ".join(reasons)
            )
        if _model_type(hf_config) in GEMMA3_MODEL_TYPES:
            cls._validate_gemma3(Gemma4Config.from_configs(hf_config))

    @staticmethod
    def _validate_gemma3(config) -> None:
        """Reject Gemma 3 configurations the shared definition does not implement."""
        if config.attn_logit_softcapping is not None:
            raise ValueError(
                f"Gemma 3: attn_logit_softcapping={config.attn_logit_softcapping!r} is not implemented"
            )
        if config.use_bidirectional_attention:
            raise ValueError(
                "Gemma 3: use_bidirectional_attention (encoder use) is not implemented"
            )
        if config.torch_dtype not in (torch.bfloat16, None):
            raise ValueError(
                f"Gemma 3: BF16 only, got torch_dtype={config.torch_dtype}"
            )
        if config.head_dim > 512 or config.head_dim % 2:
            raise ValueError(f"Gemma 3: head_dim {config.head_dim} is not supported")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError(
                "Gemma 3: num_attention_heads must be a multiple of num_key_value_heads"
            )
        if set(config.layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError(
                f"Gemma 3: unknown layer_types {sorted(set(config.layer_types))}"
            )
