# SPDX-License-Identifier: Apache-2.0
"""Factory for the Ergo text model.

The registered class for the checkpoint architecture ``ErgoForCausalLM``. It
validates the configuration and builds the model of ``model.py``.

vLLM's model registry inspects the registered class before the Neuron model
runner builds the model: it needs ``__init__(vllm_config=...)``,
``forward(input_ids, positions)``, ``embed_input_ids`` and
``compute_logits``. The factory has those signatures; the runner builds the
real model through ``from_configs`` and never calls the stubs.
"""

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import ErgoNeuronConfig

#: KV cache dtypes this folder implements (``--kv-cache-dtype``).
SUPPORTED_KV_CACHE_DTYPES = ("auto", "bfloat16", "fp8", "fp8_e4m3")


def check_kv_cache_dtype(cache_dtype: str | None) -> None:
    """Reject a KV cache dtype other than BF16 or FP8 (e4m3).

    The checkpoint ships no K/V scales; the FP8 KV cache uses a scale of 1.

    Raises:
        ValueError: If ``cache_dtype`` is not one of
            ``SUPPORTED_KV_CACHE_DTYPES``.

    Example:
        >>> check_kv_cache_dtype("fp8")
    """
    if (cache_dtype or "auto") not in SUPPORTED_KV_CACHE_DTYPES:
        raise ValueError(
            f"kv_cache_dtype {cache_dtype!r} is not supported. Ergo on Neuron "
            f"supports {', '.join(SUPPORTED_KV_CACHE_DTYPES)}."
        )


def check_quantization_config(hf_config) -> None:
    """Reject a checkpoint whose quantization config is visible to vLLM.

    The model reads the MXFP8 expert weights itself (``model.py``), so vLLM
    must not apply a quantization method. Serve with
    ``--hf-overrides '{"quantization_config": {}}'``; vLLM turns the override
    into ``{"quant_method": ""}``.

    Raises:
        ValueError: If the config has a quantization method.

    Example:
        >>> check_quantization_config({"quantization_config": {"quant_method": ""}})
    """
    if isinstance(hf_config, PretrainedConfig):
        quant = getattr(hf_config, "quantization_config", None)
    else:
        quant = dict(hf_config or {}).get("quantization_config")
    if quant and not isinstance(quant, dict):
        quant = getattr(quant, "to_dict", lambda: {"quant_method": str(quant)})()
    if quant and quant.get("quant_method"):
        raise ValueError(
            f"quantization_config with quant_method {quant.get('quant_method')!r} "
            "is set. The Ergo model reads the MXFP8 weights itself. Pass "
            "--hf-overrides '{\"quantization_config\": {}}' (or "
            'hf_overrides={"quantization_config": {}} in LLM(...)).'
        )


def _check_vllm_config() -> None:
    """Run the engine checks of this model on the vLLM config of this process.

    Outside of a vLLM engine (for example in a unit test that builds the model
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
            "Speculative decoding is not supported for Ergo on Neuron. Remove "
            "--speculative-config."
        )


def validate_config(config: ErgoNeuronConfig) -> None:
    """Reject a configuration that this folder does not implement.

    The TP degree is checked when the model is built, against the process
    group.

    Raises:
        ValueError: On an unsupported field value.
    """
    if config.head_dim != 128:
        raise ValueError(f"head_dim {config.head_dim} is not supported (128 only).")
    if config.num_experts_per_tok > config.num_experts:
        raise ValueError(
            f"num_experts_per_tok ({config.num_experts_per_tok}) is larger than "
            f"num_experts ({config.num_experts})."
        )
    if config.tie_word_embeddings:
        raise ValueError("tie_word_embeddings is not supported.")


class ErgoForCausalLM(nn.Module):
    """Factory that validates the config and builds the Ergo text model."""

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self.from_configs(hf_config, neuron_config)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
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
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ):
        """Validate the configs and return the Ergo text model.

        Example:
            model = ErgoForCausalLM.from_configs(hf_config, neuron_config)
        """
        check_quantization_config(hf_config)
        validate_config(ErgoNeuronConfig.from_configs(hf_config, neuron_config))
        _check_vllm_config()

        from .model import ErgoForCausalLMNeuron

        return ErgoForCausalLMNeuron.from_configs(hf_config, neuron_config)
