# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for DeepSeek-V4 model selection based on configuration."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


class DeepseekV4ForCausalLM(nn.Module):
    """Factory that validates the config and creates the DeepSeek-V4 model.

    This class extends nn.Module to satisfy the vLLM ModelRegistry
    requirements. ``from_configs`` returns the model itself, so the Neuron
    model runner calls the model's ``forward``, ``get_kv_spec``,
    ``bind_kv_cache`` and ``load_weights`` directly.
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
        """Delegate the forward pass to the model."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the model directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)

        from .model import DeepseekV4ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that this implementation supports the configuration.

        The checks run at construction. A wrong config then gives a clear
        error, not a shape error in the graph.
        """
        from .config import DeepseekV4Config

        config = DeepseekV4Config.from_configs(hf_config, neuron_config)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"DeepSeek-V4 dtype {config.torch_dtype} is not supported. Use "
                "--dtype bfloat16."
            )
        for i, ratio in enumerate(config.compress_ratios[: config.num_hidden_layers]):
            if ratio not in (0, 4, 128):
                raise ValueError(
                    f"Layer {i} has compress ratio {ratio}. This implementation "
                    "supports the ratios 0, 4 and 128 only."
                )

        vllm_config = _current_vllm_config()
        if vllm_config is None:
            return
        parallel = vllm_config.parallel_config
        if getattr(parallel, "data_parallel_size", 1) > 1:
            raise ValueError(
                "DeepSeek-V4 does not support data parallelism. Set "
                "--data-parallel-size 1."
            )
        if getattr(parallel, "pipeline_parallel_size", 1) > 1:
            raise ValueError(
                "DeepSeek-V4 does not support pipeline parallelism. Set "
                "--pipeline-parallel-size 1."
            )
        if getattr(parallel, "decode_context_parallel_size", 1) > 1:
            raise ValueError(
                "DeepSeek-V4 does not support decode context parallelism. Set "
                "--decode-context-parallel-size 1."
            )
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        if config.num_attention_heads % tp_size:
            raise ValueError(
                f"Tensor parallel size {tp_size} does not divide the "
                f"{config.num_attention_heads} attention heads. Use a divisor of "
                "the head count."
            )
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "DeepSeek-V4 does not support speculative decoding. Remove the "
                "speculative config."
            )
        if vllm_config.model_config is None:
            # A standalone test harness has no engine model config. The
            # scheduler settings below then do not apply.
            return
        cache = vllm_config.cache_config
        if getattr(cache, "enable_prefix_caching", False):
            raise ValueError(
                "DeepSeek-V4 does not support prefix caching. The attention finds "
                "the request of each token from its KV-cache block. Set "
                "--no-enable-prefix-caching."
            )
        max_len = vllm_config.model_config.max_model_len
        limit = 4 * config.index_topk
        if max_len > limit:
            raise ValueError(
                f"max_model_len {max_len} is larger than {limit}. This "
                "implementation does not run the Lightning Indexer, so it is "
                f"exact only up to 4 * index_topk = {limit} tokens. Set "
                f"--max-model-len {limit} or less."
            )


def _current_vllm_config():
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception as exc:  # noqa: BLE001 - no vLLM config outside a vLLM engine
        logger.debug("No current vLLM config for the DeepSeek-V4 checks: %s", exc)
        return None
