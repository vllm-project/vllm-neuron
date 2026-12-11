# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the NV-Embed model. It validates the configuration first."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import NVEmbedConfig

# Partition-dim tile height. The latent kernels need each head slice to be a
# multiple of this value, and o_proj needs a virtual head dimension of at most 128.
_P_MAX = 128


class NVEmbedModel(nn.Module):
    """Factory that validates the config and builds the NV-Embed implementation.

    Extends nn.Module to satisfy vLLM's ModelRegistry requirements. vLLM reads
    the class attributes below from the registered class, so they must stay
    here and on the implementation. vLLM treats the class as a pooling model
    only if it also has the vLLM model interface: the ``vllm_config`` and
    ``prefix`` constructor keywords, ``forward(input_ids, positions, ...)`` and
    ``embed_input_ids``. The Neuron runner builds the model with
    ``from_configs``.
    """

    is_pooling_model = True
    default_seq_pooling_type = "MEAN"
    attn_type = "encoder_only"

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
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "NV-Embed computes its token embeddings inside forward(). Pass "
            "input_ids to forward()."
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from .model import NVEmbedForEmbedding

        return NVEmbedForEmbedding.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        NV-Embed supports the unquantized checkpoint in its own dtype, with TP
        sharding of the backbone heads and of the latent head dimension.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "fp16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for NV-Embed. "
                "Use the FP16 checkpoint without quantization."
            )

        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        if vllm_config.scheduler_config.enable_chunked_prefill:
            raise ValueError(
                "Chunked prefill is not supported for NV-Embed. The backbone is "
                "bidirectional, so each prompt must run in one prefill. Remove "
                "--enable-chunked-prefill."
            )
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError(
                "Prefix caching is not supported for NV-Embed. The backbone is "
                "bidirectional, so a cached prefix does not see the later tokens. "
                "Remove --enable-prefix-caching."
            )

        config = NVEmbedConfig.from_configs(hf_config)
        cls.validate_model_config(config)
        model_config = vllm_config.model_config
        serve_dtype = getattr(model_config, "dtype", None) if model_config else None
        if isinstance(serve_dtype, torch.dtype) and serve_dtype != config.torch_dtype:
            raise ValueError(
                f"dtype={serve_dtype} is not supported for this checkpoint. The "
                f"model runs in the checkpoint dtype {config.torch_dtype}. Pass "
                f"--dtype {str(config.torch_dtype).removeprefix('torch.')}."
            )
        cls.validate_tp_degree(config, vllm_config.parallel_config.tensor_parallel_size)

    @staticmethod
    def validate_model_config(config: NVEmbedConfig) -> None:
        """Raise ValueError for an architecture variant that the model does not implement.

        Example:
            >>> NVEmbedModel.validate_model_config(NVEmbedConfig())
        """
        if config.rope_scaling:
            raise ValueError(
                f"rope_scaling={config.rope_scaling!r} is not supported for "
                "NV-Embed. The model implements the default RoPE only."
            )
        if config.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={config.hidden_act!r} is not supported for NV-Embed. "
                "The backbone MLP implements SiLU only."
            )
        if not (config.hidden_size == config.latent_dim == config.cross_hidden_dim):
            raise ValueError(
                f"hidden_size ({config.hidden_size}), latent_dim "
                f"({config.latent_dim}) and the latent hidden_dim "
                f"({config.cross_hidden_dim}) differ. The latent head needs them "
                "to be equal."
            )

    @staticmethod
    def validate_tp_degree(config: NVEmbedConfig, tp: int) -> None:
        """Raise ValueError if the TP degree cannot shard the model.

        Example:
            >>> NVEmbedModel.validate_tp_degree(NVEmbedConfig(), 8)
        """
        checks = [
            ("num_attention_heads", config.num_attention_heads),
            ("intermediate_size", config.intermediate_size),
            ("cross_dim_head", config.cross_dim_head),
            ("latent ff inner dim", config.latent_dim * config.ff_mult),
        ]
        for name, value in checks:
            if value % tp != 0:
                raise ValueError(
                    f"{name} ({value}) does not divide by the TP degree ({tp}). "
                    "Use a TP degree that divides this value."
                )
        kv = config.num_key_value_heads
        if tp % kv != 0 and kv % tp != 0:
            raise ValueError(
                f"num_key_value_heads ({kv}) and the TP degree ({tp}) do not divide. "
                "Use a TP degree that is a multiple or a divisor of the KV head count."
            )
        head_shard = config.cross_dim_head // tp
        if head_shard > _P_MAX and head_shard % _P_MAX != 0:
            raise ValueError(
                f"The latent head slice ({head_shard}) is not a multiple of {_P_MAX}. "
                f"Use a TP degree that gives a slice of at most {_P_MAX} or a "
                f"multiple of {_P_MAX}."
            )
