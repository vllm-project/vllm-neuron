# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for HunYuan-MoE-V1 model selection and configuration checks."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import HunYuanMoEV1Config


class HunYuanMoEV1ForCausalLM(nn.Module):
    """Factory that validates the config and builds the HunYuan-MoE-V1 model.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The model runner calls :meth:`from_configs`, which returns the
    implementation in ``model.py`` directly.

    Example::

        >>> model = HunYuanMoEV1ForCausalLM.from_configs(hf_config, neuron_config)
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
        """Delegate the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Returns the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import HunYuanMoEV1ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        vllm_config=None,
    ) -> None:
        """Raise if the model config or the engine config is not supported.

        A configuration that the model does not support otherwise gives a
        shape error deep in the kernels. ``vllm_config`` is the engine config,
        or None outside an engine; the parallel and length checks need it.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for "
                "HunYuan-MoE-V1. Use the BF16 checkpoint without quantization."
            )

        config = HunYuanMoEV1Config.from_configs(hf_config, neuron_config)
        if config.torch_dtype is not torch.bfloat16:
            raise ValueError(
                f"HunYuan-MoE-V1 on Neuron supports only bfloat16, got "
                f"{config.torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        if config.num_shared_expert != 1:
            raise NotImplementedError(
                f"num_shared_expert={config.num_shared_expert} is not supported. "
                "This implementation supports one shared MLP in each layer."
            )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        if parallel_config is not None:
            cls._validate_parallel_config(
                config,
                tp=parallel_config.tensor_parallel_size,
                enable_expert_parallel=parallel_config.enable_expert_parallel,
                ep_degree=neuron_config.ep_degree if neuron_config else 1,
                data_parallel_size=parallel_config.data_parallel_size,
                pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            )

        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is not None and scheduler_config is not None:
            cls._validate_length_config(
                config,
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_parallel_config(
        config: HunYuanMoEV1Config,
        tp: int,
        enable_expert_parallel: bool,
        ep_degree: int = 1,
        data_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
    ) -> None:
        """Raise if the parallel layout is not supported.

        Example::

            >>> HunYuanMoEV1ForCausalLM._validate_parallel_config(
            ...     HunYuanMoEV1Config(), tp=16, enable_expert_parallel=True
            ... )
        """
        if data_parallel_size != 1:
            raise NotImplementedError(
                f"data_parallel_size={data_parallel_size} is not supported for "
                "HunYuan-MoE-V1. Set data_parallel_size to 1."
            )
        if pipeline_parallel_size != 1:
            raise NotImplementedError(
                "Pipeline parallelism is not supported for HunYuan-MoE-V1. "
                "Set pipeline_parallel_size to 1."
            )

        heads_per_rank, rem = divmod(config.num_attention_heads, tp)
        if rem != 0 or heads_per_rank % 2 != 0:
            raise ValueError(
                f"tensor_parallel_size={tp} gives {config.num_attention_heads}/{tp} "
                "attention heads on each rank. The decode kernel needs an even "
                "whole number of query heads on each rank."
            )
        # <-- MODEL-SPECIFIC: the decode path holds one KV head on each rank,
        # so the TP degree is a multiple of the KV head count (KV heads are
        # replicated above it).
        kv = config.num_key_value_heads
        if tp % kv != 0:
            raise ValueError(
                f"tensor_parallel_size={tp} with num_key_value_heads={kv}: the "
                "decode path needs one KV head on each rank. Use a "
                f"tensor-parallel degree that is a multiple of {kv}."
            )
        if enable_expert_parallel:
            if ep_degree not in (1, tp):
                raise ValueError(
                    f"ep_degree={ep_degree} is not supported. With expert "
                    "parallelism this implementation shards the experts over "
                    f"the whole TP group (ep_degree={tp})."
                )
            if config.num_experts % tp != 0:
                raise ValueError(
                    f"num_experts={config.num_experts} is not divisible by "
                    f"tensor_parallel_size={tp}. Use a degree that divides it."
                )
        elif config.moe_intermediate_size % tp != 0:
            raise ValueError(
                f"moe_intermediate_size={config.moe_intermediate_size} is not "
                f"divisible by tensor_parallel_size={tp}. Use a degree that "
                "divides it, or enable expert parallelism."
            )
        if (config.intermediate_size * config.num_shared_expert) % tp != 0:
            raise ValueError(
                f"intermediate_size={config.intermediate_size} is not divisible "
                f"by tensor_parallel_size={tp}. Use a degree that divides it."
            )

    @staticmethod
    def _validate_length_config(
        config: HunYuanMoEV1Config,
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Raise if the model length or the prefill chunking is not supported.

        * HF dynamic NTK-alpha RoPE changes the frequencies again above
          ``max_position_embeddings``. This implementation keeps them fixed,
          so it limits the model length.
        * With segmented prefill on (``kv_segment_size_buckets``), each prefill
          step attends to the tokens of the earlier steps through the paged KV
          cache (``NF.segmented_attention``). With it off, a prefill step runs
          causal attention over its own tokens only (``NF.flash_attention``).
          A prompt longer than ``max_num_batched_tokens`` then prefills in
          more than one step, and each later step would ignore the earlier
          ones.

        Example::

            >>> HunYuanMoEV1ForCausalLM._validate_length_config(
            ...     HunYuanMoEV1Config(), None, 2048, 2048
            ... )
        """
        if max_model_len > config.max_position_embeddings:
            raise ValueError(
                f"max_model_len={max_model_len} is larger than "
                f"max_position_embeddings={config.max_position_embeddings}. "
                "Set --max-model-len to a value that is not larger."
            )
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"HunYuan-MoE-V1 on Neuron needs segmented prefill when a "
                f"prompt can prefill in more than one step "
                f"(max_num_batched_tokens={max_num_batched_tokens} < "
                f"max_model_len={max_model_len}). Set kv_segment_size_buckets "
                f"in neuron_config, or set max_num_batched_tokens to "
                f"max_model_len."
            )
