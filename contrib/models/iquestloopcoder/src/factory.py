# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the IQuest Loop Coder model on the Neuron native backend."""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig


class IQuestLoopCoderForCausalLM(nn.Module):
    """Factory that validates the config and builds the IQuest Loop Coder model.

    vLLM's front end inspects this class to decide that the architecture is a
    text-generation model, so the class has the vLLM model interface
    (``__init__`` with ``vllm_config`` and ``prefix``, ``forward``,
    ``embed_input_ids`` and ``compute_logits``). The Neuron model runner calls
    :meth:`from_configs`, which returns the implementation in ``model.py``.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    """

    def __init__(
        self,
        hf_config: Any,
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
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the implementation."""
        from vllm.config import get_current_vllm_config_or_none

        cls._validate_config(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import IQuestLoopCoderForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the configuration is supported.

        An unsupported configuration stops at construction with a clear error.
        Without this check, it can show as a shape mismatch in a kernel or as
        a wrong result.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"IQuest Loop Coder on Neuron supports bfloat16 only. "
                f"The checkpoint dtype is {torch_dtype!r}. Use the BF16 checkpoint."
            )

        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "IQuest Loop Coder on Neuron does not support quantized "
                "checkpoints. Use the BF16 checkpoint."
            )

        loop_num = getattr(hf_config, "loop_num", 2)
        if loop_num != 2:
            raise ValueError(
                f"IQuest Loop Coder on Neuron supports loop_num=2 only. "
                f"The config has loop_num={loop_num}."
            )

        # <-- MODEL-SPECIFIC: the implementation has no bias parameters, an
        # untied LM head and the SiLU MLP.
        for key in ("attention_bias", "mlp_bias", "tie_word_embeddings"):
            if getattr(hf_config, key, False):
                raise ValueError(
                    f"IQuest Loop Coder on Neuron supports {key}=False only. "
                    f"The config has {key}=True."
                )
        hidden_act = getattr(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"IQuest Loop Coder on Neuron supports hidden_act='silu' only. "
                f"The config has hidden_act={hidden_act!r}."
            )

        # vLLM and transformers 5 can write a "default" RoPE dict into
        # rope_scaling. This dict does not scale RoPE, so accept it.
        for key in ("rope_scaling", "rope_parameters"):
            rope = getattr(hf_config, key, None)
            if not rope:
                continue
            rope_type = (
                rope.get("rope_type", rope.get("type", "default"))
                if isinstance(rope, dict)
                else rope
            )
            if rope_type != "default":
                raise ValueError(
                    f"IQuest Loop Coder on Neuron supports the default RoPE only. "
                    f"The config has {key}={rope!r}. Remove the RoPE scaling "
                    f"from the config."
                )

        if neuron_config is None:
            return

        if neuron_config.decode_context_length_buckets:
            raise ValueError(
                "IQuest Loop Coder does not support decode_context_length_buckets. "
                "The loop-1 global attention reads the full context. "
                "Remove decode_context_length_buckets from neuron_config."
            )
        if neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "IQuest Loop Coder does not support segmented prefill. "
                "Remove kv_segment_size_buckets from neuron_config, and set "
                "--max-num-batched-tokens to a value that is not less than "
                "--max-model-len."
            )
        if neuron_config.attention_dp_size > 1:
            raise ValueError(
                "IQuest Loop Coder does not support attention_dp_size > 1. "
                "Set attention_dp_size to 1."
            )
        if neuron_config.ep_degree > 1:
            raise ValueError("IQuest Loop Coder is a dense model. Set ep_degree to 1.")

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the prefill code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the check is skipped there.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        cache_config = getattr(vllm_config, "cache_config", None)
        if model_config is None or scheduler_config is None:
            return
        cls._validate_prefill_config(
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
            max_model_len=model_config.max_model_len,
            enable_prefix_caching=bool(
                getattr(cache_config, "enable_prefix_caching", False)
            ),
        )

    @staticmethod
    def _validate_prefill_config(
        max_num_batched_tokens: int,
        max_model_len: int,
        enable_prefix_caching: bool,
    ) -> None:
        """Refuse a prefill that would not read the cached context.

        A prefill step runs its three attentions (loop 0, the loop-1 global
        attention and the loop-1 window) over the tokens of that step only.
        Two engine settings would give a prefill step a cached context:

        * A prompt longer than ``max_num_batched_tokens`` prefills in more
          than one step (chunked prefill).
        * Prefix caching reuses the KV of an earlier request, and prefills
          only the rest of the prompt.

        Raises:
            ValueError: ``max_num_batched_tokens`` is smaller than
                ``max_model_len``, or prefix caching is on.

        Example:
            >>> IQuestLoopCoderForCausalLM._validate_prefill_config(2048, 2048, False)
        """
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"IQuest Loop Coder on Neuron prefills each prompt in one step "
                f"and does not support chunked prefill (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set --max-num-batched-tokens to --max-model-len."
            )
        if enable_prefix_caching:
            raise ValueError(
                "IQuest Loop Coder on Neuron does not support prefix caching: a "
                "prefill step does not read cached KV. Pass "
                "--no-enable-prefix-caching (enable_prefix_caching=False)."
            )
