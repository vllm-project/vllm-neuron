# SPDX-License-Identifier: Apache-2.0
"""The classes that vLLM's ``ModelRegistry`` builds for Qwen3.5 checkpoints.

The dense checkpoints declare ``Qwen3_5ForConditionalGeneration`` and the
sparse ones ``Qwen3_5MoeForConditionalGeneration``; both build the same
decoder, which picks the dense MLP or the MoE block from the config. Register
these classes before the engine starts, from your script
(``ModelRegistry.register_model``) or with the ``vllm.general_plugins`` entry
point of this folder's ``pyproject.toml`` (see ``plugin.py``).
"""

from __future__ import annotations

from typing import ClassVar, Literal

import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _text_config(vllm_config):
    from .config import Qwen3_5TextConfig

    hf_config = vllm_config.model_config.hf_config
    text = Qwen3_5TextConfig.from_hf(getattr(hf_config, "text_config", None) or hf_config)
    return text.with_cache_dtype(getattr(vllm_config, "cache_config", None))


class Qwen3_5ForConditionalGeneration(nn.Module):
    """Factory for the dense Qwen3.5 checkpoints (text only).

    The class declares vLLM's hybrid interface (``is_hybrid`` and the state
    hooks), so vLLM plans a hybrid KV cache and the Neuron platform serves the
    model on Model Runner V2. It does not implement ``SupportsMultiModal``, so
    vLLM builds no multimodal processor.

    ``__init__`` takes ``vllm_config`` and the class has ``embed_input_ids``,
    ``compute_logits`` and ``forward`` only for vLLM's text-generation check.
    The Neuron runner builds the model with ``from_configs``.
    """

    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True
    # Prefix caching runs in vLLM's align mode: DeltaNet states are saved at
    # block ends and at one prefill checkpoint (``deltanet.forward_prefill``).
    supports_mamba_prefix_caching: ClassVar[Literal[True]] = True

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config) -> list:
        """Per-rank state geometry and checkpoint grid of each DeltaNet layer, for
        the Neuron platform (it must match the model's ``RecurrentLayerSpec``)."""
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_neuron.model.kv_cache import RecurrentLayerSpec

        from .model import Qwen3_5ForCausalLM

        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return [
            MambaSpec(
                block_size=-1,
                shapes=layer.state_shapes,
                dtypes=layer.state_dtypes,
                mamba_type=layer.state_backend_type,
                num_prefill_checkpoint_blocks=layer.state_num_prefill_checkpoint_blocks,
                prefill_checkpoint_alignment=layer.state_prefill_checkpoint_alignment,
            )
            for layer in Qwen3_5ForCausalLM.cache_layer_specs(
                _text_config(vllm_config), tp_size
            )
            if isinstance(layer, RecurrentLayerSpec)
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        """vLLM ``IsHybrid``: the state shapes of one DeltaNet layer."""
        return _text_config(vllm_config).state_shapes(
            vllm_config.parallel_config.tensor_parallel_size
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        """The state dtypes of one DeltaNet layer."""
        return _text_config(vllm_config).state_dtypes()

    @classmethod
    def get_mamba_state_copy_func(cls):
        """vLLM ``IsHybrid``: the state copy functions (used by prefix caching only)."""
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateCopyFuncCalculator,
        )

        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        if hf_config is None:
            raise TypeError(f"Build {type(self).__name__} with from_configs().")
        super().__init__()
        self._model = self.from_configs(hf_config, text_neuron_config)

    def forward(self, input_ids, positions, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids):
        return self._model.language_model.embed_tokens(input_ids, scatter_tokens=False)

    def compute_logits(self, hidden_states):
        return self._model.lm_head(hidden_states)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        """Build the text-only model. ``encoder_neuron_config`` is ignored."""
        from .model import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM.from_configs(
            hf_config, text_neuron_config=text_neuron_config
        )


class Qwen3_5MoeForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Factory for the sparse checkpoints (``model_type: qwen3_5_moe``).

    A separate class only because the checkpoint declares another architecture.
    """


__all__ = ["Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"]
