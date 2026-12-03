# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GraniteMoeHybrid Config
=======================

<-- MODEL-SPECIFIC: All fields in this config are GraniteMoeHybrid-specific.

GraniteMoeHybrid mixes Mamba-2 mixer layers and attention layers.
``layer_types`` gives the mixer of each layer ("mamba" or "attention"). Each
layer has a top-k MoE block and a shared dense MLP. The model applies four
scalar multipliers: embedding, residual, attention softmax and logits.
"""

import json
from dataclasses import dataclass, field

import torch

from vllm_neuron.model.neuron_config import NeuronConfig

# The transformers config class maps the checkpoint layer types "mamba" and
# "attention" to these names. Map them back to the checkpoint names.
_LAYER_TYPE_ALIASES = {
    "linear_attention": "mamba",
    "full_attention": "attention",
}


def normalize_layer_types(layer_types: list[str] | None) -> list[str] | None:
    """Return the layer types with the checkpoint names "mamba" and "attention".

    Args:
        layer_types: Layer types from the checkpoint config or from the
            transformers config class. ``None`` is returned unchanged.

    Returns:
        The layer types with each alias changed to the checkpoint name.

    Example:
        >>> normalize_layer_types(["linear_attention", "full_attention"])
        ['mamba', 'attention']
    """
    if layer_types is None:
        return None
    return [_LAYER_TYPE_ALIASES.get(t, t) for t in layer_types]


@dataclass
class GraniteMoeHybridConfig:
    # <-- MODEL-SPECIFIC: Backbone parameters
    vocab_size: int = 49160
    hidden_size: int = 1536
    num_hidden_layers: int = 40
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16
    layer_types: list[str] = field(default_factory=list)

    # <-- MODEL-SPECIFIC: Scalar multipliers
    embedding_multiplier: float = 12.0
    residual_multiplier: float = 0.22
    attention_multiplier: float = 0.0078125
    logits_scaling: float = 6.0

    # <-- MODEL-SPECIFIC: Attention (NoPE)
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int | None = None
    attention_bias: bool = False
    position_embedding_type: str | None = "nope"

    # <-- MODEL-SPECIFIC: MoE and shared MLP
    num_local_experts: int = 62
    num_experts_per_tok: int = 6
    intermediate_size: int = 512
    shared_intermediate_size: int = 1024
    hidden_act: str = "silu"

    # <-- MODEL-SPECIFIC: Mamba-2 mixer
    mamba_n_heads: int = 48
    mamba_d_head: int = 64
    mamba_d_state: int = 128
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_n_groups: int = 1
    mamba_conv_bias: bool = True
    mamba_proj_bias: bool = False
    mamba_chunk_size: int = 256

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        self.layer_types = normalize_layer_types(self.layer_types)
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def mamba_intermediate_size(self) -> int:
        return self.mamba_expand * self.hidden_size

    @property
    def attention_layer_indices(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "attention"]

    @property
    def mamba_layer_indices(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "mamba"]

    def mamba_state_shapes(self, tp_size: int) -> tuple[tuple[int, ...], ...]:
        """Return the per-rank (conv, SSM) state shapes of one Mamba layer.

        The conv state holds the last ``d_conv - 1`` inputs of each conv
        channel: the x channels of this rank and the replicated B and C
        channels. The SSM state is ``[heads, d_state, head_dim]`` for the
        heads of this rank.

        Example:
            >>> GraniteMoeHybridConfig().mamba_state_shapes(2)
            ((1792, 3), (24, 128, 64))
        """
        conv_dim = (
            self.mamba_intermediate_size // tp_size
            + 2 * self.mamba_n_groups * self.mamba_d_state
        )
        return (
            (conv_dim, self.mamba_d_conv - 1),
            (self.mamba_n_heads // tp_size, self.mamba_d_state, self.mamba_d_head),
        )

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        """Build the config from an HF config object, a config dict or a path.

        The model computes in BF16, so ``torch_dtype`` stays BF16. The factory
        checks the checkpoint dtype and the engine dtype.

        Example:
            >>> GraniteMoeHybridConfig.from_configs(
            ...     {"hidden_size": 64, "num_attention_heads": 4}).head_dim
            16
        """
        # Use duck typing for the HF config. The model package does not import
        # transformers.
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif hasattr(hf_config, "to_dict"):
            config_dict = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            config_dict = dict(hf_config)
        else:
            config_dict = vars(hf_config)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        field_names.discard("torch_dtype")
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
