# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo-V2 (``MiMoV2ForCausalLM``) configuration of the text decoder.

The checkpoint ``config.json`` uses the key names of the remote code of the
checkpoint (``hybrid_layer_pattern``, ``moe_layer_freq``, ``swa_rope_theta``,
``swa_num_key_value_heads``, ``layernorm_epsilon``) and a flat
``rope_parameters`` dict for the full-attention layers. ``from_configs`` also
accepts a ``rope_parameters`` dict keyed by layer type and the key names
``layer_types``, ``mlp_layer_types`` and ``rms_norm_eps``, and gives one
normalized dataclass. The vision and audio configs of the checkpoint are not
read: the model is the text decoder only.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

FULL = "full_attention"
SLIDING = "sliding_attention"
DENSE = "dense"
SPARSE = "sparse"


@dataclass
class MiMoV2Config:
    """Normalized MiMo-V2 text decoder parameters.

    The defaults are the values of ``XiaomiMiMo/MiMo-V2.6-Flash-RL``.

    Example:
        >>> cfg = MiMoV2Config.from_configs(hf_config, neuron_config)
        >>> cfg.layer_types[0]
        'full_attention'
    """

    vocab_size: int = 152576
    hidden_size: int = 4096
    intermediate_size: int = 16384
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    swa_num_key_value_heads: int = 8
    head_dim: int = 192
    v_head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 10000000.0
    swa_rope_theta: float = 10000.0
    sliding_window: int = 128
    attention_value_scale: float = 1.0
    rms_norm_eps: float = 1e-6
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    def num_kv_heads(self, layer_idx: int) -> int:
        """Return the total KV head count of one layer.

        Example:
            >>> cfg.num_kv_heads(1)
            8
        """
        if self.layer_types[layer_idx] == SLIDING:
            return self.swa_num_key_value_heads
        return self.num_key_value_heads

    def is_sliding(self, layer_idx: int) -> bool:
        """Return True if the layer uses sliding-window attention.

        Example:
            >>> cfg.is_sliding(0)
            False
        """
        return self.layer_types[layer_idx] == SLIDING

    def is_sparse(self, layer_idx: int) -> bool:
        """Return True if the layer uses the MoE block.

        Example:
            >>> cfg.is_sparse(0)
            False
        """
        return self.mlp_layer_types[layer_idx] == SPARSE

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "MiMoV2Config":
        """Build the normalized config from a HF config, a dict, or a path.

        Example:
            >>> MiMoV2Config.from_configs("/path/to/config.json")
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                d = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            d = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                d["torch_dtype"] = dtype
        else:
            d = dict(hf_config)
        return cls(**_normalize(d), neuron_config=neuron_config)


def _first(d: dict, *keys, default=None):
    """Return the value of the first key of ``keys`` that ``d`` sets."""
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def rope_parameter_sets(d: dict) -> tuple[dict, dict]:
    """Return the RoPE parameters of the full and the sliding layers.

    ``rope_parameters`` (or ``rope_scaling``) is either keyed by layer type or
    one flat dict. A flat dict holds the parameters of the full layers; the
    sliding layers then take ``swa_rope_theta`` and the same rotary factor.

    Example:
        >>> rope_parameter_sets({"rope_parameters": {"rope_theta": 1e7}})
        ({'rope_theta': 10000000.0}, {})
    """
    rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
    if not isinstance(rope, dict):
        return {}, {}
    if FULL in rope or SLIDING in rope:
        return dict(rope.get(FULL) or {}), dict(rope.get(SLIDING) or {})
    return dict(rope), {}


def _normalize(d: dict) -> dict:
    n_layers = d["num_hidden_layers"]
    head_dim = d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"]

    layer_types = d.get("layer_types")
    if layer_types is None:
        pattern = d.get("hybrid_layer_pattern") or [0] * n_layers
        layer_types = [SLIDING if p == 1 else FULL for p in pattern]
    mlp_types = d.get("mlp_layer_types")
    if mlp_types is None:
        freq = d.get("moe_layer_freq") or [0] * n_layers
        mlp_types = [SPARSE if f else DENSE for f in freq]

    full_rope, swa_rope = rope_parameter_sets(d)
    rope_theta = _first(d, "rope_theta", default=full_rope.get("rope_theta"))
    swa_theta = _first(
        swa_rope, "rope_theta", default=_first(d, "swa_rope_theta", default=rope_theta)
    )
    factor = _first(
        d, "partial_rotary_factor", default=full_rope.get("partial_rotary_factor")
    )
    factor = 1.0 if factor is None else factor
    swa_factor = _first(swa_rope, "partial_rotary_factor", default=factor)
    # The remote code of the checkpoint uses int(head_dim * partial_rotary_factor)
    # rotary channels.
    rotary_dim = int(head_dim * factor)
    if int(head_dim * swa_factor) != rotary_dim:
        raise ValueError(
            "The rotary dimension of the sliding layers is different from the "
            "full layers. The implementation supports one rotary dimension "
            "for all layers."
        )

    swa_kv = _first(d, "swa_num_key_value_heads", default=d["num_key_value_heads"])

    dtype = d.get("torch_dtype") or d.get("dtype") or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))

    return dict(
        vocab_size=d["vocab_size"],
        hidden_size=d["hidden_size"],
        intermediate_size=d["intermediate_size"],
        moe_intermediate_size=d.get("moe_intermediate_size") or d["intermediate_size"],
        num_hidden_layers=n_layers,
        num_attention_heads=d["num_attention_heads"],
        num_key_value_heads=d["num_key_value_heads"],
        swa_num_key_value_heads=swa_kv,
        head_dim=head_dim,
        v_head_dim=d.get("v_head_dim") or head_dim,
        rotary_dim=rotary_dim,
        rope_theta=float(rope_theta),
        swa_rope_theta=float(swa_theta),
        sliding_window=_first(d, "sliding_window", "sliding_window_size"),
        attention_value_scale=float(_first(d, "attention_value_scale", default=1.0)),
        rms_norm_eps=float(
            _first(d, "rms_norm_eps", "layernorm_epsilon", default=1e-6)
        ),
        n_routed_experts=_first(d, "n_routed_experts", "num_local_experts", default=0),
        num_experts_per_tok=d.get("num_experts_per_tok") or 1,
        norm_topk_prob=bool(d.get("norm_topk_prob", True)),
        routed_scaling_factor=float(_first(d, "routed_scaling_factor", default=1.0)),
        layer_types=list(layer_types),
        mlp_layer_types=list(mlp_types),
        tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
        torch_dtype=dtype,
    )
