# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M3 Config
=================

<-- MODEL-SPECIFIC: All fields in this config are MiniMax-M3 text fields.

The checkpoint config is a vision-language wrapper. The model reads the text
config only. The vision tower and the projector are not implemented.

``from_configs`` accepts the three forms of the checkpoint config:

- the raw ``config.json`` dict,
- the vLLM ``MiniMaxM3Config`` object that the engine builds from it
  (``sparse_attention_config`` and ``moe_layer_freq``, as in the file),
- the transformers ``MiniMaxM3VLConfig`` object (flat ``index_*`` fields,
  ``mlp_layer_types`` and ``rope_parameters``).
"""

from dataclasses import dataclass, field

import torch

from vllm_neuron.model.neuron_config import NeuronConfig


def _text_config(hf_config):
    """Return the text sub-config of a wrapper config, or the config itself."""
    if isinstance(hf_config, dict):
        return hf_config.get("text_config", hf_config)
    getter = getattr(hf_config, "get_text_config", None)
    if getter is not None:
        return getter()
    return getattr(hf_config, "text_config", hf_config)


def _get(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _rope_theta(cfg) -> float:
    theta = _get(cfg, "rope_theta")
    if theta is None:
        params = _get(cfg, "rope_parameters") or {}
        theta = params.get("rope_theta")
    if theta is None:
        raise ValueError(
            "The MiniMax-M3 config has no rope_theta. "
            "Use the original checkpoint config.json."
        )
    return float(theta)


def _rope_type(cfg) -> str:
    """Return the RoPE type. A config without one uses the default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(cfg, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


def _rotary_dim(cfg, head_dim: int) -> int:
    rotary_dim = _get(cfg, "rotary_dim")
    if rotary_dim is not None:
        return int(rotary_dim)
    factor = _get(cfg, "partial_rotary_factor")
    if factor is None:
        params = _get(cfg, "rope_parameters") or {}
        factor = params.get("partial_rotary_factor", 1.0)
    return int(head_dim * float(factor))


def _moe_layers(cfg, num_layers: int) -> list[bool]:
    """Return one flag for each layer. True means that the layer uses MoE."""
    freq = _get(cfg, "moe_layer_freq")
    if isinstance(freq, (list, tuple)):
        return [bool(v) for v in freq]
    types = _get(cfg, "mlp_layer_types")
    if isinstance(types, (list, tuple)):
        return [t == "sparse" for t in types]
    raise ValueError(
        f"The MiniMax-M3 config has no per-layer MoE pattern for {num_layers} "
        "layers. Use the original checkpoint config.json."
    )


def _sparse_window(cfg) -> int:
    """Return the token count that the sparse attention indexer always keeps.

    The indexer keeps the top ``topk_blocks`` key blocks of ``block_size``
    tokens. A context of ``topk_blocks * block_size`` tokens or less has no
    more blocks than that, so the indexer keeps every block. 0 means that the
    config has no sparse attention.
    """
    sparse = _get(cfg, "sparse_attention_config") or {}
    if sparse:
        if not sparse.get("use_sparse_attention", False):
            return 0
        blocks = int(sparse.get("sparse_topk_blocks", 0))
        block_size = int(sparse.get("sparse_block_size", 0))
        return blocks * block_size
    types = _get(cfg, "layer_types")
    if isinstance(types, (list, tuple)) and "minimax_m3_sparse" not in types:
        return 0
    blocks = int(_get(cfg, "index_topk_blocks", 0) or 0)
    block_size = int(_get(cfg, "index_block_size", 0) or 0)
    return blocks * block_size


def _dtype(value) -> torch.dtype:
    if value is None:
        return torch.bfloat16
    if isinstance(value, str):
        return getattr(torch, value)
    return value


def _config_dtype(hf_config, text) -> torch.dtype:
    for cfg in (hf_config, text):
        for name in ("dtype", "torch_dtype"):
            value = _get(cfg, name)
            if value is not None:
                return _dtype(value)
    return torch.bfloat16


@dataclass
class MiniMaxM3Config:
    # <-- MODEL-SPECIFIC: Architecture parameters
    vocab_size: int = 200064
    hidden_size: int = 6144
    num_hidden_layers: int = 60
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 5000000.0
    rope_type: str = "default"
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    dense_intermediate_size: int = 12288
    intermediate_size: int = 3072
    shared_intermediate_size: int = 3072
    n_shared_experts: int = 1
    num_local_experts: int = 128
    num_experts_per_tok: int = 4
    routed_scaling_factor: float = 2.0
    scoring_func: str = "sigmoid"
    use_routing_bias: bool = True
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    swiglu_beta: float = 1.0
    use_qk_norm: bool = True
    qk_norm_type: str = "per_head"
    attention_output_gate: bool = False
    tie_word_embeddings: bool = False
    moe_layers: list[bool] = field(default_factory=list)
    # Dense causal attention is exact for a context of this length or less.
    # 0 means that the model has no sparse attention.
    sparse_window: int = 2048
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        """Read the text fields of a MiniMax-M3 checkpoint config.

        Example:
            >>> cfg = MiniMaxM3Config.from_configs(json.load(open("config.json")))
            >>> cfg.sparse_window
            2048
        """
        text = _text_config(hf_config)
        head_dim = int(_get(text, "head_dim") or 0) or (
            _get(text, "hidden_size") // _get(text, "num_attention_heads")
        )
        num_layers = int(_get(text, "num_hidden_layers"))
        return cls(
            vocab_size=int(_get(text, "vocab_size")),
            hidden_size=int(_get(text, "hidden_size")),
            num_hidden_layers=num_layers,
            num_attention_heads=int(_get(text, "num_attention_heads")),
            num_key_value_heads=int(_get(text, "num_key_value_heads")),
            head_dim=head_dim,
            rotary_dim=_rotary_dim(text, head_dim),
            rope_theta=_rope_theta(text),
            rope_type=_rope_type(text),
            max_position_embeddings=int(_get(text, "max_position_embeddings", 0)),
            rms_norm_eps=float(_get(text, "rms_norm_eps", 1e-6)),
            dense_intermediate_size=int(_get(text, "dense_intermediate_size")),
            intermediate_size=int(_get(text, "intermediate_size")),
            shared_intermediate_size=int(_get(text, "shared_intermediate_size")),
            n_shared_experts=int(_get(text, "n_shared_experts", 1)),
            num_local_experts=int(_get(text, "num_local_experts")),
            num_experts_per_tok=int(_get(text, "num_experts_per_tok")),
            routed_scaling_factor=float(_get(text, "routed_scaling_factor", 1.0)),
            scoring_func=str(_get(text, "scoring_func", "sigmoid")),
            use_routing_bias=bool(_get(text, "use_routing_bias", True)),
            swiglu_alpha=float(_get(text, "swiglu_alpha", 1.702)),
            swiglu_limit=float(_get(text, "swiglu_limit", 7.0)),
            swiglu_beta=float(_get(text, "swiglu_beta", 1.0) or 1.0),
            use_qk_norm=bool(_get(text, "use_qk_norm", True)),
            qk_norm_type=str(_get(text, "qk_norm_type", "per_head")),
            attention_output_gate=bool(_get(text, "attention_output_gate", False)),
            tie_word_embeddings=bool(_get(text, "tie_word_embeddings", False)),
            moe_layers=_moe_layers(text, num_layers),
            sparse_window=_sparse_window(text),
            torch_dtype=_config_dtype(hf_config, text),
            neuron_config=neuron_config,
        )
