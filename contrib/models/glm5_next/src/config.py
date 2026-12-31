# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
GLM-5.3-Flash (Glm5Next) text config
====================================

<-- MODEL-SPECIFIC: All fields in this config are GLM-5.3-Flash specific.

The text model (``glm5_next_text``) has 45 decoder layers with a hidden size
of 4096:

  - Three of four layers use Kimi delta attention (KDA). Each fourth layer
    uses multi-head latent attention (MLA) with a sparse-attention indexer
    and no positional encoding (NoPE).
  - The first three layers use a dense MLP. The other layers use a MoE with
    288 routed experts, top-8 sigmoid routing and one shared expert.
  - Manifold-constrained hyper-connections (mHC) keep 4 residual streams.

The checkpoint config is a composite ``glm5_next`` config with the text
fields in ``text_config``. ``from_configs`` reads the text fields from either
form, and from the raw ``linear_attn_config`` dict of the KDA layers.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

TEXT_MODEL_TYPE = "glm5_next_text"
LINEAR_ATTENTION = "linear_attention"
SPARSE_ATTENTION = "deepseek_sparse_attention"
DENSE_MLP = "dense"
SPARSE_MLP = "sparse"

# The two recurrent states of a KDA layer, in page order.
KDA_STATE_NAMES = ("conv", "recurrent")

# Each entry gives the dataclass field and the source names, in priority order.
_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "n_routed_experts": ("n_routed_experts", "num_local_experts"),
    "torch_dtype": ("torch_dtype", "dtype"),
}

# Keys of the raw ``linear_attn_config`` dict and their dataclass fields.
_LINEAR_ATTN_KEYS: dict[str, str] = {
    "num_heads": "linear_num_heads",
    "head_dim": "linear_head_dim",
    "short_conv_kernel_size": "linear_conv_kernel_dim",
    "gate_lower_bound": "linear_lower_bound",
}

_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class Glm5NextConfig:
    # <-- MODEL-SPECIFIC: GLM-5.3-Flash text architecture parameters
    model_type: str = TEXT_MODEL_TYPE
    vocab_size: int = 154880
    hidden_size: int = 4096
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 45
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    max_position_embeddings: int = 1048576

    # MLA
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int | None = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    attention_bias: bool = False
    index_topk: int = 2048

    # KDA
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_lower_bound: float | None = -5.0

    # MoE
    n_routed_experts: int = 288
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    swiglu_limit: float | None = 10.0

    # mHC
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        n = self.num_hidden_layers
        if not self.layer_types:
            self.layer_types = [
                SPARSE_ATTENTION if i % 4 == 3 else LINEAR_ATTENTION for i in range(n)
            ]
        if not self.mlp_layer_types:
            self.mlp_layer_types = [
                DENSE_MLP if i < min(3, n) else SPARSE_MLP for i in range(n)
            ]
        # HF names the MLA layers "full_attention" in older configs.
        self.layer_types = [
            SPARSE_ATTENTION if t == "full_attention" else t
            for t in self.layer_types[:n]
        ]
        self.mlp_layer_types = list(self.mlp_layer_types[:n])
        if len(self.layer_types) != n or len(self.mlp_layer_types) != n:
            raise ValueError(
                f"The config has {len(self.layer_types)} layer types and "
                f"{len(self.mlp_layer_types)} MLP layer types for {n} layers. "
                "Give one entry for each layer."
            )
        unknown = set(self.layer_types) - {LINEAR_ATTENTION, SPARSE_ATTENTION}
        unknown |= set(self.mlp_layer_types) - {DENSE_MLP, SPARSE_MLP}
        if unknown:
            raise ValueError(
                f"The config has the unknown layer types {sorted(unknown)}. "
                f"Use {LINEAR_ATTENTION!r} or {SPARSE_ATTENTION!r} in layer_types "
                f"and {DENSE_MLP!r} or {SPARSE_MLP!r} in mlp_layer_types."
            )
        if isinstance(self.torch_dtype, str):
            name = self.torch_dtype.removeprefix("torch.")
            if name not in _DTYPES:
                raise ValueError(
                    f"The config dtype {self.torch_dtype!r} is not supported. "
                    "Use bfloat16 or float32."
                )
            self.torch_dtype = _DTYPES[name]

    def is_linear_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == LINEAR_ATTENTION

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == SPARSE_MLP

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "Glm5NextConfig":
        """Build the text config from an HF config, a config dict or a JSON path.

        Example:
            >>> cfg = Glm5NextConfig.from_configs({"text_config": {"hidden_size": 64}})
            >>> cfg.hidden_size
            64
        """
        config_dict = _text_config_dict(hf_config)

        linear_cfg = config_dict.get("linear_attn_config") or {}
        for key, target in _LINEAR_ATTN_KEYS.items():
            if target not in config_dict and key in linear_cfg:
                config_dict[target] = linear_cfg[key]

        for target, names in _FIELD_ALIASES.items():
            for name in names:
                if config_dict.get(name) is not None:
                    config_dict[target] = config_dict[name]
                    break

        names = {f.name for f in cls.__dataclass_fields__.values()}
        values = {k: v for k, v in config_dict.items() if k in names and v is not None}
        # None is a valid value: no lower bound on the KDA decay.
        if "linear_lower_bound" in config_dict:
            values["linear_lower_bound"] = config_dict["linear_lower_bound"]
        if neuron_config is not None:
            values["neuron_config"] = neuron_config
        return cls(**values)


def _text_config_dict(hf_config) -> dict:
    """Return the text fields of an HF config as a dict, with the model dtype."""
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            hf_config = json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        text = getattr(hf_config, "text_config", None)
        source = text if text is not None else hf_config
        config_dict = source.to_dict()
        dtype = getattr(source, "torch_dtype", None) or getattr(
            hf_config, "torch_dtype", None
        )
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    config_dict = dict(hf_config)
    text = config_dict.get("text_config")
    if text is None:
        return config_dict
    if isinstance(text, PretrainedConfig):
        text = text.to_dict()
    merged = dict(text)
    for key in ("torch_dtype", "dtype"):
        if merged.get(key) is None and config_dict.get(key) is not None:
            merged[key] = config_dict[key]
    return merged


def kda_state_layout(
    config: Glm5NextConfig, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank (conv, recurrent) state shapes and dtypes of a KDA layer.

    - conv: ``[3 * heads * head_dim, kernel - 1]`` in the model dtype. It keeps
      the last ``kernel - 1`` q, k and v projections of the request.
    - recurrent: ``[heads, head_dim, head_dim]`` in FP32.

    Example:
        >>> kda_state_layout(Glm5NextConfig(), 64)[0]
        ((384, 3), (1, 128, 128))
    """
    heads = config.linear_num_heads // tp_size
    head_dim = config.linear_head_dim
    shapes = (
        (3 * heads * head_dim, config.linear_conv_kernel_dim - 1),
        (heads, head_dim, head_dim),
    )
    return shapes, (config.torch_dtype, torch.float32)


def kda_recurrent_layer_spec(name: str, config: Glm5NextConfig, tp_size: int):
    """Return the ``RecurrentLayerSpec`` of one KDA layer at ``tp_size``.

    The model and the factory both build their state declarations here, so
    the runner and the platform see one state page size.
    """
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import RecurrentLayerSpec

    shapes, dtypes = kda_state_layout(config, tp_size)
    return RecurrentLayerSpec(
        name=name,
        state_shapes=shapes,
        state_dtypes=dtypes,
        state_names=KDA_STATE_NAMES,
        # vLLM serves Kimi delta attention with the GDN state backend.
        state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
