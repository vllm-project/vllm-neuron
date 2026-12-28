# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BailingMoeV3 config.

BailingMoeV3 (Ling 3.0) is a hybrid stack. Each group of ``layer_group_size``
layers has ``layer_group_size - 1`` Kimi delta attention (KDA) layers and one
multi-latent attention (MLA) layer at the end of the group. Layers from
``first_k_dense_replace`` on use a routed mixture of experts with one shared
expert.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The RoPE keys that default RoPE can have. Another key changes the frequencies.
_DEFAULT_ROPE_KEYS = frozenset(
    {"rope_type", "type", "rope_theta", "partial_rotary_factor"}
)

# Names of the per-rank state tensors of one KDA layer, in page order.
KDA_STATE_NAMES = ("conv", "recurrent")


def _get(config, key: str, default=None):
    """Read one field of a config object or of a config dict."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def resolve_default_rope(config) -> float | None:
    """Return ``rope_theta`` for a default RoPE config, or None if it has none.

    transformers >= 5 puts the RoPE settings in ``rope_parameters``, and
    ``rope_scaling`` can hold the same dict. A dict with ``rope_type``
    ``"default"`` and only the keys in ``_DEFAULT_ROPE_KEYS`` is default RoPE.

    The HF rotary embedding of this model sets ``partial_rotary_factor`` to
    1.0 and rotates all ``qk_rope_head_dim`` channels, so the factor in the
    config has no effect.

    Example:
        >>> resolve_default_rope({"rope_scaling": {
        ...     "rope_type": "default", "rope_theta": 6e6,
        ...     "partial_rotary_factor": 0.5}})
        6000000.0

    Raises:
        ValueError: The config has a RoPE type or a RoPE key that is not default.
    """
    theta = _get(config, "rope_theta")
    for key in ("rope_parameters", "rope_scaling"):
        rope = _get(config, key)
        if rope is None:
            continue
        rope = dict(rope)
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        extra = sorted(set(rope) - _DEFAULT_ROPE_KEYS)
        if rope_type != "default" or extra:
            raise ValueError(
                f"BailingMoeV3 on Neuron supports default RoPE only. The config "
                f"has {key}={rope!r}. Use a checkpoint with rope_type 'default'."
            )
        if rope.get("rope_theta") is not None:
            theta = rope["rope_theta"]
    return None if theta is None else float(theta)


@dataclass
class BailingMoeV3Config:
    # <-- MODEL-SPECIFIC: Shared dimensions (defaults of Ling-3.0-tiny)
    vocab_size: int = 157184
    hidden_size: int = 1536
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    head_dim: int = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    layer_group_size: int = 4

    # <-- MODEL-SPECIFIC: Multi-latent attention
    q_lora_rank: int | None = 256
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rope_theta: float = 6000000.0
    rope_interleave: bool = True
    gated_attention_proj_granularity_type: str | None = "head_wise"

    # <-- MODEL-SPECIFIC: Kimi delta attention
    short_conv_kernel_size: int = 4
    kda_lower_bound: float | None = -5.0
    kda_safe_gate: bool = True
    no_kda_lora: bool = True

    # <-- MODEL-SPECIFIC: Dense MLP and mixture of experts
    intermediate_size: int = 4608
    first_k_dense_replace: int = 1
    num_experts: int | None = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    num_shared_experts: int | None = 1
    moe_shared_expert_intermediate_size: int = 512
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5

    # Framework config
    neuron_config: NeuronConfig | None = field(default=None, repr=False)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def mla_cache_width(self) -> int:
        """Width of one MLA cache entry: the latent and the rotary key."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def is_mla_layer(self, layer_idx: int) -> bool:
        """Return True for an MLA layer, with the HF layer-type rule."""
        group = self.layer_group_size
        full_groups_end = self.num_hidden_layers // group * group
        return (layer_idx + 1) % group == 0 or layer_idx >= full_groups_end

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.num_experts is not None and layer_idx >= self.first_k_dense_replace

    @property
    def mla_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if self.is_mla_layer(i)]

    @property
    def kda_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_mla_layer(i)]

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig = None,
    ) -> "BailingMoeV3Config":
        """Build the config from an HF config object, a dict or a config.json path."""
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "dtype", None) or getattr(
                hf_config, "torch_dtype", None
            )
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)
        # transformers >= 5 names the field ``dtype``.
        if config_dict.get("torch_dtype") is None and config_dict.get("dtype"):
            config_dict["torch_dtype"] = config_dict["dtype"]

        rope_theta = resolve_default_rope(config_dict)
        config_dict = hoist_rope_parameters(config_dict)
        if rope_theta is not None:
            config_dict["rope_theta"] = rope_theta
        field_names = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in config_dict.items() if k in field_names}
        dtype = filtered.get("torch_dtype")
        if isinstance(dtype, str):
            filtered["torch_dtype"] = getattr(torch, dtype)
        elif dtype is None:
            filtered.pop("torch_dtype", None)
        if filtered.get("kda_lower_bound") is not None:
            filtered["kda_lower_bound"] = float(filtered["kda_lower_bound"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def check_tp_size(config: BailingMoeV3Config, tp_size: int) -> None:
    """Raise ``ValueError`` when ``tp_size`` does not shard every layer evenly.

    TP shards the attention heads of both mixers, the intermediate size of the
    dense MLP, of each expert and of the shared expert, and the vocabulary.

    Example:
        >>> check_tp_size(BailingMoeV3Config(), 8)
    """
    sizes = {
        "num_attention_heads": config.num_attention_heads,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
    }
    if config.num_experts is not None:
        sizes["moe_intermediate_size"] = config.moe_intermediate_size
        if config.num_shared_experts:
            sizes["moe_shared_expert_intermediate_size"] = (
                config.moe_shared_expert_intermediate_size * config.num_shared_experts
            )
    bad = {name: size for name, size in sizes.items() if size % tp_size != 0}
    if tp_size < 1 or bad:
        raise ValueError(
            f"BailingMoeV3 on Neuron needs a TP degree that divides "
            f"{sorted(sizes.items())}. TP {tp_size} does not divide {bad}. "
            f"Use a TP degree that divides {config.num_attention_heads}."
        )


def kda_state_layout(
    config: BailingMoeV3Config, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank state shapes and dtypes of one KDA layer.

    The conv state ``[3, W - 1, heads / TP * head_dim]`` holds the last
    ``W - 1`` inputs of the q, k and v convolutions, in the model dtype. The
    recurrent state ``[heads / TP, head_dim, head_dim]`` is FP32.

    Example:
        >>> kda_state_layout(BailingMoeV3Config(), 8)[0]
        ((3, 3, 256), (2, 128, 128))
    """
    check_tp_size(config, tp_size)
    heads = config.num_attention_heads // tp_size
    conv = (3, config.short_conv_kernel_size - 1, heads * config.head_dim)
    recurrent = (heads, config.head_dim, config.head_dim)
    return (conv, recurrent), (config.torch_dtype, torch.float32)
