# SPDX-License-Identifier: Apache-2.0
"""
Gemma 4 / Gemma 3 text config
=============================

One config adapter for both families served by this package. ``from_configs`` dispatches on ``model_type``:

Gemma 4 (``gemma4`` / ``gemma4_text``; Gemma 4 31B):
  - Heterogeneous layers: SWA (head_dim=256, 16 KV heads) and Global
    (head_dim=512, 4 KV heads)
  - attention_k_eq_v on global layers (V copies K, no v_proj in checkpoint)
  - QK normalization (RMSNorm), V normalization (RMSNorm without learnable scale)
  - layer_scalar per layer (learned multiplicative factor)
  - final_logit_softcapping = 30.0
  - Partial RoPE for global layers (factor=0.25)
  - GeGLU activation (gelu_pytorch_tanh)
  - Scaled embeddings (multiply by sqrt(hidden_size))
  - 4 norms per layer
  - tie_word_embeddings=True
  - vocab_size=262144

Gemma 3 (``gemma3`` / ``gemma3_text``; gemma-3-1b/4b/12b/27b-it), text decoder only:
  - same skeleton (4 norms, QK-norm before RoPE, GeGLU, scaled and tied embeddings, 5 sliding : 1 full)
  - RMSNorm is ``(1 + w) * norm(x)``: ``norm_offset`` is set and the model folds the 1 into the weights at load
  - softmax scale ``query_pre_attn_scalar ** -0.5`` (256 -> 1/16; 27b: 168)
  - one head_dim and KV-head count for both layer types (256 / 8 for 12b; 27b: 128 / 16; 1b: 256 / 1)
  - RoPE: sliding theta 1e4, full theta 1e6 with linear scaling x8 (1b: no scaling)
  - no V-norm, no K=V, no layer_scalar, no final softcap; vocab 262208 (1b: 262144); window 1024 (1b: 512)
  The Hub's config.json omits most of these; their defaults live in transformers' ``Gemma3TextConfig``, so the
  text config is always re-parsed through it.

HF configs nest text parameters under text_config. This config class
extracts them to top-level for convenience. The vision tower config is ignored.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import torch
from transformers import PretrainedConfig

if (
    TYPE_CHECKING
):  # annotation only: keeps this module importable without vLLM (CPU tests)
    from vllm_neuron.model.neuron_config import NeuronConfig

GEMMA4_MODEL_TYPES = ("gemma4", "gemma4_text")
GEMMA3_MODEL_TYPES = ("gemma3", "gemma3_text")


# Global-layer geometry that some transformers releases (e.g. 5.17) drop when
# parsing the Gemma 4 config. Without them the global layers would silently get
# the sliding-layer KV head count.
_GLOBAL_LAYER_FIELDS = ("global_head_dim", "num_global_key_value_heads")


def _raw_fields_dropped_by_transformers(
    hf_config: PretrainedConfig, parsed: dict
) -> dict:
    nested = (
        parsed.get("text_config") if isinstance(parsed.get("text_config"), dict) else {}
    )
    missing = [k for k in _GLOBAL_LAYER_FIELDS if k not in parsed and k not in nested]
    name_or_path = getattr(hf_config, "_name_or_path", None)
    if not missing or not name_or_path:
        return {}
    from transformers.utils import cached_file

    path = cached_file(
        name_or_path, "config.json", _raise_exceptions_for_missing_entries=False
    )
    if path is None:
        return {}
    with open(path) as f:
        raw = json.load(f)
    raw = {**raw, **raw.get("text_config", {})}
    return {k: raw[k] for k in missing if k in raw}


class LayerGeometry(NamedTuple):
    """Everything that differs between layers (and between the two families) in one decoder layer."""

    layer_type: str  # "sliding_attention" or "full_attention"
    head_dim: int
    num_kv_heads: int
    sliding_window: int | None  # None on full-attention layers
    rope_theta: float
    partial_rotary_factor: float
    rope_linear_factor: float  # divides inv_freq (Gemma 3 full layers: 8); 1.0 = none
    k_eq_v: bool  # V reuses K (no v_proj in the checkpoint)
    v_norm: bool  # scale-free RMSNorm on V
    scaling: float  # softmax scale on Q.K
    intermediate_size: int  # MLP width (Gemma 4 E2B: doubled on the KV-shared layers)
    kv_shared: bool  # computes Q only and attends over the K/V of ``kv_source_layer``
    kv_source_layer: int  # layer whose K/V (and cache) this layer uses; the layer itself unless kv_shared


# Fields only Gemma 3 sets. The Gemma 4 path never reads them from the HF config, so its graph cannot change.
_GEMMA3_ONLY_FIELDS = (
    "model_family",
    "query_pre_attn_scalar",
    "attn_logit_softcapping",
    "norm_offset",
    "use_v_norm",
    "use_layer_scalar",
    "use_bidirectional_attention",
)


@dataclass
class Gemma4Config:
    vocab_size: int = 262144
    hidden_size: int = 5376
    intermediate_size: int = 21504
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    num_key_value_heads: int = 16  # SWA layers
    head_dim: int = 256  # SWA layers
    global_head_dim: int = 512  # Global layers
    num_global_key_value_heads: int | None = (
        None  # Global layers (None = use num_key_value_heads)
    )
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    sliding_window: int | None = 1024
    final_logit_softcapping: float = 30.0
    attention_k_eq_v: bool = False
    tie_word_embeddings: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Per-layer type list: "sliding_attention" or "full_attention"
    layer_types: list[str] = field(default_factory=list)

    # Gemma 4 E2B / E4B. All three are off (0 / False) in the 31B checkpoint and in every Gemma 3 config.
    # Per-layer input embeddings (PLE): a second embedding table of num_layers * hidden_size_per_layer_input
    # columns, plus a gated per-layer residual after the MLP.
    hidden_size_per_layer_input: int | None = 0
    vocab_size_per_layer_input: int | None = None
    # KV sharing: the last num_kv_shared_layers layers project Q only and attend over the K/V of the last
    # earlier layer of the same type (``kv_source_layer``).
    num_kv_shared_layers: int | None = 0
    # E2B: the MLP of the KV-shared layers is twice as wide.
    use_double_wide_mlp: bool = False
    # Gemma 4 26B-A4B: routed experts next to the dense MLP on every layer (moe.py). Off in every other config.
    enable_moe_block: bool = False
    num_experts: int | None = None
    top_k_experts: int | None = None
    moe_intermediate_size: int | None = None
    # Layer count of the checkpoint, set when GEMMA4_NUM_LAYERS truncates the model: the PLE tensors are packed
    # per layer, so the loader keeps the first num_hidden_layers slices of them.
    checkpoint_num_hidden_layers: int | None = None

    # RoPE parameters per layer type
    rope_parameters: dict = field(
        default_factory=lambda: {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
            },
        }
    )

    # Model family and the per-family switches. The defaults are Gemma 4; only _from_gemma3 changes them.
    model_family: str = "gemma4"
    query_pre_attn_scalar: float | None = None  # None: softmax scale 1.0 (Gemma 4)
    attn_logit_softcapping: float | None = (
        None  # not implemented; the factory rejects a value
    )
    norm_offset: bool = (
        False  # RMSNorm is (1 + w) * norm(x); the 1 is folded into w at load
    )
    use_v_norm: bool = True
    use_layer_scalar: bool = True
    use_bidirectional_attention: bool = False  # Gemma 3 text: must stay False (causal)

    # Framework config
    neuron_config: "NeuronConfig | None" = None

    @property
    def is_gemma3(self) -> bool:
        return self.model_family == "gemma3"

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: "NeuronConfig" = None
    ):
        if _model_type(hf_config) in GEMMA3_MODEL_TYPES:
            return cls._from_gemma3(hf_config, neuron_config)

        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
            config_dict.update(
                _raw_fields_dropped_by_transformers(hf_config, config_dict)
            )
        else:
            config_dict = hf_config

        # Gemma4 nests text params under text_config
        text_config = config_dict.get("text_config", {})
        if isinstance(text_config, dict):
            for k, v in text_config.items():
                if k not in config_dict:
                    config_dict[k] = v

        field_names = {f.name for f in cls.__dataclass_fields__.values()} - set(
            _GEMMA3_ONLY_FIELDS
        )
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        _apply_layer_override(filtered_dict)

        return cls(**filtered_dict)

    @classmethod
    def _from_gemma3(cls, hf_config, neuron_config=None):
        """Gemma 3 (``Gemma3ForConditionalGeneration`` with a nested ``text_config``, or a flat ``gemma3_text``).

        The text config is re-parsed through transformers' ``Gemma3TextConfig``, which fills the defaults the Hub
        config.json leaves out (head_dim, query_pre_attn_scalar, vocab, layer_types, rope_parameters) and converts
        the older ``rope_scaling`` / ``rope_local_base_freq`` / ``sliding_window_pattern`` fields.
        """
        from transformers import Gemma3TextConfig

        top = _as_dict(hf_config)
        text = top.get("text_config")
        text = _as_dict(text) if text is not None else dict(top)
        dtype = (
            getattr(hf_config, "torch_dtype", None)
            if isinstance(hf_config, PretrainedConfig)
            else None
        )
        for d in (text, top):
            if dtype is None:
                dtype = d.get("torch_dtype") or d.get("dtype")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)

        skip = {
            "model_type",
            "architectures",
            "_name_or_path",
            "transformers_version",
            "torch_dtype",
            "dtype",
            "vision_config",
            "text_config",
        }
        tc = Gemma3TextConfig(
            **{k: v for k, v in text.items() if k not in skip}
        ).to_dict()

        rope = tc["rope_parameters"]
        for layer_type, params in rope.items():
            if params.get("rope_type", "default") not in ("default", "linear"):
                raise ValueError(
                    f"Gemma 3 {layer_type} RoPE type {params.get('rope_type')!r} is not implemented "
                    "(only default and linear)"
                )
        head_dim = tc["head_dim"]
        kv_heads = tc["num_key_value_heads"]
        values = dict(
            model_family="gemma3",
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            intermediate_size=tc["intermediate_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            # One geometry for both layer types.
            global_head_dim=head_dim,
            num_global_key_value_heads=kv_heads,
            max_position_embeddings=tc["max_position_embeddings"],
            rms_norm_eps=tc["rms_norm_eps"],
            sliding_window=tc["sliding_window"],
            final_logit_softcapping=tc.get("final_logit_softcapping"),
            attn_logit_softcapping=tc.get("attn_logit_softcapping"),
            attention_k_eq_v=False,
            tie_word_embeddings=bool(
                top.get("tie_word_embeddings", tc.get("tie_word_embeddings", True))
            ),
            layer_types=list(tc["layer_types"]),
            hidden_size_per_layer_input=0,
            rope_parameters=rope,
            query_pre_attn_scalar=float(tc["query_pre_attn_scalar"]),
            norm_offset=True,
            use_v_norm=False,
            use_layer_scalar=False,
            use_bidirectional_attention=bool(
                tc.get("use_bidirectional_attention") or False
            ),
        )
        if dtype is not None:
            values["torch_dtype"] = dtype
        if neuron_config is not None:
            values["neuron_config"] = neuron_config
        _apply_layer_override(values)
        return cls(**values)

    def layer_geometry(self, layer_idx: int) -> LayerGeometry:
        is_global = self.is_global_layer(layer_idx)
        return LayerGeometry(
            layer_type=self.layer_types[layer_idx],
            head_dim=self.get_layer_head_dim(layer_idx),
            num_kv_heads=self.get_layer_num_kv_heads(layer_idx),
            sliding_window=None if is_global else self.sliding_window,
            rope_theta=self.get_layer_rope_theta(layer_idx),
            partial_rotary_factor=self.get_layer_partial_rotary_factor(layer_idx),
            rope_linear_factor=self.get_layer_rope_linear_factor(layer_idx),
            k_eq_v=is_global and self.attention_k_eq_v,
            v_norm=self.use_v_norm,
            scaling=(
                1.0
                if self.query_pre_attn_scalar is None
                else float(self.query_pre_attn_scalar) ** -0.5
            ),
            intermediate_size=self.get_layer_intermediate_size(layer_idx),
            kv_shared=self.is_kv_shared_layer(layer_idx),
            kv_source_layer=self.kv_source_layer(layer_idx),
        )

    # -- KV sharing (Gemma 4 E2B / E4B) --

    @property
    def first_kv_shared_layer_idx(self) -> int:
        """Index of the first KV-shared layer; ``num_hidden_layers`` when no layer shares (31B, Gemma 3).

        Counted from the checkpoint's layer count, so a GEMMA4_NUM_LAYERS truncation keeps the sharing pattern of
        the layers it keeps.
        """
        shared = self.num_kv_shared_layers or 0
        if shared <= 0:
            return self.num_hidden_layers
        total = self.checkpoint_num_hidden_layers or self.num_hidden_layers
        return total - shared

    def is_kv_shared_layer(self, layer_idx: int) -> bool:
        first = self.first_kv_shared_layer_idx
        return 0 < first <= layer_idx

    def kv_source_layer(self, layer_idx: int) -> int:
        """Layer whose K/V ``layer_idx`` attends over: itself, or for a KV-shared layer the last layer of the same
        type before the first shared layer (transformers ``Gemma4TextAttention.store_full_length_kv``)."""
        if not self.is_kv_shared_layer(layer_idx):
            return layer_idx
        layer_type = self.layer_types[layer_idx]
        first = self.first_kv_shared_layer_idx
        for j in range(first - 1, -1, -1):
            if self.layer_types[j] == layer_type:
                return j
        raise ValueError(
            f"KV-shared layer {layer_idx} ({layer_type}) has no earlier {layer_type} layer to read K/V from"
        )

    def stores_shared_kv(self, layer_idx: int) -> bool:
        """True for the layers whose K/V the KV-shared layers read."""
        return any(
            self.kv_source_layer(j) == layer_idx
            for j in range(self.first_kv_shared_layer_idx, self.num_hidden_layers)
        )

    def get_layer_intermediate_size(self, layer_idx: int) -> int:
        """MLP width; E2B doubles it on the KV-shared layers (transformers ``Gemma4TextMLP``)."""
        if self.use_double_wide_mlp and self.is_kv_shared_layer(layer_idx):
            return 2 * self.intermediate_size
        return self.intermediate_size

    def get_layer_head_dim(self, layer_idx: int) -> int:
        if self.layer_types[layer_idx] == "full_attention":
            return self.global_head_dim
        return self.head_dim

    def get_layer_num_kv_heads(self, layer_idx: int) -> int:
        if self.layer_types[layer_idx] == "full_attention":
            v = self.num_global_key_value_heads
            # transformers applies num_global_key_value_heads only together with attention_k_eq_v (31B,
            # 26B-A4B); E2B / E4B global layers keep num_key_value_heads.
            if v is None or (not self.is_gemma3 and not self.attention_k_eq_v):
                return self.num_key_value_heads
            return v
        return self.num_key_value_heads

    def get_layer_rope_theta(self, layer_idx: int) -> float:
        layer_type = self.layer_types[layer_idx]
        params = self.rope_parameters.get(layer_type, {})
        if layer_type == "full_attention":
            return params.get("rope_theta", 1000000.0)
        return params.get("rope_theta", 10000.0)

    def get_layer_partial_rotary_factor(self, layer_idx: int) -> float:
        layer_type = self.layer_types[layer_idx]
        if self.is_gemma3:
            return 1.0
        if layer_type == "full_attention":
            params = self.rope_parameters.get("full_attention", {})
            return params.get("partial_rotary_factor", 0.25)
        return 1.0

    def get_layer_rope_linear_factor(self, layer_idx: int) -> float:
        """Linear RoPE scaling factor (Gemma 3 full layers); 1.0 for every Gemma 4 layer."""
        if not self.is_gemma3:
            return 1.0
        params = self.rope_parameters.get(self.layer_types[layer_idx], {})
        if params.get("rope_type") == "linear":
            return float(params["factor"])
        return 1.0

    def is_global_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"


def _as_dict(cfg) -> dict:
    if isinstance(cfg, (str, bytes)):
        with open(cfg) as f:
            return json.load(f)
    if isinstance(cfg, PretrainedConfig):
        return cfg.to_dict()
    return dict(cfg)


def unsupported_gemma4_reasons(hf_config) -> list[str]:
    """Gemma 4 features this definition does not implement, read from the raw HF config.

    Such a checkpoint loads (the tensors it cannot use are skipped) and then serves garbage, so the factory rejects
    it at load. Read from the HF config itself, before ``GEMMA4_NUM_LAYERS`` can switch PLE off. Empty for the Gemma 4
    Hub checkpoints (31B, E2B, E4B, 26B-A4B) and for any Gemma 3 config.
    """
    if _model_type(hf_config) not in GEMMA4_MODEL_TYPES:
        return []
    top = _as_dict(hf_config)
    text = top.get("text_config")
    cfg = {**top, **(_as_dict(text) if text is not None else {})}
    reasons = []
    moe_on = bool(cfg.get("enable_moe_block"))
    experts = cfg.get("num_experts") or 0
    if experts and not moe_on:
        reasons.append(
            f"num_experts={experts} with enable_moe_block={cfg.get('enable_moe_block')!r}: experts without the MoE block"
        )
    if moe_on:
        # The MoE block (26B-A4B) is implemented: 128 experts, top-8, GELU-tanh experts next to the dense MLP.
        top_k = cfg.get("top_k_experts") or 0
        inter = cfg.get("moe_intermediate_size") or 0
        if not (experts > 1 and 0 < top_k <= min(experts, 8) and inter > 0):
            reasons.append(
                f"MoE with num_experts={experts!r}, top_k_experts={top_k!r}, moe_intermediate_size={inter!r}: "
                "needs num_experts > 1, 1 <= top_k_experts <= min(num_experts, 8) and moe_intermediate_size > 0"
            )
        act = cfg.get("hidden_activation", "gelu_pytorch_tanh")
        if act != "gelu_pytorch_tanh":
            reasons.append(
                f"MoE with hidden_activation={act!r}: only gelu_pytorch_tanh is implemented"
            )
    # KV sharing, per-layer input embeddings and the double-width MLP (E2B / E4B) are implemented.
    shared = cfg.get("num_kv_shared_layers") or 0
    layers = cfg.get("num_hidden_layers") or 0
    if shared and layers and shared >= layers:
        reasons.append(
            f"KV sharing with num_kv_shared_layers={shared} >= num_hidden_layers={layers}: no layer computes K/V"
        )
    return reasons


def _model_type(hf_config) -> str | None:
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f).get("model_type")
    if isinstance(hf_config, PretrainedConfig):
        return getattr(hf_config, "model_type", None)
    if isinstance(hf_config, dict):
        return hf_config.get("model_type")
    return None


def _apply_layer_override(values: dict) -> None:
    """Debug override: limit num_hidden_layers via the GEMMA4_NUM_LAYERS env var (both families).

    The checkpoint's layer count is kept in ``checkpoint_num_hidden_layers``: KV sharing is counted from it (a
    truncation to fewer layers than the first shared layer has no shared layer), and the PLE loaders keep the first
    ``num_hidden_layers`` per-layer slices of the packed PLE tensors.
    """
    override_layers = os.environ.get("GEMMA4_NUM_LAYERS")
    if override_layers is not None:
        n = int(override_layers)
        values.setdefault(
            "checkpoint_num_hidden_layers", values.get("num_hidden_layers")
        )
        values["num_hidden_layers"] = n
        # Truncate layer_types to match.
        if "layer_types" in values:
            values["layer_types"] = values["layer_types"][:n]
