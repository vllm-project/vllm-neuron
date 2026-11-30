# SPDX-License-Identifier: Apache-2.0
"""Config for GLM-5.x (``GlmMoeDsaForCausalLM``, ``model_type: glm_moe_dsa``).

78 decoder layers of ``x + MLA(norm(x))``, ``x + MLP(norm(x))``: MLA with a DSA
indexer (21 ``"full"`` layers run it, the rest reuse the last full layer's
selection), layers 0-2 a dense SwiGLU, the others 256 routed experts + 1 shared.
Both RoPEs are interleaved; the indexer rotates the FIRST ``qk_rope_head_dim``
dims of its 128.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig


def _dtype_of(cfg: PretrainedConfig, default: torch.dtype) -> torch.dtype:
    raw = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        return getattr(torch, raw.replace("torch.", ""))
    return default


@dataclass
class GLMDsaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    rms_norm_eps: float

    # MLA
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float

    # DSA indexer
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    indexer_types: tuple[str, ...]

    # MoE
    mlp_layer_types: tuple[str, ...]
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    routed_scaling_factor: float
    norm_topk_prob: bool

    tie_word_embeddings: bool
    max_position_embeddings: int
    torch_dtype: torch.dtype
    neuron_quantization: dict | None = None

    neuron_config: object | None = field(default=None, repr=False)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_latent_dim(self) -> int:
        """What MLA caches per token: the normed latent plus the shared rope key."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse"

    @classmethod
    def from_hf(cls, hf: PretrainedConfig) -> GLMDsaConfig:
        if isinstance(hf, (str, bytes, os.PathLike)):
            with open(hf) as f:
                hf = PretrainedConfig.from_dict(json.load(f))
        get = lambda name, default=None: getattr(hf, name, default)
        n_layers = hf.num_hidden_layers
        rope = get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError(f"GLM on Neuron implements the default RoPE only, got {rope}")
        if get("n_group", 1) != 1 or get("topk_group", 1) != 1:
            raise NotImplementedError("grouped expert routing is not implemented")
        if get("scoring_func", "sigmoid") != "sigmoid":
            raise NotImplementedError(f"scoring_func={get('scoring_func')!r}")
        if not get("rope_interleave", True) or not get("indexer_rope_interleave", True):
            raise NotImplementedError("GLM on Neuron implements interleaved RoPE only")
        first_dense = get("first_k_dense_replace", 3)
        mlp_layer_types = get("mlp_layer_types") or (
            ["dense"] * first_dense + ["sparse"] * (n_layers - first_dense)
        )
        indexer_types = get("indexer_types")
        if not indexer_types:
            freq, offset = get("index_topk_freq", 4), get("index_skip_topk_offset", 3)
            indexer_types = [
                "full" if max(i - offset + 1, 0) % freq == 0 else "shared"
                for i in range(n_layers)
            ]
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_hidden_layers=n_layers,
            rms_norm_eps=hf.rms_norm_eps,
            num_attention_heads=hf.num_attention_heads,
            q_lora_rank=hf.q_lora_rank,
            kv_lora_rank=hf.kv_lora_rank,
            qk_nope_head_dim=hf.qk_nope_head_dim,
            qk_rope_head_dim=hf.qk_rope_head_dim,
            v_head_dim=hf.v_head_dim,
            rope_theta=float(rope.get("rope_theta", get("rope_theta", 8.0e6))),
            index_topk=get("index_topk", 2048),
            index_n_heads=get("index_n_heads", 32),
            index_head_dim=get("index_head_dim", 128),
            indexer_types=tuple(indexer_types),
            mlp_layer_types=tuple(mlp_layer_types),
            n_routed_experts=hf.n_routed_experts,
            n_shared_experts=get("n_shared_experts", 1),
            num_experts_per_tok=hf.num_experts_per_tok,
            moe_intermediate_size=hf.moe_intermediate_size,
            routed_scaling_factor=float(get("routed_scaling_factor", 2.5)),
            norm_topk_prob=bool(get("norm_topk_prob", True)),
            tie_word_embeddings=bool(get("tie_word_embeddings", False)),
            max_position_embeddings=get("max_position_embeddings", 1048576),
            torch_dtype=_dtype_of(hf, torch.bfloat16),
            neuron_quantization=get("neuron_quantization"),
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: object | None = None
    ) -> GLMDsaConfig:
        config = cls.from_hf(hf_config)
        config.neuron_config = neuron_config
        return config
