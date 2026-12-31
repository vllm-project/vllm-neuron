# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 / Kimi-K3.1 config.

One config serves both checkpoints. The text model sits in ``text_config`` of
the ``KimiK3Config`` (``model_type`` ``kimi_k3`` or ``kimi_k31``). Kimi-K3.1 adds
``text_config.dsa_config`` (a DSA indexer on every MLA layer); Kimi-K3 has none.

Layer lists in the HF config are 1-based: layer ``i`` (0-based) is a KDA layer
when ``i + 1`` is in ``linear_attn_config["kda_layers"]``, an MLA layer
otherwise, and a DSA layer when ``i + 1`` is in ``dsa_config["dsa_layers"]``
(see ``KimiLinearConfig.is_kda_layer`` in the HF ``configuration_kimi_k3.py``).
This config stores the 0-based indices.

Padded head count and vLLM
--------------------------
vLLM checks that ``text_config.num_attention_heads`` divides by the
tensor-parallel size, and 96 does not divide by 128. To serve at TP 128, pass the
padded head count as the head count, and the real count in a second key, both
under ``text_config`` (vLLM reads the head count of this model from
``hf_text_config``)::

    --hf-overrides '{"text_config": {"num_attention_heads": 128, "unpadded_num_attention_heads": 96}}'

:meth:`KimiK3Config.from_configs` reads ``unpadded_num_attention_heads`` as the
real MLA head count and keeps the declared count in ``raw``; the factory checks
that the declared count is then the padded count of the TP degree
(:func:`padded_num_heads`).
"""

from dataclasses import dataclass, field

import torch

from vllm_neuron.model.neuron_config import NeuronConfig

MXFP4_FORMAT = "mxfp4-pack-quantized"
#: The ``text_config`` key that holds the real MLA head count when
#: ``num_attention_heads`` is overridden with the padded head count.
UNPADDED_HEADS_KEY = "unpadded_num_attention_heads"


def padded_num_heads(num_heads: int, world_size: int) -> int:
    """The head count padded to a multiple of ``world_size``: ``ceil(n / ws) * ws``."""
    return -(-num_heads // world_size) * world_size


def _get(cfg, name: str, default=None):
    """Return ``name`` of a PretrainedConfig, a dict or another object."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def text_config_of(hf_config):
    """Return the text config of a ``KimiK3Config`` (or the config itself)."""
    text = _get(hf_config, "text_config")
    return hf_config if text is None else text


def _dtype(value) -> torch.dtype:
    if value is None:
        return torch.bfloat16
    if isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))


def experts_are_mxfp4(quantization_config) -> bool:
    """Return True when the routed experts are compressed-tensors MXFP4.

    vLLM rewrites ``quant_method`` of the Kimi-K3 checkpoint from
    ``compressed-tensors`` to ``mxfp4`` (``KimiK3ForConditionalGenerationConfig``
    in ``vllm/model_executor/models/config.py``), so the check reads ``format``.
    """
    if not quantization_config:
        return False
    fmt = _get(quantization_config, "format")
    if fmt == MXFP4_FORMAT:
        return True
    groups = _get(quantization_config, "config_groups") or {}
    return any(_get(g, "format") == MXFP4_FORMAT for g in groups.values())


@dataclass
class KimiK3Config:
    # Core
    vocab_size: int = 163840
    hidden_size: int = 7168
    num_hidden_layers: int = 93
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    hidden_act: str = "situ"
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float | None = 25.0
    attn_res_block_size: int | None = 12

    # MLA (no RoPE: mla_use_nope; output gate)
    #: The real MLA head count of the checkpoint (not a padded count).
    num_attention_heads: int = 96
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    mla_use_output_gate: bool = True

    # KDA (0-based layer indices)
    kda_layers: tuple = ()
    kda_num_heads: int = 96
    kda_head_dim: int = 128
    short_conv_kernel_size: int = 4
    gate_lower_bound: float | None = -5.0
    use_full_rank_gate: bool = True

    # Dense MLP and MoE
    intermediate_size: int = 33792
    moe_intermediate_size: int = 3072
    num_experts: int | None = 896
    num_experts_per_token: int = 16
    num_shared_experts: int | None = 2
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    routed_scaling_factor: float = 1.0
    moe_renormalize: bool = True
    moe_router_activation_func: str = "sigmoid"
    num_expert_group: int = 1
    topk_group: int = 1
    routed_expert_hidden_size: int | None = 3584
    latent_moe_use_norm: bool = True
    experts_mxfp4: bool = False

    # DSA indexer (Kimi-K3.1; 0-based layer indices, empty for Kimi-K3)
    dsa_layers: tuple = ()
    index_topk: int = 2048
    index_n_heads: int = 32
    index_head_dim: int = 128

    # Raw HF fields kept for validation in the factory
    raw: dict = field(default_factory=dict, repr=False)

    neuron_config: NeuronConfig | None = None

    # -- layer types -------------------------------------------------------
    def is_kda_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.kda_layers

    def is_dsa_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dsa_layers

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.num_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def mla_cache_dim(self) -> int:
        """Width of one MLA cache row: ``[kv_a_layernorm(c_kv) | k_rot]``."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def moe_hidden_size(self) -> int:
        return self.routed_expert_hidden_size or self.hidden_size

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        text = text_config_of(hf_config)
        lac = _get(text, "linear_attn_config") or {}
        dsa = _get(text, "dsa_config") or {}
        # A config with fewer num_hidden_layers (a truncated test model) keeps the
        # release layer lists; HF ignores entries past the last layer, and so do we.
        n_layers = _get(text, "num_hidden_layers")
        kda_1b = [i for i in (_get(lac, "kda_layers") or []) if i <= n_layers]
        dsa_1b = [i for i in (_get(dsa, "dsa_layers") or []) if i <= n_layers]
        quant = _get(text, "quantization_config") or _get(
            hf_config, "quantization_config"
        )
        dtype = _get(text, "torch_dtype") or _get(text, "dtype")
        if dtype is None:
            dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        raw = {
            "mla_use_nope": _get(text, "mla_use_nope", False),
            "full_attn_layers": list(_get(lac, "full_attn_layers") or []),
            "num_nextn_predict_layers": _get(text, "num_nextn_predict_layers", 0),
            "topk_method": _get(text, "topk_method", "noaux_tc"),
            "num_key_value_heads": _get(text, "num_key_value_heads"),
            "dsa_config": dict(dsa) if dsa else None,
            "quantization_config": quant,
        }
        # A padded head count (hf_overrides) carries the real count in its own key.
        declared_heads = _get(text, "num_attention_heads")
        real_heads = _get(text, UNPADDED_HEADS_KEY)
        raw["declared_num_attention_heads"] = declared_heads
        raw[UNPADDED_HEADS_KEY] = real_heads
        beta = _get(text, "activation_situ_beta")
        return cls(
            vocab_size=_get(text, "vocab_size"),
            hidden_size=_get(text, "hidden_size"),
            num_hidden_layers=_get(text, "num_hidden_layers"),
            rms_norm_eps=_get(text, "rms_norm_eps", 1e-5),
            tie_word_embeddings=bool(
                _get(text, "tie_word_embeddings", False)
                or _get(hf_config, "tie_word_embeddings", False)
            ),
            torch_dtype=_dtype(dtype),
            hidden_act=_get(text, "hidden_act", "situ"),
            # HF: ``beta or 1.0`` (_get_situ_activation_params)
            activation_situ_beta=beta or 1.0,
            activation_situ_linear_beta=_get(text, "activation_situ_linear_beta"),
            attn_res_block_size=_get(text, "attn_res_block_size"),
            num_attention_heads=declared_heads if real_heads is None else int(real_heads),
            q_lora_rank=_get(text, "q_lora_rank"),
            kv_lora_rank=_get(text, "kv_lora_rank"),
            qk_nope_head_dim=_get(text, "qk_nope_head_dim"),
            qk_rope_head_dim=_get(text, "qk_rope_head_dim"),
            v_head_dim=_get(text, "v_head_dim"),
            mla_use_output_gate=bool(_get(text, "mla_use_output_gate", False)),
            kda_layers=tuple(i - 1 for i in kda_1b),
            kda_num_heads=_get(lac, "num_heads", 0),
            kda_head_dim=_get(lac, "head_dim", 0),
            short_conv_kernel_size=_get(lac, "short_conv_kernel_size", 4),
            gate_lower_bound=_get(lac, "gate_lower_bound"),
            use_full_rank_gate=bool(_get(lac, "use_full_rank_gate", False)),
            intermediate_size=_get(text, "intermediate_size"),
            moe_intermediate_size=_get(text, "moe_intermediate_size"),
            num_experts=_get(text, "num_experts"),
            num_experts_per_token=_get(text, "num_experts_per_token"),
            num_shared_experts=_get(text, "num_shared_experts"),
            first_k_dense_replace=_get(text, "first_k_dense_replace", 0),
            moe_layer_freq=_get(text, "moe_layer_freq", 1),
            routed_scaling_factor=_get(text, "routed_scaling_factor", 1.0),
            moe_renormalize=bool(_get(text, "moe_renormalize", True)),
            moe_router_activation_func=_get(
                text, "moe_router_activation_func", "sigmoid"
            ),
            num_expert_group=_get(text, "num_expert_group", 1) or 1,
            topk_group=_get(text, "topk_group", 1) or 1,
            routed_expert_hidden_size=_get(text, "routed_expert_hidden_size"),
            latent_moe_use_norm=bool(_get(text, "latent_moe_use_norm", False)),
            experts_mxfp4=experts_are_mxfp4(quant),
            dsa_layers=tuple(i - 1 for i in dsa_1b),
            index_topk=_get(dsa, "index_topk", 2048),
            index_n_heads=_get(dsa, "index_num_heads", 32),
            index_head_dim=_get(dsa, "index_head_dim", 128),
            raw=raw,
            neuron_config=neuron_config,
        )
