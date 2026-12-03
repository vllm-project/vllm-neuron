# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Kimi-Linear Config
==================

<-- MODEL-SPECIFIC: All fields in this config are Kimi-Linear specific.
Reference model: moonshotai/Kimi-Linear-48B-A3B-Base.

- 27 layers. Layer ``i`` is a KDA (Kimi delta attention) layer when ``i + 1``
  is in ``linear_attn_config["kda_layers"]``, and an MLA layer when ``i + 1``
  is in ``linear_attn_config["full_attn_layers"]`` (the lists are 1-based).
- MLA: 32 heads, no q LoRA, kv_lora_rank 512, nope 128, rope 64, v 128.
  ``mla_use_nope`` is True, so the MLA layers apply no rotary embedding.
- KDA: 32 heads, head_dim 128, short convolution kernel 4. Each KDA layer
  keeps a per-request state: a convolution window and a ``[d, d]`` delta-rule
  state for each head.
- MoE: 256 experts, top 8, sigmoid router with a selection bias, one shared
  expert. Layers ``< first_k_dense_replace`` use a dense MLP.
"""

import json
from dataclasses import dataclass, field

import torch

from vllm_neuron.model.neuron_config import NeuronConfig

MODEL_TYPE = "kimi_linear"

# Names of the two state tensors of a KDA layer, in the order of the state
# shapes: the convolution window, then the delta-rule state.
KDA_STATE_NAMES = ("conv", "recurrent")

# The KDA recurrence kernel keeps one [dk, dv] state tile on the partitions.
_KDA_MAX_HEAD_DIM = 128


@dataclass
class KimiLinearConfig:
    # <-- MODEL-SPECIFIC: Kimi-Linear-48B-A3B architecture parameters
    vocab_size: int = 163840
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 27
    num_attention_heads: int = 32
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # MLA
    q_lora_rank: int | None = None
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    mla_use_nope: bool = True
    mla_use_output_gate: bool = False

    # MoE
    num_experts: int | None = 256
    num_experts_per_token: int = 8
    moe_intermediate_size: int = 1024
    num_shared_experts: int = 1
    routed_scaling_factor: float = 2.446
    moe_renormalize: bool = True
    moe_router_activation_func: str = "sigmoid"
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    use_grouped_topk: bool = True
    num_expert_group: int = 1
    topk_group: int = 1
    topk_method: str | None = "noaux_tc"

    # KDA
    linear_attn_config: dict = field(default_factory=dict)

    # Fields of other checkpoints of the vLLM config class. Kimi-Linear leaves
    # them unset, and the model does not implement them.
    routed_expert_hidden_size: int | None = None
    latent_moe_use_norm: bool = False
    attn_res_block_size: int | None = None
    activation_situ_beta: float | None = None
    activation_situ_linear_beta: float | None = None
    quantization_config: dict | None = None

    # Framework config
    neuron_config: NeuronConfig | None = None

    @property
    def kda_num_heads(self) -> int:
        return self.linear_attn_config["num_heads"]

    @property
    def kda_head_dim(self) -> int:
        return self.linear_attn_config["head_dim"]

    @property
    def kda_conv_size(self) -> int:
        return self.linear_attn_config["short_conv_kernel_size"]

    def is_kda_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.linear_attn_config.get("kda_layers", ())

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.num_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    @property
    def kda_layer_ids(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if self.is_kda_layer(i)]

    @property
    def mla_layer_ids(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_kda_layer(i)]

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None):
        """Make the config from a path, a dict, or a config object.

        The function reads a config object through ``to_dict``, so it accepts
        the vLLM ``KimiLinearConfig`` and a plain ``PretrainedConfig``. It
        accepts the ``dtype`` key and the older ``torch_dtype`` key.

        Raises:
            ValueError: The config is not a Kimi-Linear config, or it has a
                field that the model does not implement (see ``validate``).
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif hasattr(hf_config, "to_dict"):
            config_dict = hf_config.to_dict()
            for key in ("dtype", "torch_dtype"):
                value = getattr(hf_config, key, None)
                if value is not None:
                    config_dict[key] = value
        else:
            config_dict = dict(hf_config)

        model_type = config_dict.get("model_type")
        if model_type != MODEL_TYPE:
            raise ValueError(
                f"The config has model_type {model_type!r}. This implementation "
                f"supports {MODEL_TYPE!r} only."
            )
        if not config_dict.get("linear_attn_config"):
            raise ValueError(
                "The config has no linear_attn_config. Kimi-Linear lists its KDA "
                "and full-attention layers in linear_attn_config."
            )

        dtype = config_dict.get("torch_dtype") or config_dict.get("dtype")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        config_dict["torch_dtype"] = dtype if dtype is not None else torch.bfloat16

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {
            k: v for k, v in config_dict.items() if k in field_names and v is not None
        }
        # These fields are None in the checkpoint and must stay None.
        for key in ("q_lora_rank", "topk_method", "num_experts"):
            if key in config_dict and config_dict[key] is None:
                filtered[key] = None
        filtered["linear_attn_config"] = dict(config_dict["linear_attn_config"])
        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        config = cls(**filtered)
        config.validate()
        return config

    def validate(self) -> None:
        """Refuse the fields that this implementation does not support.

        Raises:
            ValueError: With the field and the supported value.
        """
        unsupported = []
        if self.q_lora_rank is not None:
            unsupported.append(f"q_lora_rank={self.q_lora_rank} (use None)")
        if not self.mla_use_nope:
            unsupported.append("mla_use_nope=False (RoPE in the MLA layers)")
        if self.mla_use_output_gate:
            unsupported.append("mla_use_output_gate=True")
        if self.num_experts is None:
            unsupported.append("num_experts=None (a model without MoE layers)")
        if self.moe_router_activation_func != "sigmoid":
            unsupported.append(
                f"moe_router_activation_func={self.moe_router_activation_func!r} "
                "(use 'sigmoid')"
            )
        if self.num_expert_group != 1 or self.topk_group != 1:
            unsupported.append(
                f"num_expert_group={self.num_expert_group}, topk_group="
                f"{self.topk_group} (grouped top-k; use 1 and 1)"
            )
        if self.topk_method not in (None, "noaux_tc"):
            unsupported.append(f"topk_method={self.topk_method!r}")
        if self.moe_layer_freq != 1:
            unsupported.append(f"moe_layer_freq={self.moe_layer_freq} (use 1)")
        if self.num_shared_experts < 1:
            unsupported.append(f"num_shared_experts={self.num_shared_experts}")
        if self.hidden_act != "silu":
            unsupported.append(f"hidden_act={self.hidden_act!r} (use 'silu')")
        if self.tie_word_embeddings:
            unsupported.append("tie_word_embeddings=True")
        if self.quantization_config:
            unsupported.append("quantization_config (a quantized checkpoint)")
        for name in (
            "routed_expert_hidden_size",
            "attn_res_block_size",
            "activation_situ_beta",
            "activation_situ_linear_beta",
        ):
            if getattr(self, name) is not None:
                unsupported.append(f"{name}={getattr(self, name)}")
        if self.latent_moe_use_norm:
            unsupported.append("latent_moe_use_norm=True")

        linear = self.linear_attn_config
        for key in ("kda_layers", "full_attn_layers", "num_heads", "head_dim"):
            if key not in linear:
                unsupported.append(f"linear_attn_config without {key!r}")
        if linear.get("use_full_rank_gate"):
            unsupported.append("linear_attn_config.use_full_rank_gate=True")
        for key, base in (("num_k_heads", "num_heads"), ("head_k_dim", "head_dim")):
            if linear.get(key) not in (None, linear.get(base)):
                unsupported.append(
                    f"linear_attn_config.{key}={linear[key]} (must equal {base})"
                )
        if "kda_layers" in linear and "full_attn_layers" in linear:
            kda = set(linear["kda_layers"])
            full = set(linear["full_attn_layers"])
            if kda & full or kda | full != set(range(1, self.num_hidden_layers + 1)):
                unsupported.append(
                    "linear_attn_config layer lists that do not split layers 1 to "
                    f"{self.num_hidden_layers} into KDA and full-attention layers"
                )
            if not full:
                unsupported.append(
                    "a model without full-attention layers (the runner reads the "
                    "token slots from an attention layer)"
                )
        if linear.get("head_dim", 0) > _KDA_MAX_HEAD_DIM:
            unsupported.append(
                f"linear_attn_config.head_dim={linear['head_dim']} (at most "
                f"{_KDA_MAX_HEAD_DIM})"
            )
        if linear.get("short_conv_kernel_size", 2) < 2:
            unsupported.append(
                "linear_attn_config.short_conv_kernel_size="
                f"{linear['short_conv_kernel_size']} (at least 2)"
            )
        if unsupported:
            raise ValueError(
                "This Kimi-Linear implementation does not support: "
                + "; ".join(unsupported)
                + "."
            )


def kda_state_layout(
    config: KimiLinearConfig, tp_size: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
    """Return the per-rank state shapes and dtypes of one KDA layer.

    The shapes come from the vLLM KDA calculator, so the orientation of the
    convolution window (``[K - 1, D]`` or ``[D, K - 1]``) is the one that vLLM
    budgets. The convolution window keeps the model dtype and the delta-rule
    state keeps float32.

    Example:
        >>> shapes, dtypes = kda_state_layout(config, 16)  # the pinned config
        >>> shapes
        ((3, 768), (2, 128, 128))
    """
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateShapeCalculator,
    )

    shapes = MambaStateShapeCalculator.kda_state_shape(
        tp_size,
        config.kda_num_heads,
        config.kda_head_dim,
        conv_kernel_size=config.kda_conv_size,
    )
    return tuple(tuple(s) for s in shapes), (config.torch_dtype, torch.float32)


def kda_recurrent_layer_spec(name: str, config: KimiLinearConfig, tp_size: int):
    """Return the ``RecurrentLayerSpec`` of one KDA layer at ``tp_size``.

    The model and the factory build their state declarations here, so the
    runner and the platform see one state page size. The backend type is the
    gated-delta-net type, which vLLM also uses for KDA.
    """
    from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum

    from vllm_neuron.model.kv_cache import RecurrentLayerSpec

    shapes, dtypes = kda_state_layout(config, tp_size)
    return RecurrentLayerSpec(
        name=name,
        state_shapes=shapes,
        state_dtypes=dtypes,
        state_names=KDA_STATE_NAMES,
        state_backend_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
