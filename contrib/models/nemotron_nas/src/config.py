# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Nemotron-NAS (DeciLM) Config
============================

<-- MODEL-SPECIFIC: All fields in this config are Nemotron-NAS-specific.

Nemotron-NAS is a Llama-3 derivative that a neural architecture search made
heterogeneous. Each decoder layer has its own ``block_configs`` entry:

- ``attention.no_op``: the layer has no attention sub-block and no KV cache.
- ``attention.n_heads_in_group``: the GQA group size. The layer has
  ``num_attention_heads // n_heads_in_group`` KV heads.
- ``ffn.ffn_mult``: the MLP width multiplier. The intermediate size is
  ``_find_multiple(int(2 * ffn_mult * hidden_size / 3), 256)``.

The top-level ``num_key_value_heads`` and ``intermediate_size`` are ``None`` in
the checkpoint. This config derives the per-layer values from ``block_configs``.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# RoPE types that ``NemotronNasRotaryEmbedding`` implements. The checkpoint
# uses "llama3".
SUPPORTED_ROPE_TYPES = ("default", "llama3")


def _find_multiple(n: int, k: int) -> int:
    """Return the smallest multiple of ``k`` that is not less than ``n``.

    Example:
        >>> _find_multiple(5461, 256)
        5632
    """
    if n % k == 0:
        return n
    return n + k - (n % k)


def ffn_mult_to_intermediate_size(ffn_mult: float, hidden_size: int) -> int:
    """Convert a DeciLM ``ffn_mult`` to the MLP intermediate size.

    This is the same formula as ``_ffn_mult_to_intermediate_size`` in the
    checkpoint's ``modeling_decilm.py``.

    Args:
        ffn_mult: The FFN width multiplier of one block.
        hidden_size: The model hidden size.

    Returns:
        The intermediate size, rounded up to a multiple of 256.

    Example:
        >>> ffn_mult_to_intermediate_size(5.25, 8192)
        28672
    """
    return _find_multiple(int(2 * ffn_mult * hidden_size / 3), 256)


def _sub_block_to_dict(sub_block: Any) -> dict:
    """Return one ``attention`` or ``ffn`` sub-block config as a dict."""
    if sub_block is None:
        return {}
    if isinstance(sub_block, dict):
        return dict(sub_block)
    if dataclasses.is_dataclass(sub_block):
        return dataclasses.asdict(sub_block)
    return dict(vars(sub_block))


def normalize_block_configs(block_configs: list | None) -> list[dict]:
    """Return ``block_configs`` as a list of plain dicts.

    The checkpoint's ``DeciLMConfig`` holds ``BlockConfig`` dataclasses, and
    its ``to_dict`` gives plain dicts. This function accepts both forms.

    Args:
        block_configs: The per-layer block configs from the HF config.

    Returns:
        A list of ``{"attention": {...}, "ffn": {...}}`` dicts.

    Example:
        >>> normalize_block_configs(
        ...     [{"attention": {"no_op": True}, "ffn": {"ffn_mult": 1.0}}]
        ... )[0]["attention"]["no_op"]
        True
    """
    if block_configs is None:
        return []
    out = []
    for block in block_configs:
        if isinstance(block, dict):
            attention = block.get("attention")
            ffn = block.get("ffn")
        else:
            attention = getattr(block, "attention", None)
            ffn = getattr(block, "ffn", None)
        out.append(
            {"attention": _sub_block_to_dict(attention), "ffn": _sub_block_to_dict(ffn)}
        )
    return out


def hf_config_to_dict(hf_config: Any) -> dict:
    """Return the HF config as a dict with plain-dict ``block_configs``.

    Args:
        hf_config: A path to ``config.json``, a ``PretrainedConfig``, or a dict.

    Returns:
        The config dict. ``torch_dtype`` is set from ``dtype`` when only the
        transformers 5 key is present.

    Example:
        >>> hf_config_to_dict({"hidden_size": 8192})["hidden_size"]
        8192
    """
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            config_dict = json.load(f)
    elif isinstance(hf_config, PretrainedConfig):
        config_dict = hf_config.to_dict()
        if getattr(hf_config, "block_configs", None) is not None:
            config_dict["block_configs"] = hf_config.block_configs
    else:
        config_dict = dict(hf_config)
    # transformers 5 writes "dtype". The checkpoint config writes "torch_dtype".
    if config_dict.get("torch_dtype") is None and config_dict.get("dtype") is not None:
        config_dict["torch_dtype"] = config_dict["dtype"]
    if config_dict.get("block_configs") is not None:
        config_dict["block_configs"] = normalize_block_configs(
            config_dict["block_configs"]
        )
    return config_dict


def rope_parameters_from_dict(config_dict: dict) -> dict:
    """Return the RoPE settings of an HF config dict as one flat dict.

    The checkpoint's ``config.json`` has the pre-v5 layout (``rope_theta`` and
    ``rope_scaling``). transformers 5 keeps the same settings under
    ``rope_parameters``. ``hoist_rope_parameters`` gives the pre-v5 layout for
    both, and this function folds it into ``rope_parameters``.

    Args:
        config_dict: The HF config dict.

    Returns:
        A dict with ``rope_type``, ``rope_theta`` and the scaling fields.

    Example:
        >>> rope_parameters_from_dict({"rope_theta": 500000.0})
        {'rope_theta': 500000.0, 'rope_type': 'default'}
    """
    config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
    rope_parameters = dict(config_dict.get("rope_scaling") or {})
    if "type" in rope_parameters and "rope_type" not in rope_parameters:
        rope_parameters["rope_type"] = rope_parameters.pop("type")
    rope_parameters.pop("type", None)
    rope_parameters["rope_theta"] = float(config_dict.get("rope_theta", 500000.0))
    rope_parameters.setdefault("rope_type", "default")
    return rope_parameters


@dataclass
class NemotronNasConfig:
    # <-- MODEL-SPECIFIC: Architecture parameters (Llama-3.3-Nemotron-Super-49B)
    vocab_size: int = 128256
    hidden_size: int = 8192
    num_hidden_layers: int = 80
    num_attention_heads: int = 64
    head_dim: int | None = None
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_parameters: dict = field(
        default_factory=lambda: {"rope_type": "default", "rope_theta": 500000.0}
    )
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # <-- MODEL-SPECIFIC: Per-layer heterogeneous blocks (plain dicts)
    block_configs: list[dict] = field(default_factory=list)

    # Derived per-layer values. __post_init__ fills them from block_configs.
    attention_no_op: list[bool] = field(default_factory=list)
    num_key_value_heads_per_layer: list[int | None] = field(default_factory=list)
    intermediate_size_per_layer: list[int] = field(default_factory=list)

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        self.block_configs = normalize_block_configs(self.block_configs)
        if len(self.block_configs) != self.num_hidden_layers:
            raise ValueError(
                f"block_configs has {len(self.block_configs)} entries, but "
                f"num_hidden_layers is {self.num_hidden_layers}. Use a "
                "Nemotron-NAS config that has one block config for each layer."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. "
                "Nemotron-NAS on Neuron supports only 'silu'."
            )
        if self.attention_bias or self.mlp_bias:
            raise ValueError(
                "attention_bias and mlp_bias are not supported. "
                "Use a Nemotron-NAS checkpoint that has no projection bias."
            )

        self.attention_no_op = []
        self.num_key_value_heads_per_layer = []
        self.intermediate_size_per_layer = []
        for layer_idx, block in enumerate(self.block_configs):
            attention = block["attention"]
            ffn = block["ffn"]
            self._validate_block(layer_idx, attention, ffn)

            no_op = bool(attention.get("no_op", False))
            self.attention_no_op.append(no_op)
            if no_op:
                self.num_key_value_heads_per_layer.append(None)
            else:
                self.num_key_value_heads_per_layer.append(
                    self.num_attention_heads // attention["n_heads_in_group"]
                )
            self.intermediate_size_per_layer.append(
                ffn_mult_to_intermediate_size(ffn["ffn_mult"], self.hidden_size)
            )

        if all(self.attention_no_op):
            raise ValueError(
                "All layers have a no-op attention block. "
                "Use a config that has a minimum of one attention layer."
            )

    def _validate_block(self, layer_idx: int, attention: dict, ffn: dict) -> None:
        """Reject block features that this implementation does not have."""
        unsupported = []
        if attention.get("replace_with_linear"):
            unsupported.append("attention.replace_with_linear")
        if attention.get("window_length") is not None:
            unsupported.append("attention.window_length")
        if attention.get("num_sink_tokens") is not None:
            unsupported.append("attention.num_sink_tokens")
        if attention.get("unshifted_sink"):
            unsupported.append("attention.unshifted_sink")
        if attention.get("sparsify") is not None:
            unsupported.append("attention.sparsify")
        if ffn.get("no_op"):
            unsupported.append("ffn.no_op")
        if ffn.get("replace_with_linear"):
            unsupported.append("ffn.replace_with_linear")
        if ffn.get("sparsify") is not None:
            unsupported.append("ffn.sparsify")
        if unsupported:
            raise ValueError(
                f"Layer {layer_idx} uses {', '.join(unsupported)}. Nemotron-NAS "
                "on Neuron supports only full attention, no-op attention and "
                "dense FFN blocks."
            )
        if not attention.get("no_op", False):
            n_heads_in_group = attention.get("n_heads_in_group")
            if not n_heads_in_group or self.num_attention_heads % n_heads_in_group != 0:
                raise ValueError(
                    f"Layer {layer_idx} has n_heads_in_group={n_heads_in_group}. "
                    f"It must divide num_attention_heads "
                    f"({self.num_attention_heads})."
                )
        if ffn.get("ffn_mult") is None:
            raise ValueError(
                f"Layer {layer_idx} has no ffn.ffn_mult. "
                "Use a config that gives ffn_mult for each dense FFN block."
            )

    @property
    def rope_type(self) -> str:
        """Return the RoPE type, for example ``"llama3"``."""
        return self.rope_parameters.get("rope_type", "default")

    @property
    def attention_layer_indices(self) -> list[int]:
        """Return the indices of the layers that have an attention block."""
        return [i for i, no_op in enumerate(self.attention_no_op) if not no_op]

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        config_dict = hf_config_to_dict(hf_config)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        derived = {
            "attention_no_op",
            "num_key_value_heads_per_layer",
            "intermediate_size_per_layer",
            "rope_parameters",
        }
        filtered_dict = {
            k: v
            for k, v in config_dict.items()
            if k in field_names and k not in derived
        }
        filtered_dict["rope_parameters"] = rope_parameters_from_dict(config_dict)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
