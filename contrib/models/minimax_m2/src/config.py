# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M2 config
=================

<-- MODEL-SPECIFIC: MiniMax-M2 / MiniMax-M2.5 text decoder.
62 layers, 48 Q heads / 8 KV heads, head_dim 128, hidden 3072.
Each layer has an MoE block with 256 experts and top-8 sigmoid routing.

Differences from a Llama-style decoder:
  - QK norm is an RMSNorm over the full Q width (48 x 128) and over the
    full K width (8 x 128). It is not a per-head norm.
  - Partial RoPE on the first ``rotary_dim`` (64) channels of each head.
  - Sigmoid router with a score correction bias and top-k renormalization.

The tensor-parallel layout pads the Q heads of each KV group to 8 slots.
Slot ``j < q_heads_per_kv_group`` holds a real head. A higher slot holds a
zero head that adds nothing to the output. MiniMax-M2.5 has 6 Q heads in each
of its 8 KV groups, so the layout has 64 padded slots, and TP 8, 16, 32 and 64
each give a whole number of slots and one KV head on each rank.

Padded head count and vLLM
--------------------------
vLLM checks that the attention head count divides by the tensor-parallel
size, and 48 does not divide by 32 or 64. To serve at those sizes, pass the
padded slot count as the head count and the real head count in a second key::

    --hf-overrides '{"num_attention_heads": 64, "unpadded_num_attention_heads": 48}'

:meth:`MiniMaxM2Config.from_configs` reads ``unpadded_num_attention_heads`` as
the real head count, and checks that ``num_attention_heads`` then equals the
padded slot count.
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

#: Number of padded Q head slots for each KV group.
SLOTS_PER_KV_GROUP = 8
#: The HF config key that holds the real Q head count when
#: ``num_attention_heads`` is overridden with the padded slot count.
UNPADDED_HEADS_KEY = "unpadded_num_attention_heads"


@dataclass
class MiniMaxM2Config:
    # <-- MODEL-SPECIFIC: MiniMax-M2.5 architecture parameters
    vocab_size: int = 200064
    hidden_size: int = 3072
    intermediate_size: int = 1536
    num_hidden_layers: int = 62
    #: The real Q head count of the checkpoint (not the padded slot count).
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    rotary_dim: int = 64
    num_local_experts: int = 256
    num_experts_per_tok: int = 8
    max_position_embeddings: int = 196608
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.q_heads_per_kv_group > SLOTS_PER_KV_GROUP:
            raise ValueError(
                f"Each KV group has {self.q_heads_per_kv_group} Q heads. The "
                f"padded layout holds a maximum of {SLOTS_PER_KV_GROUP}."
            )

    @property
    def q_heads_per_kv_group(self) -> int:
        """Return the number of real Q heads in each KV group."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def num_padded_heads(self) -> int:
        """Return the number of padded Q head slots (real and zero)."""
        return self.num_key_value_heads * SLOTS_PER_KV_GROUP

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig | dict | str, neuron_config=None
    ) -> "MiniMaxM2Config":
        """Make a MiniMaxM2Config from a HF config.

        The checkpoint ``config.json`` gives the RoPE width as ``rotary_dim``.
        The transformers config can give it as ``partial_rotary_factor``. This
        function accepts both forms. It also accepts the padded head count
        override described in the module docstring.

        Example::

            >>> cfg = MiniMaxM2Config.from_configs({"rotary_dim": 64})
            >>> cfg.rotary_dim
            64
            >>> cfg = MiniMaxM2Config.from_configs(
            ...     {"num_attention_heads": 64, "unpadded_num_attention_heads": 48}
            ... )
            >>> cfg.num_attention_heads, cfg.num_padded_heads
            (48, 64)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            dtype = getattr(hf_config, "torch_dtype", None)
            if dtype is not None:
                config_dict["torch_dtype"] = dtype
        else:
            config_dict = dict(hf_config)

        rope = config_dict.get("rope_parameters")
        config_dict = hoist_rope_parameters(config_dict)
        config_dict["rotary_dim"] = _resolve_rotary_dim(config_dict, rope)
        _apply_unpadded_heads(config_dict)

        names = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in config_dict.items() if k in names}
        if kwargs.get("torch_dtype") is None:
            kwargs.pop("torch_dtype", None)
        elif isinstance(kwargs["torch_dtype"], str):
            kwargs["torch_dtype"] = getattr(torch, kwargs["torch_dtype"])
        if neuron_config is not None:
            kwargs["neuron_config"] = neuron_config
        return cls(**kwargs)


def _apply_unpadded_heads(config_dict: dict) -> None:
    """Replace a padded ``num_attention_heads`` with the real head count.

    Raises:
        ValueError: ``unpadded_num_attention_heads`` is set, and
            ``num_attention_heads`` is not the padded slot count for it.
    """
    real = config_dict.get(UNPADDED_HEADS_KEY)
    if real is None:
        return
    kv_heads = config_dict.get("num_key_value_heads", 8)
    padded = kv_heads * SLOTS_PER_KV_GROUP
    declared = config_dict.get("num_attention_heads", padded)
    if declared not in (padded, real):
        raise ValueError(
            f"{UNPADDED_HEADS_KEY}={real} is set, so num_attention_heads must be "
            f"the padded slot count {padded} ({kv_heads} KV heads x "
            f"{SLOTS_PER_KV_GROUP} slots), not {declared}."
        )
    config_dict["num_attention_heads"] = int(real)


def _resolve_rotary_dim(config_dict: dict, rope: dict | None) -> int:
    """Return the rotary width from ``rotary_dim`` or the partial factor."""
    head_dim = config_dict.get("head_dim") or 128
    if config_dict.get("rotary_dim"):
        return int(config_dict["rotary_dim"])
    factor = config_dict.get("partial_rotary_factor")
    if factor is None and isinstance(rope, dict):
        factor = rope.get("partial_rotary_factor")
    if factor is None:
        return 64
    return int(head_dim * factor)


def supported_tp_sizes(config: MiniMaxM2Config) -> tuple[int, ...]:
    """Return the tensor-parallel sizes that the padded layout supports.

    A size must be a multiple of the KV head count (one KV head on each rank)
    and must divide the padded slot count, the expert count and the
    vocabulary size.

    Example::

        >>> supported_tp_sizes(MiniMaxM2Config())
        (8, 16, 32, 64)
    """
    return tuple(
        tp
        for tp in range(1, config.num_padded_heads + 1)
        if tp % config.num_key_value_heads == 0
        and config.num_padded_heads % tp == 0
        and config.num_local_experts % tp == 0
        and config.vocab_size % tp == 0
    )


def validate_tp_size(config: MiniMaxM2Config, tp_size: int) -> None:
    """Make sure that the padded head layout supports ``tp_size``.

    Example::

        >>> validate_tp_size(MiniMaxM2Config(), 64)
    """
    supported = supported_tp_sizes(config)
    if tp_size not in supported:
        raise ValueError(
            f"Tensor-parallel size {tp_size} is not supported for MiniMax-M2 "
            f"with {config.num_key_value_heads} KV heads, "
            f"{config.num_local_experts} experts and a vocabulary of "
            f"{config.vocab_size}. Use one of {supported}."
        )


def padded_heads_per_rank(config: MiniMaxM2Config, tp_size: int) -> int:
    """Return the number of padded Q head slots on each rank.

    Example::

        >>> padded_heads_per_rank(MiniMaxM2Config(), 64)
        1
    """
    return config.num_padded_heads // tp_size


def rank_head_map(config: MiniMaxM2Config, tp_size: int, rank: int) -> list[int | None]:
    """Return the real Q head index for each padded slot on ``rank``.

    A ``None`` entry is a zero (padded) head.

    Example::

        >>> rank_head_map(MiniMaxM2Config(), 64, 7)
        [None]
        >>> rank_head_map(MiniMaxM2Config(), 64, 9)
        [7]
    """
    per_rank = padded_heads_per_rank(config, tp_size)
    heads: list[int | None] = []
    for slot in range(rank * per_rank, (rank + 1) * per_rank):
        group, j = divmod(slot, SLOTS_PER_KV_GROUP)
        if j < config.q_heads_per_kv_group:
            heads.append(group * config.q_heads_per_kv_group + j)
        else:
            heads.append(None)
    return heads


def rank_kv_head(config: MiniMaxM2Config, tp_size: int, rank: int) -> int:
    """Return the KV head index that ``rank`` holds.

    Example::

        >>> rank_kv_head(MiniMaxM2Config(), 64, 17)
        2
    """
    per_rank = padded_heads_per_rank(config, tp_size)
    return (rank * per_rank) // SLOTS_PER_KV_GROUP


def rank_experts(config: MiniMaxM2Config, tp_size: int, rank: int) -> list[int]:
    """Return the global expert indices that ``rank`` holds.

    Example::

        >>> rank_experts(MiniMaxM2Config(), 64, 1)
        [4, 5, 6, 7]
    """
    per_rank = config.num_local_experts // tp_size
    return list(range(rank * per_rank, (rank + 1) * per_rank))
