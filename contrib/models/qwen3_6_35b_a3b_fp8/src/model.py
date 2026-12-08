# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3.6-35B-A3B text model on the native Neuron backend.

<-- MODEL-SPECIFIC:
- 40 decoder layers. Each fourth layer is gated full attention. The other
  layers are Gated DeltaNet linear attention.
- Each layer has a sparse MoE block with a shared expert.
- The FP8 block-scale weights are dequantized to bf16 at load time.
- Text only. The vision tower and the MTP head are not loaded.

>>> PARALLELISM: TP with SP prefill, EP over the TP group for experts <<<
"""

import logging

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
)

from .attention import Qwen36GatedAttention
from .config import Qwen36MoeConfig
from .layers import OffsetRMSNorm, rope_cos_sin
from .linear_attention import Qwen36GatedDeltaNet
from .moe import Qwen36SparseMoe, local_expert_ids
from .weights import fp8_keys, has_block_fp8_weights

logger = logging.getLogger(__name__)

PREFIX = "model.language_model"
# Upper limit for the linear-attention state on one rank.
MAX_STATE_BYTES = 8 * 1024**3


class Qwen36DecoderLayer(nn.Module):
    def __init__(self, config: Qwen36MoeConfig, layer_idx: int, meta_layer: str):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        eps, dt = config.rms_norm_eps, config.torch_dtype
        self.dtype = dt
        self.input_layernorm = OffsetRMSNorm(config.hidden_size, eps, dt)
        self.post_attention_layernorm = OffsetRMSNorm(config.hidden_size, eps, dt)
        if self.layer_type == "full_attention":
            self.self_attn = Qwen36GatedAttention(config, layer_idx)
        else:
            self.linear_attn = Qwen36GatedDeltaNet(config, layer_idx, meta_layer)
        self.mlp = Qwen36SparseMoe(config)

    @property
    def mixer(self) -> nn.Module:
        if self.layer_type == "full_attention":
            return self.self_attn
        return self.linear_attn

    def forward(self, hidden_states, positions, cos_sin, attn_metadata, is_decode):
        # The residual stream is fp32. The mixer gets bf16 input. The MoE gets
        # fp32 input for the router. Both give an fp32 output. The TP
        # collectives then add the rank partials in fp32, and the residual add
        # does not round to bf16.
        residual = hidden_states
        hidden_states = self.input_layernorm(residual).to(self.dtype)
        hidden_states = self.mixer(
            hidden_states, positions, cos_sin, attn_metadata, is_decode
        )
        residual = residual + hidden_states
        # Keep the MoE input in fp32 for the router. The MoE block casts the
        # expert input to the model dtype.
        hidden_states = self.post_attention_layernorm(residual)
        hidden_states = self.mlp(hidden_states, is_decode)
        return residual + hidden_states


class Qwen36Model(nn.Module):
    def __init__(self, config: Qwen36MoeConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        full_layers = config.full_attention_layers
        if not full_layers:
            raise ValueError(
                "The config has no full-attention layer. This model needs one "
                "full-attention layer for the KV cache metadata."
            )
        self.meta_layer = f"layers.{full_layers[0]}.self_attn"
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            Qwen36DecoderLayer(config, i, self.meta_layer)
            for i in range(config.num_hidden_layers)
        )
        self.norm = OffsetRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def is_decode(self, attn_metadata) -> bool:
        meta = attn_metadata[self.meta_layer]
        return meta["max_query_len"] <= meta["decode_token_threshold"]

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        is_decode = self.is_decode(attn_metadata)
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=not is_decode, rank=rank
        ).float()
        cfg = self.config
        cos_sin = rope_cos_sin(
            positions, cfg.rotary_dim, cfg.rope_theta, cfg.torch_dtype, cfg.head_dim
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, cos_sin, attn_metadata, is_decode
            )
        hidden_states = self.norm(hidden_states).to(cfg.torch_dtype)
        if not is_decode and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


class Qwen36MoeForCausalLM(nn.Module):
    def __init__(self, config: Qwen36MoeConfig):
        super().__init__()
        self.config = config
        self.model = Qwen36Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        if config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size ({config.vocab_size}) is not divisible by TP "
                f"({self.world_size}). Use a TP degree that divides it."
            )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(Qwen36MoeConfig.from_configs(hf_config, neuron_config))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "Input embeddings are not supported. Send token ids. This "
                "model is text only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Speculative decoding is not supported. Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        t = input_ids.shape[0]
        is_decode = self.model.is_decode(attn_metadata)
        if not is_decode and (t <= self.world_size or t % self.world_size):
            raise ValueError(
                f"Prefill length {t} must be larger than TP ({self.world_size}) "
                "and divisible by it. Change the prefill buckets."
            )
        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden = torch.index_select(hidden, dim=0, index=sampling_positions)
        logits = self.lm_head(hidden)
        if self.on_device_sampling_config is None:
            return logits
        tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = None
        if self._gather_logits:
            gathered = self.tp_group.all_gather(logits, dim=1)
        return tokens, gathered

    # -- KV cache and linear-attention state ---------------------------------

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.model.layers):
            if layer.layer_type != "full_attention":
                continue
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.kv_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict) -> None:
        num_blocks = None
        device = None
        for i, layer in enumerate(self.model.layers):
            if layer.layer_type != "full_attention":
                continue
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for {name} is missing. Check the KV spec."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]
            num_blocks = kv_caches[name][0].shape[0]
            device = kv_caches[name][0].device
        self._allocate_linear_state(num_blocks, device)

    def linear_layers(self) -> list[Qwen36GatedDeltaNet]:
        return [
            layer.linear_attn
            for layer in self.model.layers
            if layer.layer_type == "linear_attention"
        ]

    def _allocate_linear_state(self, num_blocks: int, device) -> None:
        # Each KV block has one state row, plus one scratch row.
        per_row = linear_state_bytes_per_row(self.config, self.world_size)
        total = per_row * (num_blocks + 1)
        if total > MAX_STATE_BYTES:
            raise ValueError(
                f"The linear-attention state needs {total / 1024**3:.1f} GiB "
                f"for {num_blocks} KV blocks. The limit is "
                f"{MAX_STATE_BYTES / 1024**3:.0f} GiB. Set "
                "--num-gpu-blocks-override to a smaller value."
            )
        for m in self.linear_layers():
            m.allocate_state(num_blocks, device)
        logger.info(
            "Linear-attention state: tp_rank=%d blocks=%d bytes=%d",
            self.rank,
            num_blocks,
            total,
        )

    # -- Weight loading ------------------------------------------------------

    def set_checkpoint_format(self, fp8: bool) -> None:
        """Set the loaders of every layer for an FP8 or a BF16 checkpoint."""
        for module in self.modules():
            if module is not self and hasattr(module, "set_checkpoint_format"):
                module.set_checkpoint_format(fp8)

    def weight_mappings(self, fp8: bool) -> dict:
        """Return the parameter name -> checkpoint key(s) map for this rank."""
        return checkpoint_mappings(self.config, self.rank, self.world_size, fp8)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # Read the format from the checkpoint tensors, not from the config:
        # the serve command hides the FP8 quantization config from vLLM.
        fp8 = has_block_fp8_weights(checkpoint.get_tensor_names(), PREFIX)
        self.set_checkpoint_format(fp8)
        result = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.weight_mappings(fp8), device
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        logger.info(
            "Loaded weights: tp_rank=%d fp8=%s tensors=%d missing=%d",
            self.rank,
            fp8,
            len(result.state_dict),
            len(result.missing_keys),
        )


def linear_state_bytes_per_row(config: Qwen36MoeConfig, tp: int) -> int:
    """Return the linear-attention state bytes of one state row on one rank.

    A row holds the conv state (``kernel - 1`` inputs of the conv channels,
    in the model dtype) and the fp32 recurrent state of every linear layer.

    Example:
        >>> linear_state_bytes_per_row(Qwen36MoeConfig(), 16)
        4024320
    """
    kh = config.linear_num_key_heads // tp
    vh = config.linear_num_value_heads // tp
    dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
    conv_dim = 2 * kh * dk + vh * dv
    conv = conv_dim * (config.linear_conv_kernel_dim - 1) * config.torch_dtype.itemsize
    recurrent = vh * dk * dv * 4
    num_linear = config.layer_types.count("linear_attention")
    return num_linear * (conv + recurrent)


def checkpoint_mappings(config: Qwen36MoeConfig, rank: int, tp: int, fp8: bool) -> dict:
    """Return the parameter -> checkpoint key map of one TP rank.

    Example:
        >>> maps = checkpoint_mappings(cfg, 0, 16, True)  # doctest: +SKIP
        >>> maps["lm_head.weight"]
        'lm_head.weight'
    """
    local_ids = local_expert_ids(config.num_experts, tp, rank)
    maps = {
        "model.embed_tokens.weight": f"{PREFIX}.embed_tokens.weight",
        "model.norm.weight": f"{PREFIX}.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for i, layer_type in enumerate(config.layer_types):
        maps.update(layer_mappings(i, layer_type, local_ids, fp8))
    return maps


PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


def layer_mappings(i: int, layer_type: str, local_ids: list[int], fp8: bool) -> dict:
    """Return the parameter -> checkpoint key map of decoder layer ``i``."""
    src = f"{PREFIX}.layers.{i}"
    dst = f"model.layers.{i}"
    maps = {
        f"{dst}.input_layernorm.weight": f"{src}.input_layernorm.weight",
        f"{dst}.post_attention_layernorm.weight": (
            f"{src}.post_attention_layernorm.weight"
        ),
    }
    if layer_type == "full_attention":
        a, s = f"{dst}.self_attn", f"{src}.self_attn"
        q, k, v, o = (fp8_keys(f"{s}.{p}", fp8) for p in PROJ)
        # The fused kernel weight reads q_proj, k_proj and v_proj in this
        # order. The gate weight reads the gate half of q_proj again.
        maps[f"{a}.qkv_proj_weight"] = q + k + v
        maps[f"{a}.gate_proj_weight"] = q
        maps[f"{a}.o_proj_weight"] = o
        maps[f"{a}.q_norm.weight"] = f"{s}.q_norm.weight"
        maps[f"{a}.k_norm.weight"] = f"{s}.k_norm.weight"
    else:
        a, s = f"{dst}.linear_attn", f"{src}.linear_attn"
        # The fused input weight reads in_proj_qkv, in_proj_z, in_proj_b and
        # in_proj_a in this order. in_proj_b and in_proj_a are not FP8.
        maps[f"{a}.in_proj_weight"] = (
            fp8_keys(f"{s}.in_proj_qkv", fp8)
            + fp8_keys(f"{s}.in_proj_z", fp8)
            + [f"{s}.in_proj_b.weight", f"{s}.in_proj_a.weight"]
        )
        maps[f"{a}.out_proj_weight"] = fp8_keys(f"{s}.out_proj", fp8)
        maps[f"{a}.conv1d_weight"] = f"{s}.conv1d.weight"
        maps[f"{a}.A_log"] = f"{s}.A_log"
        maps[f"{a}.dt_bias"] = f"{s}.dt_bias"
        maps[f"{a}.norm_weight"] = f"{s}.norm.weight"
    maps.update(_moe_mappings(f"{dst}.mlp", f"{src}.mlp", local_ids, fp8))
    return maps


def _moe_mappings(dst: str, src: str, local_ids: list[int], fp8: bool):
    maps = {
        f"{dst}.router_weight": f"{src}.gate.weight",
        f"{dst}.shared_expert_gate_weight": f"{src}.shared_expert_gate.weight",
    }
    for proj in ("gate", "up", "down"):
        maps[f"{dst}.shared_{proj}_weight"] = fp8_keys(
            f"{src}.shared_expert.{proj}_proj", fp8
        )
    # The fused weight reads the gate and the up weight of each expert.
    gate_up, down = [], []
    for e in local_ids:
        expert = f"{src}.experts.{e}"
        gate_up += fp8_keys(f"{expert}.gate_proj", fp8)
        gate_up += fp8_keys(f"{expert}.up_proj", fp8)
        down += fp8_keys(f"{expert}.down_proj", fp8)
    maps[f"{dst}.experts_gate_up_weight"] = gate_up
    maps[f"{dst}.experts_down_weight"] = down
    return maps
