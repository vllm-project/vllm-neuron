# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 BF16 Implementation
===========================

Text-only MiMo-V2 decoder for the native Neuron backend.

The checkpoint stores FP8 block-quantized weights. The loader dequantizes
all linear weights to bf16 at load time, in the layouts that the NKI kernels
read. See ``weights.py``. The router weight, the sink logits and the lm_head
stay in fp32. The residual stream, the norms and the all-reduce use fp32.

The attention, the dense MLP, the router and the experts use the NKI kernels
through ``vllm_neuron.functional`` and ``router.py``. Each one has a torch
fallback for a shape that its gate refuses and for CPU mode. See
``layers.py`` for the paths.

Supported parallelism: TP over the ranks of one node, with complete experts
sharded over the TP group. No SP, no DP, no PP.
"""

import json
import logging
import os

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
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from . import mappings as M
from .config import MiMoV2Config
from .layers import MiMoV2DecoderLayer, MiMoV2RMSNorm, is_prefill_meta

logger = logging.getLogger(__name__)

INDEX_FILE = "model.safetensors.index.json"


def _engine_revision() -> str | None:
    """Return the checkpoint revision of the running engine, or None.

    The worker loads the weights inside the vLLM config context, so the
    ``--revision`` of ``vllm serve`` is ``model_config.revision`` there.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "revision", None)


def local_checkpoint_dir(model: str, cache_dir: str | None = None) -> str:
    """Return a local directory of the checkpoint.

    ``model`` is a directory or a Hugging Face model id. For a model id, the
    function returns the snapshot of the engine revision in the Hugging Face
    cache. It downloads the weight files and the index if they are not there.

    Example:
        >>> local_checkpoint_dir("/data/MiMo-V2.5")
        '/data/MiMo-V2.5'
    """
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model,
        revision=_engine_revision(),
        cache_dir=cache_dir,
        allow_patterns=["*.json", "model_pp*.safetensors"],
    )


def qkv_chunk_count(checkpoint_dir: str, default: int) -> int:
    """Return the row chunk count of the fused qkv weights of a checkpoint.

    The checkpoint saved each fused qkv weight in one row chunk for each rank
    of the tensor-parallel degree that wrote it. The weight index records
    that degree as ``metadata.tp_size``. The function returns ``default``
    when the index has no such entry.

    Example:
        >>> qkv_chunk_count("/data/MiMo-V2.5", 4)
        4
    """
    path = os.path.join(checkpoint_dir, INDEX_FILE)
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        metadata = json.load(f).get("metadata") or {}
    chunks = int(metadata.get("tp_size", default))
    if chunks < 1:
        raise ValueError(
            f"{path} gives tp_size {chunks}. The fused qkv weights need a chunk "
            "count of 1 or more."
        )
    return chunks


class MiMoV2Model(nn.Module):
    def __init__(self, config: MiMoV2Config):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList(
            MiMoV2DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = MiMoV2RMSNorm(
            config.hidden_size, config.layernorm_epsilon, config.torch_dtype
        )

    def forward(self, input_ids, positions, attn_metadata, rank=None):
        # No sequence parallelism: the embedding all-reduces the vocab shards.
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        hidden = hidden.float()
        for layer in self.layers:
            hidden = layer(hidden, positions, attn_metadata, rank)
        return self.norm(hidden)


class MiMoV2ForCausalLM(nn.Module):
    def __init__(self, config: MiMoV2Config):
        super().__init__()
        self.config = config
        self.model = MiMoV2Model(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or debug_logits
        # The lm_head shard is small. Keep it in fp32 to give fp32 logits.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=torch.float32,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "MiMo-V2 does not support inputs_embeds. Give input_ids only."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "MiMo-V2 does not support speculative decoding. "
                "Remove the speculative config."
            )
        positions = positions.to(torch.int32)
        hidden = self.model(input_ids, positions, attn_metadata, rank=rank)
        hidden = torch.index_select(hidden, 0, sampling_positions)
        logits = self.lm_head(hidden)
        if self.on_device_sampling_config is None:
            return logits
        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = None
        if self._gather_logits:
            gathered = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
        return sampled, gathered

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(MiMoV2Config.from_configs(hf_config, neuron_config))

    def is_prefill(self, attn_metadata: dict) -> bool:
        return is_prefill_meta(attn_metadata["layers.0.self_attn"])

    # -- KV cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        # Each head is padded to HEAD_PAD (256) columns, because one LayerSpec
        # has one head_size and the decode RoPE kernel needs a power of two.
        # The NKI attention kernels read a bf16 cache.
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.kv_per_rank,
                    head_size=attn.head_pad,
                    dtype=attn.dtype,
                    sliding_window_size=attn.window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {name} is not initialized. "
                    "Check the KV spec of the model."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # -- Weight loading -------------------------------------------------------

    def _map_layer(self, i: int, names: set[str], mappings: dict, chunks: int) -> None:
        layer = self.model.layers[i]
        parts = [("self_attn", M.attention_mappings(layer.self_attn, i, names, chunks))]
        if layer.is_moe:
            parts.append(("mlp", M.moe_mappings(layer.mlp, i, names, self.rank)))
        else:
            parts.append(("mlp", M.dense_mappings(layer.mlp, i, names)))
        for module, local in parts:
            for param, keys in local.items():
                mappings[f"model.layers.{i}.{module}.{param}"] = keys

    def _map_globals(self, mappings: dict) -> None:
        vocab_shard = self.config.vocab_size // self.world_size
        set_weight_loader(
            self.model.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.model.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=vocab_shard,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.config.tie_word_embeddings:
            mappings["lm_head.weight"] = "model.embed_tokens.weight"

    def build_mappings(self, names: set[str], qkv_chunks: int | None = None) -> dict:
        """Map each parameter to its checkpoint keys and attach the loaders.

        ``qkv_chunks`` is the row chunk count of the fused qkv weights (see
        :func:`qkv_chunk_count`). None means ``num_key_value_heads``.
        """
        if qkv_chunks is None:
            qkv_chunks = self.config.num_key_value_heads
        mappings: dict = {}
        for i in range(len(self.model.layers)):
            self._map_layer(i, names, mappings, qkv_chunks)
        self._map_globals(mappings)
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint_dir = local_checkpoint_dir(checkpoint_path, cache_dir)
        chunks = qkv_chunk_count(checkpoint_dir, self.config.num_key_value_heads)
        checkpoint = SafetensorsCheckpoint(checkpoint_dir, cache_dir)
        mappings = self.build_mappings(checkpoint.get_tensor_names(), chunks)
        moe = [layer for layer in self.model.layers if layer.is_moe]
        num_local = moe[0].mlp.num_local if moe else 0
        logger.info(
            "MiMo-V2 rank %d/%d loads %d layers with %d local experts per MoE "
            "layer and %d fused qkv chunks.",
            self.rank,
            self.world_size,
            len(self.model.layers),
            num_local,
            chunks,
        )
        state = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict
        dtypes = {n: p.dtype for n, p in self.named_parameters()}
        for name, tensor in state.items():
            if tensor.dtype != dtypes[name]:
                state[name] = tensor.to(dtypes[name])
        self.load_state_dict(state, strict=False, assign=True)
