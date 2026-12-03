# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiMo-V2 (``MiMoV2ForCausalLM``) text decoder for the Neuron native backend.

Supported parallelism: TP on one node. The MoE experts shard over the same TP
group (see ``moe.py``). The model does not use sequence parallelism. Each rank
holds the full hidden state of every token, and each block ends with one
all-reduce.

The model computes in bf16, in the order of the remote code of the checkpoint
(``modeling_mimo_v2.py``): the residual stream, the norm outputs, the
projections, the all-reduces and the logits are bf16. As in the remote code,
the RMSNorm statistics and the router logits use fp32. The router correction
bias is fp32, and the shared NF attention ops compute the softmax in fp32.

The checkpoint stores FP8 block-scaled and MXFP4 weights. The loader converts
them to bf16 at load time (see ``weights.py``). The vision tower, the audio
encoder and the multi-token-prediction modules of the checkpoint are not
loaded.
"""

import logging
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler

from .attention import MiMoV2Attention, padded_head_dim, rope_tables
from .config import MiMoV2Config
from .loader import build_rank_state_dict
from .moe import MiMoV2MLP, MiMoV2MoE
from .weights import local_checkpoint_dir

logger = logging.getLogger(__name__)


def _tp_state():
    """Return ``(group, size, rank)``. Give ``(None, 1, 0)`` without vLLM TP."""
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return None, 1, 0
    group = ps.get_tp_group()
    return group, group.world_size, group.rank_in_group


def spmd_rank(group, rank: int, device: torch.device) -> torch.Tensor:
    """Return the TP rank as a tensor, so that all ranks trace one graph.

    The function uses the ``rank_in_group_tensor`` of the group if it exists.
    Otherwise it makes a constant tensor. A constant gives a graph for each
    rank.

    Example:
        >>> spmd_rank(None, 0, torch.device("cpu"))
        tensor(0, dtype=torch.int32)
    """
    tensor = getattr(group, "rank_in_group_tensor", None)
    if tensor is not None:
        return tensor.to(device=device, dtype=torch.int32).reshape(())
    return torch.tensor(rank, dtype=torch.int32, device=device)


def _engine_revision() -> str | None:
    """Return the checkpoint revision of the running engine, or None.

    The worker loads the weights inside the vLLM config context, so the
    ``--revision`` of ``vllm serve`` is ``model_config.revision`` there.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "revision", None)


class MiMoV2RMSNorm(nn.Module):
    """RMSNorm of the remote code of the checkpoint.

    The statistics use fp32. The normalized value is rounded to the input
    dtype and multiplied by the weight.

    Example:
        >>> MiMoV2RMSNorm(4096, 1e-5, torch.bfloat16)(x).dtype
        torch.bfloat16
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype), requires_grad=False
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


class MiMoV2DecoderLayer(nn.Module):
    """One pre-norm decoder layer: attention, then MLP or MoE.

    Example:
        >>> layer = MiMoV2DecoderLayer(cfg, 1, tp_size=64, tp_group=group)
    """

    def __init__(self, config: MiMoV2Config, layer_idx: int, tp_size, tp_group):
        super().__init__()
        dt, eps = config.torch_dtype, config.rms_norm_eps
        self.is_sliding = config.is_sliding(layer_idx)
        self.is_sparse = config.is_sparse(layer_idx)
        self.input_layernorm = MiMoV2RMSNorm(config.hidden_size, eps, dt)
        self.post_attention_layernorm = MiMoV2RMSNorm(config.hidden_size, eps, dt)
        self.self_attn = MiMoV2Attention(config, layer_idx, tp_size, tp_group)
        mlp_cls = MiMoV2MoE if self.is_sparse else MiMoV2MLP
        self.mlp = mlp_cls(config, tp_size, tp_group, layer_idx=layer_idx)

    def forward(self, x, positions, rope, attn_metadata, is_prefill, rank):
        h = self.input_layernorm(x)
        attn = self.self_attn(h, positions, rope, attn_metadata, is_prefill)
        x = x + attn.to(x.dtype)
        h = self.post_attention_layernorm(x)
        mlp = self.mlp(h, rank=rank, positions=positions, is_prefill=is_prefill)
        return x + mlp.to(x.dtype)


class MiMoV2Model(nn.Module):
    """The decoder stack with a vocabulary-sharded embedding.

    Example:
        >>> model = MiMoV2Model(cfg, tp_size=64, tp_group=group)
    """

    def __init__(self, config: MiMoV2Config, tp_size: int = 1, tp_group=None):
        super().__init__()
        self.config = config
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.vocab_per_rank = config.vocab_size // tp_size
        self.experts_per_rank = config.n_routed_experts // tp_size
        self.slot_dim = padded_head_dim(config.head_dim)
        embed_shape = (self.vocab_per_rank, config.hidden_size)
        self.embed_weight = nn.Parameter(
            torch.empty(embed_shape, dtype=config.torch_dtype), requires_grad=False
        )
        self.layers = nn.ModuleList(
            MiMoV2DecoderLayer(config, i, tp_size, tp_group)
            for i in range(config.num_hidden_layers)
        )
        self.norm = MiMoV2RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def embed(self, input_ids: torch.Tensor, rank: torch.Tensor | None):
        """Look up the local vocabulary slice and add the slices of all ranks.

        Each token id is in the slice of one rank, so the sum is exact.

        Example:
            >>> model.embed(torch.tensor([1, 2]), torch.tensor(0)).shape
            torch.Size([2, 4096])
        """
        if self.tp_size == 1:
            return F.embedding(input_ids, self.embed_weight)
        start = rank.to(input_ids.dtype) * self.vocab_per_rank
        local = input_ids - start
        valid = (local >= 0) & (local < self.vocab_per_rank)
        local = torch.where(valid, local, 0)
        out = F.embedding(local, self.embed_weight)
        out = torch.where(valid[:, None], out, 0)
        return self.tp_group.all_reduce(out)

    def forward(self, input_ids, positions, attn_metadata, is_prefill, rank=None):
        x = self.embed(input_ids, rank)
        cfg = self.config
        dt = cfg.torch_dtype
        full = rope_tables(positions, cfg.rotary_dim, cfg.rope_theta, self.slot_dim, dt)
        swa = rope_tables(
            positions, cfg.rotary_dim, cfg.swa_rope_theta, self.slot_dim, dt
        )
        for layer in self.layers:
            rope = swa if layer.is_sliding else full
            x = layer(x, positions, rope, attn_metadata, is_prefill, rank)
        return self.norm(x)


class MiMoV2ForCausalLM(nn.Module):
    """MiMo-V2 text decoder with a vocabulary-sharded LM head.

    Example:
        >>> model = MiMoV2ForCausalLM.from_configs(hf_config, neuron_config)
        >>> model.load_weights("/path/to/MiMo-V2.6-Flash-RL", "neuron:0", None)
    """

    def __init__(self, config: MiMoV2Config, tp_state=None):
        super().__init__()
        self.config = config
        group, size, rank = tp_state if tp_state is not None else _tp_state()
        self.tp_group, self.world_size, self.rank = group, size, rank
        self.model = MiMoV2Model(config, size, group)
        self.lm_head_weight = nn.Parameter(
            torch.empty(
                config.vocab_size // size, config.hidden_size, dtype=config.torch_dtype
            ),
            requires_grad=False,
        )
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=group.device_group if group is not None else None,
            )

    def _gather_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        if self.tp_group is None or self.world_size == 1:
            return logits
        return self.tp_group.all_gather(logits, dim=-1)

    @staticmethod
    def is_prefill_step(attn_metadata: dict) -> bool:
        """Return True if the step is a prefill step.

        Example:
            >>> MiMoV2ForCausalLM.is_prefill_step(attn_metadata)
            True
        """
        meta = attn_metadata["layers.0.self_attn"]
        return meta["max_query_len"] > meta["decode_token_threshold"]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ):
        if inputs_embeds is not None:
            raise ValueError("MiMo-V2 does not support inputs_embeds. Pass input_ids.")
        if spec_decode_metadata is not None:
            raise ValueError(
                "MiMo-V2 does not support speculative decoding. "
                "Remove the speculative config."
            )
        if rank is None:
            rank = spmd_rank(self.tp_group, self.rank, input_ids.device)
        positions = positions.to(torch.int32)
        is_prefill = self.is_prefill_step(attn_metadata)
        hidden = self.model(input_ids, positions, attn_metadata, is_prefill, rank)
        if sampling_positions is not None:
            hidden = torch.index_select(hidden, 0, sampling_positions)
        logits = F.linear(hidden, self.lm_head_weight)

        if self.on_device_sampling_config is None:
            return self._gather_vocab(logits)
        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = self._gather_vocab(logits) if self._gather_logits else None
        return sampled, gathered

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "MiMoV2ForCausalLM":
        """Build the model from the HF config and the Neuron config.

        Example:
            >>> MiMoV2ForCausalLM.from_configs(hf_config, neuron_config)
        """
        return cls(MiMoV2Config.from_configs(hf_config, neuron_config))

    def get_kv_spec(self) -> KVSpec:
        """Return one full-length KV cache spec for each layer.

        The sliding layers also use a full-length cache, and the attention
        applies the window as a mask. The K and V caches use the slot width of
        a head (256), because the decode kernel needs it (see
        ``attention.py``).

        Example:
            >>> len(model.get_kv_spec().layers)
            48
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=attn.kv_per_rank,
                    head_size=attn.padded_head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K and V cache tensors of each layer.

        Example:
            >>> model.bind_kv_cache({"layers.0.self_attn": [k, v], ...})
        """
        for i, layer in enumerate(self.model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise RuntimeError(
                    f"The KV cache for layer {name} is not set. "
                    "Allocate the KV cache before the forward pass."
                )
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and convert the weights of this TP rank from the checkpoint.

        ``checkpoint_path`` is the ``model`` argument of the engine: a local
        directory, or a Hugging Face Hub id. A Hub id loads from the snapshot
        of the engine's ``revision`` (``--revision``) in the Hugging Face
        cache (see ``weights.local_checkpoint_dir``).

        Example:
            >>> model.load_weights("/path/to/MiMo-V2.6-Flash-RL", "cpu", None)
        """
        if not os.path.isdir(checkpoint_path):
            checkpoint_path = local_checkpoint_dir(
                checkpoint_path, _engine_revision(), cache_dir
            )
        sd = build_rank_state_dict(self, checkpoint_path, self.rank, device)
        self.load_state_dict(sd, strict=False, assign=True)
