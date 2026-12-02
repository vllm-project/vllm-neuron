# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the LFM2-MoE unit tests.

Load this module with ``_local_src.load_test_utils()``. It holds the published
``config.json`` of the checkpoint, the device geometry (TP 16 with EP 16), a
stand-in for the vLLM TP and EP groups, a meta-device model builder, an
independent float64 reference of the ShortConv core, and one decode step of an
attention layer with its float64 reference.
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch


def _load_local_src():
    name = "contrib_lfm2_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

#: Module name of ``src/model.py``, for ``mock.patch`` targets.
SRC_MODEL = f"{_local_src.SRC_PACKAGE}.model"

ARCHITECTURE = "Lfm2MoeForCausalLM"
HF_MODEL_ID = "LiquidAI/LFM2-8B-A1B"
HF_REVISION = "7ed1404fdf502a5446c1b67d4fe1533158d6f2ad"

#: The device geometry of the README and the integration test: one
#: trn2.48xlarge, TP 16 with EP 16.
DEVICE_TP = 16

#: ``config.json`` of the checkpoint at :data:`HF_REVISION`.
LFM2_MOE_CONFIG: dict = {
    "architectures": ["Lfm2MoeForCausalLM"],
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "dtype": "bfloat16",
    "eos_token_id": 7,
    "hidden_size": 2048,
    "intermediate_size": 7168,
    "layer_types": [
        "full_attention" if i in (2, 6, 10, 14, 18, 21) else "conv" for i in range(24)
    ],
    "max_position_embeddings": 128000,
    "model_type": "lfm2_moe",
    "moe_intermediate_size": 1792,
    "norm_eps": 1e-05,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_dense_layers": 2,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "routed_scaling_factor": 1.0,
    "transformers_version": "4.57.0.dev0",
    "use_cache": True,
    "use_expert_bias": True,
    "vocab_size": 65536,
}

#: Tensor and parameter counts of the checkpoint at :data:`HF_REVISION`, from
#: its safetensors metadata on the Hugging Face Hub: 8,339,929,856 BF16
#: parameters and 704 FP32 parameters (the 22 ``expert_bias`` tensors of 32
#: experts). The checkpoint has no ``lm_head.weight`` (tied embeddings).
NUM_CHECKPOINT_TENSORS = 2302
NUM_BF16_PARAMETERS = 8_339_929_856
NUM_FP32_PARAMETERS = 704


def expected_checkpoint_shapes() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return ``name -> (shape, dtype)`` of each checkpoint tensor.

    Built from the HF module names and shapes of ``Lfm2MoeForCausalLM``.
    """
    cfg = LFM2_MOE_CONFIG
    h = cfg["hidden_size"]
    d = h // cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"] * d
    k = cfg["conv_L_cache"]
    bf16 = torch.bfloat16
    shapes = {
        "model.embed_tokens.weight": ((cfg["vocab_size"], h), bf16),
        "model.embedding_norm.weight": ((h,), bf16),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        shapes[f"{p}.operator_norm.weight"] = ((h,), bf16)
        shapes[f"{p}.ffn_norm.weight"] = ((h,), bf16)
        if kind == "full_attention":
            a = f"{p}.self_attn"
            shapes[f"{a}.q_proj.weight"] = ((h, h), bf16)
            shapes[f"{a}.k_proj.weight"] = ((kv, h), bf16)
            shapes[f"{a}.v_proj.weight"] = ((kv, h), bf16)
            shapes[f"{a}.out_proj.weight"] = ((h, h), bf16)
            shapes[f"{a}.q_layernorm.weight"] = ((d,), bf16)
            shapes[f"{a}.k_layernorm.weight"] = ((d,), bf16)
        else:
            shapes[f"{p}.conv.in_proj.weight"] = ((3 * h, h), bf16)
            shapes[f"{p}.conv.conv.weight"] = ((h, 1, k), bf16)
            shapes[f"{p}.conv.out_proj.weight"] = ((h, h), bf16)
        ff = f"{p}.feed_forward"
        if i < cfg["num_dense_layers"]:
            inter = cfg["intermediate_size"]
            shapes[f"{ff}.w1.weight"] = ((inter, h), bf16)
            shapes[f"{ff}.w3.weight"] = ((inter, h), bf16)
            shapes[f"{ff}.w2.weight"] = ((h, inter), bf16)
        else:
            inter = cfg["moe_intermediate_size"]
            shapes[f"{ff}.gate.weight"] = ((cfg["num_experts"], h), bf16)
            shapes[f"{ff}.expert_bias"] = ((cfg["num_experts"],), torch.float32)
            for e in range(cfg["num_experts"]):
                shapes[f"{ff}.experts.{e}.w1.weight"] = ((inter, h), bf16)
                shapes[f"{ff}.experts.{e}.w3.weight"] = ((inter, h), bf16)
                shapes[f"{ff}.experts.{e}.w2.weight"] = ((h, inter), bf16)
    return shapes


def expected_checkpoint_keys() -> set[str]:
    """Return the tensor names of the checkpoint."""
    return set(expected_checkpoint_shapes())


class FakeSafeSlice:
    """The ``get_shape()`` and ``__getitem__`` interface of a safetensors slice."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self._tensor.shape)

    def get_dtype(self) -> str:
        return str(self._tensor.dtype).removeprefix("torch.")

    def __getitem__(self, index):
        return self._tensor[index]


def fake_group(world_size: int, rank: int) -> MagicMock:
    """Return a stand-in for a vLLM group coordinator. It has no device group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = None
    return group


@contextlib.contextmanager
def lfm2_parallel_context(world_size: int, rank: int, enable_ep: bool = True):
    """Patch the TP and EP lookups that the LFM2-MoE modules read at construction.

    With ``enable_ep``, the routed experts use pure EP (EP = TP = ``world_size``).
    """
    tp_group = fake_group(world_size, rank)
    vllm_config = MagicMock()
    vllm_config.parallel_config.enable_expert_parallel = enable_ep
    state = "vllm_neuron.parallel.neuron_parallel_state"
    with (
        patch(f"{SRC_MODEL}.get_tp_group", return_value=tp_group),
        patch("vllm.config.get_current_vllm_config", return_value=vllm_config),
        patch(f"{state}.get_neuron_ep_degree", return_value=world_size),
        patch(f"{state}.get_neuron_ep_rank", return_value=rank),
        patch(f"{state}.get_neuron_ep_tp_group", return_value=fake_group(1, 0)),
    ):
        yield


def lfm2_config(**overrides):
    """Return an ``Lfm2MoeConfig`` for the checkpoint, with optional overrides."""
    Lfm2MoeConfig = _local_src.load("config").Lfm2MoeConfig
    cfg = dict(LFM2_MOE_CONFIG)
    cfg.update(overrides)
    return Lfm2MoeConfig.from_configs(cfg)


def build_meta_model(world_size: int, rank: int, enable_ep: bool = True, config=None):
    """Build the full LFM2-MoE model on the meta device for one rank."""
    Model = _local_src.load("model").Lfm2MoeForCausalLM
    config = config if config is not None else lfm2_config()
    with torch.device("meta"), lfm2_parallel_context(world_size, rank, enable_ep):
        return Model(config)


def causal_short_conv_reference(
    bcx: torch.Tensor, prior: torch.Tensor, conv_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent float64 reference of the LFM2 ShortConv core for one sequence.

    HF ``Lfm2MoeShortConv`` runs ``nn.Conv1d(groups=C, padding=K-1)`` on
    ``B * x`` and keeps the first ``S`` outputs. The ``prior`` rows replace the
    zero left padding.

    Args:
        bcx: ``[S, 3 * C]`` in the order ``B | C | x``.
        prior: ``[K - 1, C]`` ``B * x`` of the positions before the first token.
        conv_weight: ``[C, K]``.

    Returns:
        ``(y, bx)`` in float64, both ``[S, C]`` (token-major).
    """
    channels = bcx.shape[-1] // 3
    b, c, x = bcx.double().split(channels, dim=-1)
    bx = b * x
    ext = torch.cat([prior.double(), bx], dim=0).t().unsqueeze(0)  # [1, C, K-1+S]
    w = conv_weight.double().unsqueeze(1)  # [C, 1, K]
    conv = torch.nn.functional.conv1d(ext, w, groups=channels)[0].t()  # [S, C]
    return c * conv, bx


#: Attention layer index of the decode-step helpers (a ``full_attention`` layer).
DECODE_ATTENTION_LAYER = 2


def decode_attention_step(
    batch_size: int, block_size: int = 32, blocks_per_seq: int = 8
):
    """Build one decode step of an attention layer at the TP 16 rank 0 geometry.

    The layer has random BF16 weights (2 Q heads and 1 KV head of size 64 on
    the rank) and a random paged KV cache. Sequence ``b`` decodes position
    ``37 + 50 * b`` through its own ``blocks_per_seq`` blocks. Block 0 is not
    in any block table.

    Args:
        batch_size: Number of sequences, one decode token each.
        block_size: Tokens in each cache block.
        blocks_per_seq: Blocks in each block-table row.

    Returns:
        ``(attn, args)``: the ``Lfm2MoeAttention`` layer and the
        ``(hidden_states, positions, position_embeddings, attn_metadata)``
        arguments of its ``forward``.
    """
    model_module = _local_src.load("model")
    config = lfm2_config()
    bf16 = torch.bfloat16
    with lfm2_parallel_context(DEVICE_TP, 0):
        attn = model_module.Lfm2MoeAttention(config, DECODE_ATTENTION_LAYER)
    hidden = config.hidden_size
    d = attn.head_dim
    gen = torch.Generator().manual_seed(42)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(bf16)

    with torch.no_grad():
        attn.qkv_proj_weight.copy_(rand(hidden, attn.qkv_size, scale=hidden**-0.5))
        attn.o_proj_weight.copy_(rand(attn.q_size, hidden, scale=attn.q_size**-0.5))
        attn.q_layernorm.weight.copy_(1 + rand(d, scale=0.1).float())
        attn.k_layernorm.weight.copy_(1 + rand(d, scale=0.1).float())
    num_blocks = batch_size * blocks_per_seq + 1
    attn.k_cache = rand(num_blocks, 1, block_size, d)
    attn.v_cache = rand(num_blocks, 1, block_size, d)

    block_table = torch.arange(1, num_blocks, dtype=torch.int32).view(
        batch_size, blocks_per_seq
    )
    positions = torch.tensor([37 + 50 * b for b in range(batch_size)])
    assert int(positions.max()) < blocks_per_seq * block_size
    slot_mapping = (
        block_table[torch.arange(batch_size), positions // block_size].long()
        * block_size
        + positions % block_size
    )
    hidden_states = rand(batch_size, hidden)
    position_embeddings = model_module.Lfm2MoeRotaryEmbedding(config)(
        positions, device=hidden_states.device, dtype=bf16
    )
    attn_metadata = {
        attn.layer_name: {
            "slot_mapping": slot_mapping,
            "block_size": block_size,
            "block_table_tensor": block_table,
            "max_query_len": 1,
            "decode_token_threshold": 1,
        }
    }
    return attn, (hidden_states, positions, position_embeddings, attn_metadata)


def decode_attention_reference(attn, args, k_cache, v_cache):
    """Float64 HF-order reference of one decode step of ``attn`` on one rank.

    Per-head RMSNorm of Q and K, RoPE (``rotate_half``) with float64 angles,
    attention over the cached positions and the new token, then the rank's
    slice of the output projection (no all-reduce).

    Args:
        attn: The layer from :func:`decode_attention_step`.
        args: The ``forward`` arguments from :func:`decode_attention_step`.
        k_cache: The K cache before the step, ``[num_blocks, 1, block, d]``.
        v_cache: The V cache before the step, same shape.

    Returns:
        ``(output, k_new, v_new)``: ``[B, hidden]``, ``[B, d]`` and ``[B, d]``.
    """
    hidden_states, positions, _, attn_metadata = args
    md = attn_metadata[attn.layer_name]
    block_size, block_table = md["block_size"], md["block_table_tensor"]
    d, nh = attn.head_dim, attn.num_attention_heads_per_rank
    eps = attn.q_layernorm.variance_epsilon
    qkv = hidden_states.double() @ attn.qkv_proj_weight.double()
    q, k, v = torch.tensor_split(qkv, attn.qkv_split_indices, dim=-1)
    q, k = q.reshape(-1, nh, d), k.reshape(-1, 1, d)

    def rms_norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.double()

    q = rms_norm(q, attn.q_layernorm.weight)
    k = rms_norm(k, attn.k_layernorm.weight)
    rope_theta = float(LFM2_MOE_CONFIG["rope_theta"])
    inv_freq = 1.0 / rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    angles = positions.double()[:, None] * inv_freq[None]
    emb = torch.cat([angles, angles], dim=-1)[:, None]  # [B, 1, d]

    def rope(x):
        rotated = torch.cat([-x[..., d // 2 :], x[..., : d // 2]], dim=-1)
        return x * emb.cos() + rotated * emb.sin()

    q, k = rope(q), rope(k)
    outs = []
    for b, pos in enumerate(positions.tolist()):
        prior = torch.arange(pos)
        blocks = block_table[b, prior // block_size].long()
        keys = torch.cat([k_cache[blocks, 0, prior % block_size].double(), k[b]])
        values = torch.cat(
            [v_cache[blocks, 0, prior % block_size].double(), v[b : b + 1]]
        )
        probs = torch.softmax(q[b] @ keys.t() * attn.scaling, dim=-1)
        outs.append((probs @ values).reshape(-1) @ attn.o_proj_weight.double())
    return torch.stack(outs), k[:, 0], v
