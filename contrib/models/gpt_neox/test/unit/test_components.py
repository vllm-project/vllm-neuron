# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GPT-NeoX CPU component checks against the HF modules (tiny random weights).

1. QKV and partial-RoPE layout: the loader permutes the Q and K rows of each
   head. The permuted Q and K, after the full-head rotation, must give the same
   attention scores as HF, and V must not change. This runs on each rank at
   TP2, so it also checks the per-rank head slice.
2. Decoder layer: one GPT-NeoX layer at TP1 on the CPU torch paths. Prefill
   writes the KV cache, then 8 decode steps read it, and each step writes the
   KV of its own token for the next steps. The prefill output and the decode
   outputs are compared with the HF layer in a three-way check (FP32 HF, BF16
   HF, BF16 vLLM Neuron).
3. Decode reduction: at TP2 the decoder layer sums the attention and MLP
   partials in FP32 before its one all-reduce.
4. Kernel arguments: the decode attention passes the shared int32 block table
   and uint32 write slots to ``NF.attention_decode``, and the MLP calls
   ``NF.mlp`` with ``skip_gate=True``, GELU tanh, and the up bias in the gate
   bias argument only on the decode (TKG) path.

The tiny geometry (``gpt_neox_test_utils.TINY``) keeps the 20B head size (96)
and the rotary fraction (0.25), so it also checks the zero padding of each head
to 128 dims. The checks need no checkpoint and no Neuron device.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gpt_neox/test/unit/test_components.py -v
"""

import copy
import math
from unittest.mock import patch

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import SRC_PACKAGE_NAME, src_module
from gpt_neox_test_utils import (
    FakeSafeSlice,
    causal_mask,
    decode_metadata,
    mock_tp_group,
    prefill_metadata,
    tiny_hf_config,
)

_model = src_module("model")
GPTNeoXConfig = src_module("config").GPTNeoXConfig
GPTNeoXAttention = _model.GPTNeoXAttention
GPTNeoXDecoderLayer = _model.GPTNeoXDecoderLayer
GPTNeoXRotaryEmbedding = _model.GPTNeoXRotaryEmbedding
apply_rotary_pos_emb = _model.apply_rotary_pos_emb

# The modules read their TP group through this name at construction.
_TP_GROUP_TARGET = f"{SRC_PACKAGE_NAME}.model.get_tp_group"


def _hf_layer(config):
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer

    torch.manual_seed(42)
    layer = GPTNeoXLayer(config, layer_idx=0)
    # Non-zero biases and norm parameters, so the checks cover each bias path.
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name.endswith("bias"):
                p.normal_(0.0, 0.05)
            elif "layernorm" in name:
                p.normal_(1.0, 0.1)
    return layer.eval()


def _load_from_hf(module, hf_state: dict, mappings: dict, rank: int):
    state = {}
    for name, param in module.named_parameters():
        key = mappings[name]
        state[name] = get_weight_loader(param).load(
            [FakeSafeSlice(hf_state[key].to(torch.bfloat16))], rank
        )
    module.load_state_dict(state, strict=True, assign=True)


_LAYER_MAP = {
    "input_layernorm.weight": "input_layernorm.weight",
    "input_layernorm.bias": "input_layernorm.bias",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "post_attention_layernorm.bias": "post_attention_layernorm.bias",
    "self_attn.qkv_proj_weight": "attention.query_key_value.weight",
    "self_attn.qkv_proj_bias": "attention.query_key_value.bias",
    "self_attn.o_proj_weight": "attention.dense.weight",
    "self_attn.o_proj_bias": "attention.dense.bias",
    "mlp.up_proj_weight": "mlp.dense_h_to_4h.weight",
    "mlp.up_proj_bias": "mlp.dense_h_to_4h.bias",
    "mlp.down_proj_weight": "mlp.dense_4h_to_h.weight",
    "mlp.down_proj_bias": "mlp.dense_4h_to_h.bias",
}


@pytest.mark.parametrize("world_size", [1, 2])
def test_gpt_neox_qkv_partial_rope_layout_matches_hf(world_size: int):
    """The permuted QKV layout gives the HF attention scores and HF values."""
    from transformers.models.gpt_neox.modeling_gpt_neox import (
        GPTNeoXRotaryEmbedding as HFRotary,
    )
    from transformers.models.gpt_neox.modeling_gpt_neox import (
        apply_rotary_pos_emb as hf_apply_rope,
    )

    hf_config = tiny_hf_config()
    hf_layer = _hf_layer(hf_config)
    hf_attn = hf_layer.attention.float()
    config = GPTNeoXConfig.from_configs(hf_config, None)
    config.torch_dtype = torch.float32
    assert config.rotary_ndims == 24 and config.head_dim == 96

    seq_len = 64
    torch.manual_seed(0)
    x = torch.randn(1, seq_len, config.hidden_size)
    pos = torch.arange(seq_len)

    # HF reference: per-head Q, K after partial RoPE, and V.
    qkv = hf_attn.query_key_value(x).view(1, seq_len, -1, 3 * config.head_dim)
    qkv = qkv.transpose(1, 2)
    hq, hk, hv = qkv.chunk(3, dim=-1)
    cos, sin = HFRotary(hf_config)(x, pos.unsqueeze(0))
    hq, hk = hf_apply_rope(hq, hk, cos, sin)
    hf_scores = (hq @ hk.transpose(-1, -2))[0]  # [Nh, T, T]
    hv = hv[0]

    hf_state = {k: v.float() for k, v in hf_layer.state_dict().items()}
    rotary = GPTNeoXRotaryEmbedding(config)
    n_local = config.num_attention_heads // world_size
    for rank in range(world_size):
        group = mock_tp_group(world_size, rank)
        with patch(_TP_GROUP_TARGET, return_value=group):
            attn = GPTNeoXAttention(config, layer_idx=0)
        for name, param in attn.named_parameters():
            key = _LAYER_MAP[f"self_attn.{name}"]
            loaded = get_weight_loader(param).load([FakeSafeSlice(hf_state[key])], rank)
            param.data = loaded.float()

        out = x[0] @ attn.qkv_proj_weight + attn.qkv_proj_bias
        q, k, v = torch.tensor_split(out, attn.qkv_split_indices, dim=-1)
        q = q.view(seq_len, n_local, -1).transpose(0, 1)
        k = k.view(seq_len, n_local, -1).transpose(0, 1)
        v = v.view(seq_len, n_local, -1).transpose(0, 1)
        c, s = rotary(pos, device=torch.device("cpu"), dtype=torch.float32)
        q, k = apply_rotary_pos_emb(q, k, c, s)
        scores = q @ k.transpose(-1, -2)

        heads = slice(rank * n_local, (rank + 1) * n_local)
        torch.testing.assert_close(scores, hf_scores[heads], rtol=1e-4, atol=1e-3)
        # V keeps the checkpoint order in the first 96 dims. The pad dims of
        # Q, K and V must be exact zeros, after the rotation also.
        dh = config.head_dim
        assert v.shape[-1] == config.kernel_head_dim == 128
        torch.testing.assert_close(v[..., :dh], hv[heads], rtol=1e-5, atol=1e-5)
        assert torch.count_nonzero(v[..., dh:]) == 0
        pad = torch.tensor([p < 0 for p in attn.rotary_perm])
        assert int(pad.sum()) == config.kernel_head_dim - dh
        assert torch.count_nonzero(q[..., pad]) == 0
        assert torch.count_nonzero(k[..., pad]) == 0


def _hf_layer_outputs(hf_layer, hf_config, x: torch.Tensor):
    from transformers.models.gpt_neox.modeling_gpt_neox import (
        GPTNeoXRotaryEmbedding as HFRotary,
    )

    seq_len = x.shape[1]
    pos = torch.arange(seq_len).unsqueeze(0)
    rotary = HFRotary(hf_config)
    outputs = {}
    for label, layer, dtype in (
        ("fp32", copy.deepcopy(hf_layer).float(), torch.float32),
        ("bf16", copy.deepcopy(hf_layer).to(torch.bfloat16), torch.bfloat16),
    ):
        h = x.to(dtype)
        pe = rotary(h, pos)
        with torch.no_grad():
            out = layer(
                h,
                attention_mask=causal_mask(seq_len, dtype),
                position_ids=pos,
                position_embeddings=pe,
            )
        out = out[0] if isinstance(out, tuple) else out
        outputs[label] = out[0].detach()
    return outputs


def test_gpt_neox_decoder_layer_prefill_decode_matches_hf():
    """One layer at TP1: prefill, then decode steps that read the KV cache."""
    hf_config = tiny_hf_config()
    hf_layer = _hf_layer(hf_config)
    config = GPTNeoXConfig.from_configs(hf_config, None)

    prompt_len = 128
    decode_steps = 8
    block_size = 32
    # The decode mask builder needs a block-table context (num_blocks *
    # block_size) that is a multiple of 128. Use 8 blocks (256 tokens). Block 0
    # is the null block, and the request uses blocks 1 to 5.
    num_blocks = 8
    seq_len = prompt_len + decode_steps
    assert (num_blocks * block_size) % 128 == 0
    assert 1 + (seq_len + block_size - 1) // block_size <= num_blocks

    group = mock_tp_group(1, 0)
    with patch(_TP_GROUP_TARGET, return_value=group):
        layer = GPTNeoXDecoderLayer(config, layer_idx=0)
    _load_from_hf(layer, hf_layer.state_dict(), _LAYER_MAP, rank=0)
    cache_shape = (
        num_blocks,
        config.num_key_value_heads,
        block_size,
        config.kernel_head_dim,
    )
    layer.self_attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    layer.self_attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)

    torch.manual_seed(1)
    x = torch.randn(1, seq_len, config.hidden_size).to(torch.bfloat16)
    golden = _hf_layer_outputs(hf_layer, hf_config, x)

    rotary = GPTNeoXRotaryEmbedding(config)
    layer_name = "layers.0.self_attn"

    positions = torch.arange(prompt_len)
    pe = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    meta = {layer_name: prefill_metadata(prompt_len, block_size, num_blocks)}
    with torch.no_grad():
        prefill_out = layer(x[0, :prompt_len], positions, pe, meta)

    decode_out = []
    for position in range(prompt_len, seq_len):
        positions = torch.tensor([position])
        pe = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
        meta = {layer_name: decode_metadata(position, block_size, num_blocks)}
        with torch.no_grad():
            decode_out.append(layer(x[0, position : position + 1], positions, pe, meta))

    assert_close_three_way(
        baseline=golden["fp32"][:prompt_len],
        expected=golden["bf16"][:prompt_len],
        actual=prefill_out,
        name="gpt_neox_layer_cpu/prefill",
    )
    # One input for each decode step.
    assert_close_three_way(
        baseline=list(golden["fp32"][prompt_len:].split(1)),
        expected=list(golden["bf16"][prompt_len:].split(1)),
        actual=decode_out,
        name="gpt_neox_layer_cpu/decode",
    )


def test_gpt_neox_decoder_layer_decode_reduces_in_fp32():
    """At TP2 the decode all-reduce gets the FP32 partial sum of both branches.

    A BF16 ring all-reduce rounds at each hop, so its error grows with the TP
    size. The layer must sum the partials and add the residual in FP32, and
    then round one time.
    """
    hf_config = tiny_hf_config()
    hf_layer = _hf_layer(hf_config)
    config = GPTNeoXConfig.from_configs(hf_config, None)
    world_size, rank = 2, 0
    block_size, num_blocks, position = 32, 8, 100

    group = mock_tp_group(world_size, rank)
    with patch(_TP_GROUP_TARGET, return_value=group):
        layer = GPTNeoXDecoderLayer(config, layer_idx=0)
    _load_from_hf(layer, hf_layer.state_dict(), _LAYER_MAP, rank=rank)
    cache_shape = (
        num_blocks,
        config.num_key_value_heads // world_size,
        block_size,
        config.kernel_head_dim,
    )
    torch.manual_seed(2)
    layer.self_attn.k_cache = torch.randn(cache_shape).to(torch.bfloat16)
    layer.self_attn.v_cache = torch.randn(cache_shape).to(torch.bfloat16)

    # The partial of the other rank. Its FP32 low bits are not exact in BF16.
    other = torch.randn(1, config.hidden_size, dtype=torch.float32) / 3.0
    seen = []

    def all_reduce(t):
        seen.append(t.clone())
        t.add_(other)
        return t

    group.all_reduce.side_effect = all_reduce

    x = torch.randn(1, config.hidden_size).to(torch.bfloat16)
    rotary = GPTNeoXRotaryEmbedding(config)
    positions = torch.tensor([position])
    pe = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    meta = {"layers.0.self_attn": decode_metadata(position, block_size, num_blocks)}
    with torch.no_grad():
        out = layer(x, positions, pe, meta)

    assert len(seen) == 1, "Decode must use one all-reduce for both branches."
    assert seen[0].dtype == torch.float32, (
        f"The decode all-reduce input is {seen[0].dtype}. Sum the partials in FP32."
    )
    assert out.dtype == torch.bfloat16
    expected = (x.float() + seen[0] + other).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# =============================================================================
# Kernel arguments
# =============================================================================


@pytest.mark.parametrize("world_size", [1, 2])
def test_decode_passes_shared_int32_table_and_uint32_slots(monkeypatch, world_size):
    """The decode attention gives NF.attention_decode the shared vLLM mapping.

    The table is the 2D int32 ``[B, num_blocks]`` table and the write slots are
    the uint32 ``[B, S]`` slots: ``NF.attention_decode`` builds the per-head
    forms for the kernel itself. The runtime refuses a decode graph with int64
    write slots.
    """
    config = GPTNeoXConfig.from_configs(tiny_hf_config(), None)
    with patch(_TP_GROUP_TARGET, return_value=mock_tp_group(world_size, 0)):
        attn = GPTNeoXAttention(config, layer_idx=0)
    nkh = attn.num_key_value_heads_per_rank
    assert nkh == config.num_attention_heads // world_size > 1
    block_size, num_blocks, position = 32, 8, 100
    shape = (num_blocks, nkh, block_size, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    meta = {"layers.0.self_attn": decode_metadata(position, block_size, num_blocks)}

    seen = []

    def fake_decode(**kwargs):
        seen.append(kwargs)
        X = kwargs["X"]
        return torch.zeros(X.shape[0] * X.shape[1], X.shape[2], dtype=X.dtype)

    monkeypatch.setattr(_model.NF, "attention_decode", fake_decode)
    rotary = GPTNeoXRotaryEmbedding(config)
    positions = torch.tensor([position])
    pe = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    attn.forward_decode(
        torch.zeros(1, config.hidden_size, dtype=torch.bfloat16), positions, pe, meta
    )

    assert len(seen) == 1
    kw = seen[0]
    table = kw["active_blocks_table"]
    slots = kw["kv_cache_update_idx"]
    assert table.dtype == torch.int32 and table.shape == (1, num_blocks)
    assert torch.equal(table, meta["layers.0.self_attn"]["block_table_tensor"])
    assert slots.dtype == torch.uint32 and slots.shape == (1, 1)
    base = meta["layers.0.self_attn"]["slot_mapping"].item()
    assert slots.to(torch.int64).view(-1).tolist() == [base]
    assert kw["K_cache"] is attn.k_cache and kw["V_cache"] is attn.v_cache
    assert kw["bias_qkv"] is attn.qkv_proj_bias
    assert kw["bias_out"] is attn.o_proj_bias
    assert kw["update_cache"] is True
    assert kw["rope_contiguous_layout"] is True
    assert kw["pos_ids"].dtype == torch.float32
    assert kw["pos_ids"].view(-1).tolist() == [float(position)]
    assert kw["X_hidden_dim_actual"] == config.hidden_size
    assert kw["sink"] is None and kw["swa_start_pos_ids"] is None
    assert kw["softmax_scale"] == pytest.approx(1 / math.sqrt(config.head_dim))
    # The cos and sin tables use the padded head dim: [Dp / 2, B, S].
    assert kw["cos"].shape == (config.kernel_head_dim // 2, 1, 1)


@pytest.mark.parametrize("tokens", [1, 96, 97, 2048])
def test_mlp_kernel_arguments(monkeypatch, tokens):
    """The MLP calls NF.mlp as a non-gated GELU (tanh) MLP with both biases.

    The decode (TKG) path of the kernel (T <= 96) gets the up bias as the gate
    bias. The prefill (CTE) path gets no gate bias. The up weight fills the
    gate weight argument, which the kernel does not read with skip_gate.
    """
    from nkilib.core.mlp.mlp_parameters import TKG_BS_SEQLEN_THRESHOLD
    from nkilib.core.utils.common_types import ActFnType

    assert TKG_BS_SEQLEN_THRESHOLD == 96
    config = GPTNeoXConfig.from_configs(tiny_hf_config(), None)
    with patch(_TP_GROUP_TARGET, return_value=mock_tp_group(1, 0)):
        mlp = _model.GPTNeoXMLP(config, layer_idx=0)
    hidden = torch.randn(tokens, config.hidden_size, dtype=torch.bfloat16)

    calls = []

    def fake_mlp(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.zeros(tokens, config.hidden_size, dtype=torch.bfloat16)

    monkeypatch.setattr(_model.NF, "mlp", fake_mlp)
    mlp(hidden, is_prefill=tokens > 96, tp_collectives=False)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is hidden
    assert args[1] is mlp.up_proj_weight and args[2] is mlp.up_proj_weight
    assert args[3] is mlp.down_proj_weight
    assert kwargs["skip_gate"] is True
    assert kwargs["act_fn"] == ActFnType.GELU_Tanh_Approx
    assert kwargs["up_b"] is mlp.up_proj_bias
    assert kwargs["down_b"] is mlp.down_proj_bias
    if tokens <= 96:
        assert kwargs["gate_b"] is mlp.up_proj_bias
    else:
        assert kwargs["gate_b"] is None
