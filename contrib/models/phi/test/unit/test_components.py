# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests for the partial RoPE layout, the loaders and the model components.

These tests need no Neuron device and no checkpoint. Each numerical test
compares the code in ``src/`` with an independent torch reference that follows
the HF Phi definition.

Coverage:

- Partial RoPE: the permuted head-channel layout gives the same rotated
  channels and the same ``Q @ K^T`` as the HF layout, and the decode RoPE
  tables have the width that the decode kernel takes (64).
- Weight loaders: the fused QKV permutation, the TP shards and the bias shapes
  on a small safetensors file, also under a ``meta`` default device.
- The LM head keeps a pre-sharded bias on every rank.
- The KV cache write sends a padding slot (-1) to the null block.
- LayerNorm with bias, and the MLP (``NF.mlp`` with skip_gate, GELU tanh and
  the fc1 bias) at TP 2 through ``MPExecutor``.
- The decoder layer adds the dense and fc2 biases to the branch sum before it
  adds the residual, in prefill and in decode.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/phi/test/unit/test_components.py -v
"""

import contextlib
import functools

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from phi_test_utils import (
    HEAD_DIM,
    MLP_HIDDEN,
    PINNED_CONFIG,
    ROPE_SPAN,
    ROTARY_DIM,
    load_phi_mlp,
    mlp_reference_weights,
    patch_tp_group,
    src_module,
)

RANDOM_SEED = 42


@pytest.fixture(autouse=True)
def set_random_seed():
    torch.manual_seed(RANDOM_SEED)


# =============================================================================
# Partial RoPE permutation
# =============================================================================


def _hf_partial_rope(x, positions, rotary_dim, theta):
    """Independent HF Phi partial RoPE. ``x`` has the shape ``[T, head_dim]``."""
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    )
    freqs = positions.double()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    half = rotary_dim // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    x_rot = x_rot * cos + rotated * sin
    return torch.cat((x_rot, x_pass), dim=-1)


def test_head_dim_permutation_phi2():
    """The phi-2 permutation puts the rotary pairs inside a 64-channel span.

    The RoPE span is 64 and not head_dim (80), because the decode kernel RoPE
    takes a width of 64 or 128 only. Channel p < 16 pairs with channel p + 32.
    Channels 16-31 and 48-63 are pass-through channels inside the span, and
    channels 64-79 are outside the span.
    """
    perm = src_module("weight_loaders").phi_head_dim_permutation(HEAD_DIM, ROTARY_DIM)
    assert perm.tolist() == (
        list(range(0, 16))
        + list(range(32, 48))
        + list(range(16, 32))
        + list(range(48, 80))
    )
    assert sorted(perm.tolist()) == list(range(HEAD_DIM))


@pytest.mark.parametrize(
    "head_dim, rotary_dim, span",
    [(80, 32, 64), (64, 64, 64), (128, 64, 64), (128, 96, 128), (8, 4, 8)],
)
def test_rope_span(head_dim, rotary_dim, span):
    assert src_module("weight_loaders").phi_rope_span(head_dim, rotary_dim) == span


def test_decode_rope_tables_fit_kernel():
    """The phi-2 decode cos/sin tables have 32 rows, so the kernel RoPE is 64 wide."""
    cfg = src_module("config").PhiConfig.from_configs(dict(PINNED_CONFIG))
    rope = src_module("model").PhiPartialRotaryEmbedding(cfg)
    positions = torch.arange(5)
    cos, sin = rope(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert cos.shape == sin.shape == (5, ROPE_SPAN)
    # forward_decode gives the kernel cos[:, : S / 2] as [S / 2, B, S_tkg].
    rotary_half = cos.shape[-1] // 2
    assert 2 * rotary_half in (64, 128)
    assert 0 < rotary_half <= cfg.head_dim // 2
    # Inside the span, the pass-through half-indices do not rotate.
    torch.testing.assert_close(
        cos[:, cfg.rotary_dim // 2 : rotary_half].float(),
        torch.ones(5, rotary_half - cfg.rotary_dim // 2),
    )
    torch.testing.assert_close(
        sin[:, cfg.rotary_dim // 2 : rotary_half].float(),
        torch.zeros(5, rotary_half - cfg.rotary_dim // 2),
    )


@pytest.mark.parametrize("head_dim, rotary_dim", [(80, 32), (8, 4), (64, 64)])
def test_permuted_rope_matches_hf(head_dim, rotary_dim):
    """The permuted layout with the model RoPE equals the permuted HF result."""
    model_module = src_module("model")
    T, theta = 37, 10000.0
    positions = torch.randint(0, 2048, (T,))
    q = torch.randn(T, head_dim, dtype=torch.float64)
    k = torch.randn(T, head_dim, dtype=torch.float64)
    perm = src_module("weight_loaders").phi_head_dim_permutation(head_dim, rotary_dim)

    q_hf = _hf_partial_rope(q, positions, rotary_dim, theta)
    k_hf = _hf_partial_rope(k, positions, rotary_dim, theta)

    cfg = src_module("config").PhiConfig(
        hidden_size=head_dim * 4,
        num_attention_heads=4,
        head_dim=head_dim,
        partial_rotary_factor=rotary_dim / head_dim,
        rope_theta=theta,
    )
    rope = model_module.PhiPartialRotaryEmbedding(cfg)
    cos, sin = rope(positions, device=torch.device("cpu"), dtype=torch.float32)
    q_neuron = model_module._apply_rotary_emb(q[:, perm].float(), cos, sin)
    k_neuron = model_module._apply_rotary_emb(k[:, perm].float(), cos, sin)

    torch.testing.assert_close(q_neuron, q_hf[:, perm].float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k_neuron, k_hf[:, perm].float(), atol=1e-4, rtol=1e-4)
    # The attention scores do not change.
    torch.testing.assert_close(
        q_neuron @ k_neuron.T, (q_hf @ k_hf.T).float(), atol=1e-3, rtol=1e-4
    )


# =============================================================================
# Weight loaders on a small safetensors file
# =============================================================================


@pytest.mark.parametrize("default_device", [None, "meta"])
def test_fused_qkv_loaders_shard_and_permute(tmp_path, default_device):
    """Each rank gets its own heads, Q/K in the permuted order and V unchanged.

    The model runner builds the model and loads the weights under a ``meta``
    default device. The ``meta`` case makes and runs the loaders under that
    device; the loaded shards must still hold values on the CPU.
    """
    loaders = src_module("weight_loaders")
    num_heads, head_dim, rotary_dim, hidden, tp = 4, 8, 4, 16, 2
    heads_per_rank = num_heads // tp
    tensors = {
        name: torch.randn(num_heads * head_dim, hidden)
        for name in ("q.weight", "k.weight", "v.weight")
    }
    tensors.update(
        {
            name: torch.randn(num_heads * head_dim)
            for name in ("q.bias", "k.bias", "v.bias")
        }
    )
    path = tmp_path / "qkv.safetensors"
    save_file(tensors, str(path))

    perm = loaders.phi_head_dim_permutation(head_dim, rotary_dim)

    def device_ctx():
        if default_device is None:
            return contextlib.nullcontext()
        return torch.device(default_device)

    with device_ctx():
        w_loader = loaders.phi_fused_qkv_weight_loader(
            heads_per_rank, heads_per_rank, head_dim, rotary_dim
        )
        b_loader = loaders.phi_fused_qkv_bias_loader(
            heads_per_rank, heads_per_rank, head_dim, rotary_dim
        )

    def expected_rows(t, rank, permute):
        heads = t.view(num_heads, head_dim, *t.shape[1:])
        heads = heads[rank * heads_per_rank : (rank + 1) * heads_per_rank]
        if permute:
            heads = heads[:, perm]
        return heads.reshape(heads_per_rank * head_dim, *t.shape[1:])

    with safe_open(str(path), framework="pt") as f:
        w_slices = [f.get_slice(n) for n in ("q.weight", "k.weight", "v.weight")]
        b_slices = [f.get_slice(n) for n in ("q.bias", "k.bias", "v.bias")]
        for rank in range(tp):
            with device_ctx():
                w = w_loader.load(w_slices, rank)
                b = b_loader.load(b_slices, rank)
            assert w.device.type == "cpu" and b.device.type == "cpu"
            qkv_size = 3 * heads_per_rank * head_dim
            assert w.shape == (hidden, qkv_size)
            assert b.shape == (1, qkv_size)
            exp_w = torch.cat(
                [
                    expected_rows(tensors["q.weight"], rank, True),
                    expected_rows(tensors["k.weight"], rank, True),
                    expected_rows(tensors["v.weight"], rank, False),
                ]
            ).T
            exp_b = torch.cat(
                [
                    expected_rows(tensors["q.bias"], rank, True),
                    expected_rows(tensors["k.bias"], rank, True),
                    expected_rows(tensors["v.bias"], rank, False),
                ]
            ).unsqueeze(0)
            torch.testing.assert_close(w, exp_w, atol=0, rtol=0)
            torch.testing.assert_close(b, exp_b, atol=0, rtol=0)


def test_bias_loaders(tmp_path):
    """The sharded loader gives each rank its slice; the replicated one all of it."""
    loaders = src_module("weight_loaders")
    tensors = {"fc1.bias": torch.randn(12), "dense.bias": torch.randn(6)}
    path = tmp_path / "bias.safetensors"
    save_file(tensors, str(path))
    with safe_open(str(path), framework="pt") as f:
        fc1 = f.get_slice("fc1.bias")
        dense = f.get_slice("dense.bias")
        for rank in range(3):
            shard = loaders.sharded_row_bias_loader(4).load([fc1], rank)
            torch.testing.assert_close(
                shard, tensors["fc1.bias"][rank * 4 : (rank + 1) * 4].unsqueeze(0)
            )
            full = loaders.replicated_row_bias_loader().load([dense], rank)
            torch.testing.assert_close(full, tensors["dense.bias"].unsqueeze(0))


@pytest.mark.parametrize("rank", [0, 1])
def test_lm_head_keeps_presharded_bias(rank):
    """A pre-sharded bias loads as is; a full bias is sliced to the rank.

    The checkpoint loaders give each rank its ``[vocab / TP]`` slice of the
    bias. The LM head must not slice that slice again.
    """
    head_cls = src_module("lm_head").BiasShardedColumnParallelLinear
    vocab, hidden, tp = 16, 4, 2
    full_weight = torch.randn(vocab, hidden)
    full_bias = torch.randn(vocab)
    rows = slice(rank * vocab // tp, (rank + 1) * vocab // tp)

    def make_head():
        # Out of torch.distributed, the layer is replicated. Give it the shard
        # geometry of one rank of TP 2.
        head = head_cls(hidden, vocab // tp, bias=True)
        head.tp_rank = rank
        head.out_features_per_rank = vocab // tp
        return head

    head = make_head()
    head.load_state_dict(
        {"weight": full_weight[rows].clone(), "bias": full_bias[rows].clone()}
    )
    torch.testing.assert_close(head.weight.data, full_weight[rows])
    torch.testing.assert_close(head.bias.data, full_bias[rows])

    # A full (not sharded) tensor is sliced to the rows of the rank.
    head = make_head()
    head.load_state_dict({"weight": full_weight.clone(), "bias": full_bias.clone()})
    torch.testing.assert_close(head.weight.data, full_weight[rows])
    torch.testing.assert_close(head.bias.data, full_bias[rows])


# =============================================================================
# KV cache write
# =============================================================================


def test_kv_cache_write_maps_padding_slot_to_null_block(monkeypatch):
    """A padding slot (-1) writes to the null block, never to the last block."""
    patch_tp_group(monkeypatch, world_size=1, rank=0)
    cfg = src_module("config").PhiConfig(
        hidden_size=160, num_attention_heads=2, intermediate_size=320
    )
    attn = src_module("model").PhiAttention(cfg, layer_idx=0)
    num_blocks, block_size, nkh = 4, 8, attn.num_key_value_heads_per_rank
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, cfg.head_dim)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, cfg.head_dim)

    # Three tokens: slot 9 (block 1, offset 1), a padding slot, and slot 17
    # (block 2, offset 1).
    slot_mapping = torch.tensor([9, -1, 17])
    values = torch.arange(1, 4, dtype=torch.float32).view(1, 3, 1)
    k = values.expand(nkh, 3, cfg.head_dim).contiguous()
    v = -k
    attn._write_kv_cache(k, v, slot_mapping, block_size)

    for cache, sign in ((attn.k_cache, 1.0), (attn.v_cache, -1.0)):
        assert torch.all(cache[1, :, 1] == sign * 1.0)
        assert torch.all(cache[2, :, 1] == sign * 3.0)
        # The padding token went to the null block (block 0, slot 0). The
        # last block holds no write.
        assert torch.all(cache[0, :, 0] == sign * 2.0)
        assert torch.all(cache[num_blocks - 1] == 0)
        # Nothing else changed: 3 written slots per head.
        assert int((cache != 0).sum()) == 3 * nkh * cfg.head_dim


# =============================================================================
# LayerNorm and MLP
# =============================================================================


def test_layernorm_matches_torch():
    hidden = 2560
    norm = src_module("model").PhiLayerNorm(hidden, 1e-5, torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(hidden))
        norm.bias.copy_(torch.randn(hidden))
    x = (torch.randn(16, hidden) * 3 + 1).to(torch.bfloat16)
    ref = F.layer_norm(
        x.float(), (hidden,), norm.weight.float(), norm.bias.float(), 1e-5
    )
    torch.testing.assert_close(norm(x).float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("decode", [True, False], ids=["decode", "prefill"])
def test_decoder_layer_adds_biases_before_residual(monkeypatch, decode: bool):
    """The layer adds the dense and fc2 biases to the branch sum, then the residual.

    The order matters in BF16. At a residual of 256 (BF16 spacing 2), adding the
    branch sum (0.75), the dense bias (0.75) and the fc2 bias (0.75) to the
    residual one at a time leaves 256. The HF order, branch terms first, adds
    2.25 to the residual and rounds 258.25 to 258.
    """
    patch_tp_group(monkeypatch, world_size=1, rank=0)
    hidden_size, tokens = 320, 4
    cfg = src_module("config").PhiConfig(
        hidden_size=hidden_size, intermediate_size=128, num_attention_heads=4
    )
    dtype = cfg.torch_dtype
    layer = src_module("model").PhiDecoderLayer(cfg, layer_idx=0)
    with torch.no_grad():
        layer.self_attn.o_proj_bias.fill_(0.75)
        layer.mlp.fc2_bias.fill_(0.75)
    attn_partial = torch.full((tokens, hidden_size), 0.5, dtype=dtype)
    mlp_partial = torch.full((tokens, hidden_size), 0.25, dtype=dtype)
    method = "forward_decode" if decode else "forward_prefill"
    monkeypatch.setattr(layer.self_attn, method, lambda *args: attn_partial)
    monkeypatch.setattr(layer.mlp, "forward", lambda normed: mlp_partial)
    attn_metadata = {
        "layers.0.self_attn": {
            "max_query_len": 1 if decode else tokens,
            "decode_token_threshold": 1,
        }
    }
    residual = torch.full((tokens, hidden_size), 256.0, dtype=dtype)

    out = layer(
        residual,
        positions=torch.arange(tokens),
        position_embeddings=(None, None),
        attn_metadata=attn_metadata,
    )

    assert out.dtype == dtype
    assert torch.equal(out, torch.full_like(residual, 258.0))


@pytest.mark.parametrize("num_tokens", [4, 128])
def test_mlp_tp2_matches_torch(num_tokens: int):
    """The sum of the rank partials plus the fc2 bias equals the HF Phi MLP."""
    from vllm_neuron.utils.executor import MPExecutor

    world_size = 2
    dtype = src_module("config").PHI_COMPUTE_DTYPE
    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(load_phi_mlp, world_size),
        device="cpu",
    )
    x = (torch.rand(num_tokens, MLP_HIDDEN) * 2 - 1).to(dtype)
    executor.dispatch(x)
    partials = executor.collect(timeout=600)
    actual = sum(p.float() for p in partials)

    fc1_w, fc1_b, fc2_w, fc2_b = mlp_reference_weights()
    actual = actual + fc2_b.to(dtype).float()
    # gelu_new of HF is the tanh approximation of GELU.
    ref = (
        F.gelu(x.double() @ fc1_w.double().T + fc1_b.double(), approximate="tanh")
        @ fc2_w.double().T
        + fc2_b.double()
    )
    assert actual.shape == (num_tokens, MLP_HIDDEN)
    torch.testing.assert_close(actual, ref.float(), atol=3e-2, rtol=3e-2)


# =============================================================================
# Decode kernel call
# =============================================================================


def test_decode_kernel_call_contract(monkeypatch):
    """The decode step gives NF.attention_decode the inputs the kernel takes.

    CPU mode cannot run the kernel, so the test reports the kernel as
    available and records the call: the shared 2D int32 block table and 2D
    uint32 write slots (the plugin builds the per-head forms), the QKV bias,
    32-row RoPE tables (a 64-wide kernel RoPE) and an in-kernel cache update.
    """
    import vllm_neuron.functional as NF

    model_module = src_module("model")
    patch_tp_group(monkeypatch, world_size=8, rank=0)
    cfg = src_module("config").PhiConfig.from_configs(dict(PINNED_CONFIG))
    attn = model_module.PhiAttention(cfg, layer_idx=0)
    nkh = attn.num_key_value_heads_per_rank
    assert (attn.num_attention_heads_per_rank, nkh) == (4, 4)
    num_blocks, block_size, B = 9, 32, 2
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, HEAD_DIM)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, HEAD_DIM)
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(0.0, 0.02)

    calls = []

    def fake_attention_decode(**kwargs):
        calls.append(kwargs)
        return torch.zeros(B, 1, cfg.hidden_size, dtype=kwargs["X"].dtype)

    monkeypatch.setattr(
        model_module, "_can_use_attention_block_kernel", lambda *a, **k: True
    )
    monkeypatch.setattr(NF, "attention_decode", fake_attention_decode)

    positions = torch.tensor([5, 40])
    block_table = torch.tensor([[1, -1, -1, -1], [2, 3, -1, -1]])
    slot_mapping = torch.tensor([1 * block_size + 5, -1])
    metadata = {
        "layers.0.self_attn": {
            "slot_mapping": slot_mapping,
            "block_size": block_size,
            "max_blocks_per_seq": block_table.shape[1],
            "block_table_tensor": block_table,
        }
    }
    rope = model_module.PhiPartialRotaryEmbedding(cfg)
    hidden = torch.randn(B, cfg.hidden_size, dtype=torch.bfloat16)
    out = attn.forward_decode(
        hidden,
        positions,
        rope(positions, device=torch.device("cpu"), dtype=torch.bfloat16),
        metadata,
    )

    assert out.shape == (B, cfg.hidden_size)
    assert len(calls) == 1
    call = calls[0]
    assert call["X"].shape == (B, 1, cfg.hidden_size)
    assert call["active_blocks_table"].dtype == torch.int32
    torch.testing.assert_close(call["active_blocks_table"], block_table.to(torch.int32))
    slots = call["kv_cache_update_idx"]
    assert slots.dtype == torch.uint32 and slots.shape == (B, 1)
    assert call["update_cache"] is True
    assert call["bias_qkv"] is attn.qkv_proj_bias
    assert call["bias_out"] is None
    assert call["rmsnorm_X_enabled"] is False
    assert call["rope_contiguous_layout"] is True
    assert call["cos"].shape == call["sin"].shape == (ROPE_SPAN // 2, B, 1)
    assert call["K_cache"] is attn.k_cache and call["V_cache"] is attn.v_cache
