# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU component tests for the Nemotron (Minitron-8B-Base) contrib model.

Each test compares a component of ``src/`` with reference math that this file
writes again from the HF Nemotron formulas. The tests do not use outputs of
``src/`` as references. The tests use random weights at the Minitron-8B
shapes. They do not need a checkpoint or Neuron hardware.

Components:
- Partial RoPE: the head permutation of the loader plus the full-head RoPE of
  ``src/model.py`` must equal HF partial RoPE.
- Fused QKV loader: TP sharding, fusion and the Q/K head permutation at TP8.
- Prefill KV write: a padding slot (``-1``) goes to the null block.
- LayerNorm1P: the (1 + weight) fold of the loader and the forward.
- MLP (``src/mlp.py``): ``squared_relu_mlp`` must equal
  down(relu(up(x)) ** 2), on the torch path and on the NKI kernel path in the
  NKI simulator.
- ``PytorchBinCheckpoint`` and ``open_checkpoint`` (``src/checkpoints.py``) on
  a synthetic ``.bin`` checkpoint.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/nemotron/test/unit/test_components.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module

NemotronConfig = src_module("config").NemotronConfig
nemotron_model = src_module("model")

# Minitron-8B-Base geometry.
HIDDEN = 4096
INTERMEDIATE = 16384
NUM_Q_HEADS = 48
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROTARY_DIM = 64
ROPE_THETA = 10000.0
NORM_EPS = 1e-5


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


def _mock_tp_group(world_size: int, rank: int) -> MagicMock:
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    return group


# -----------------------------------------------------------------------------
# Independent HF reference math
# -----------------------------------------------------------------------------


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _hf_partial_rope(
    x: torch.Tensor, positions: torch.Tensor, rotary_dim: int, theta: float
) -> torch.Tensor:
    """HF NemotronRotaryEmbedding + apply_rotary_pos_emb, in float32.

    x has the shape [heads, T, head_dim].
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None], emb.sin()[None]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot = x_rot * cos + _hf_rotate_half(x_rot) * sin
    return torch.cat((x_rot, x_pass), dim=-1)


def _hf_layernorm1p(x, weight, bias, eps):
    """HF NemotronLayerNorm1P in float32: normalize, then scale by (1 + weight)."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + eps) * (weight.float() + 1.0) + bias.float()


def _hf_relu2_mlp(x, up_w_hf, down_w_hf):
    """HF NemotronMLP in float32. The weights use the nn.Linear [out, in] layout."""
    up = x.float() @ up_w_hf.float().T
    return (torch.relu(up) ** 2) @ down_w_hf.float().T


# -----------------------------------------------------------------------------
# Partial RoPE
# -----------------------------------------------------------------------------


class TestPartialRope:
    def test_permutation_value(self):
        partial_rope_head_permutation = nemotron_model.partial_rope_head_permutation

        perm = partial_rope_head_permutation(HEAD_DIM, ROTARY_DIM)
        expected = list(range(0, 32)) + list(range(64, 96))
        expected += list(range(32, 64)) + list(range(96, 128))
        assert perm.tolist() == expected
        assert sorted(perm.tolist()) == list(range(HEAD_DIM))

    @pytest.mark.parametrize("positions", [[0, 1, 2, 3], [5, 1023, 2047, 4095]])
    def test_rope_equals_hf_partial_rope(self, positions):
        """RoPE on the permuted head equals HF partial RoPE, then permuted."""
        NemotronRotaryEmbedding = nemotron_model.NemotronRotaryEmbedding
        apply_rotary_pos_emb = nemotron_model.apply_rotary_pos_emb
        partial_rope_head_permutation = nemotron_model.partial_rope_head_permutation

        torch.manual_seed(42)
        pos = torch.tensor(positions)
        q = torch.randn(6, len(positions), HEAD_DIM)
        k = torch.randn(1, len(positions), HEAD_DIM)
        perm = partial_rope_head_permutation(HEAD_DIM, ROTARY_DIM)

        config = NemotronConfig()
        cos, sin = NemotronRotaryEmbedding(config)(
            pos, torch.device("cpu"), torch.float32
        )
        assert cos.shape == (len(positions), HEAD_DIM)
        q_impl, k_impl = apply_rotary_pos_emb(q[..., perm], k[..., perm], cos, sin)

        q_ref = _hf_partial_rope(q, pos, ROTARY_DIM, ROPE_THETA)[..., perm]
        k_ref = _hf_partial_rope(k, pos, ROTARY_DIM, ROPE_THETA)[..., perm]
        torch.testing.assert_close(q_impl, q_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k_impl, k_ref, rtol=1e-5, atol=1e-5)

        # Attention scores do not change under the same permutation of q and k.
        scores_impl = q_impl @ k_impl.transpose(-1, -2)
        scores_ref = _hf_partial_rope(
            q, pos, ROTARY_DIM, ROPE_THETA
        ) @ _hf_partial_rope(k, pos, ROTARY_DIM, ROPE_THETA).transpose(-1, -2)
        torch.testing.assert_close(scores_impl, scores_ref, rtol=1e-4, atol=1e-4)

    def test_decode_half_cos_sin(self):
        """Decode gives the first half of the head to the kernel. Check its value."""
        NemotronRotaryEmbedding = nemotron_model.NemotronRotaryEmbedding

        pos = torch.tensor([7, 300])
        cos, sin = NemotronRotaryEmbedding(NemotronConfig())(
            pos, torch.device("cpu"), torch.float32
        )
        inv_freq = 1.0 / (
            ROPE_THETA
            ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM)
        )
        freqs = pos.float()[:, None] * inv_freq[None, :]
        half = HEAD_DIM // 2
        torch.testing.assert_close(cos[:, :32], freqs.cos())
        torch.testing.assert_close(sin[:, :32], freqs.sin())
        torch.testing.assert_close(cos[:, 32:half], torch.ones(2, 32))
        torch.testing.assert_close(sin[:, 32:half], torch.zeros(2, 32))
        torch.testing.assert_close(cos[:, half:], cos[:, :half])
        torch.testing.assert_close(sin[:, half:], sin[:, :half])


# -----------------------------------------------------------------------------
# Fused QKV loader
# -----------------------------------------------------------------------------


class TestQkvLoader:
    @pytest.mark.parametrize("world_size,rank", [(8, 0), (8, 3), (8, 7)])
    def test_loader_and_rope_equal_hf(self, world_size, rank):
        """Load Q/K/V for one rank. RoPE output must equal HF math on the rank heads."""
        torch.manual_seed(42)
        q_w = torch.randn(NUM_Q_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        k_w = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        v_w = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)

        with patch.object(
            nemotron_model,
            "get_tp_group",
            return_value=_mock_tp_group(world_size, rank),
        ):
            attn = nemotron_model.NemotronAttention(NemotronConfig(), layer_idx=0)

        loaded = get_weight_loader(attn.qkv_proj_weight).load(
            [MockSlice(q_w), MockSlice(k_w), MockSlice(v_w)], rank
        )
        q_heads = NUM_Q_HEADS // world_size
        assert loaded.shape == attn.qkv_proj_weight.shape
        assert loaded.shape == (HIDDEN, (q_heads + 2) * HEAD_DIM)

        # Reference: HF projection of the heads that this rank owns.
        # 8 KV heads at TP8 give one KV head for each rank.
        q_rows = slice(rank * q_heads * HEAD_DIM, (rank + 1) * q_heads * HEAD_DIM)
        kv_rows = slice(rank * HEAD_DIM, (rank + 1) * HEAD_DIM)
        x = torch.randn(4, HIDDEN).to(torch.bfloat16).float()
        pos = torch.tensor([0, 9, 100, 2000])

        q_ref = (x @ q_w[q_rows].float().T).view(4, q_heads, HEAD_DIM).transpose(0, 1)
        k_ref = (x @ k_w[kv_rows].float().T).view(4, 1, HEAD_DIM).transpose(0, 1)
        v_ref = x @ v_w[kv_rows].float().T
        q_ref = _hf_partial_rope(q_ref, pos, ROTARY_DIM, ROPE_THETA)
        k_ref = _hf_partial_rope(k_ref, pos, ROTARY_DIM, ROPE_THETA)

        qkv = x @ loaded.float()
        q_impl, k_impl, v_impl = qkv.split(
            [q_heads * HEAD_DIM, HEAD_DIM, HEAD_DIM], dim=-1
        )
        q_impl = q_impl.view(4, q_heads, HEAD_DIM).transpose(0, 1)
        k_impl = k_impl.view(4, 1, HEAD_DIM).transpose(0, 1)
        cos, sin = nemotron_model.NemotronRotaryEmbedding(NemotronConfig())(
            pos, torch.device("cpu"), torch.float32
        )
        q_impl, k_impl = nemotron_model.apply_rotary_pos_emb(q_impl, k_impl, cos, sin)

        torch.testing.assert_close(v_impl, v_ref, rtol=1e-4, atol=1e-2)
        # The scores q.k do not depend on the dimension order inside a head.
        torch.testing.assert_close(
            q_impl @ k_impl.transpose(-1, -2),
            q_ref @ k_ref.transpose(-1, -2),
            rtol=1e-3,
            atol=1.0,
        )
        perm = nemotron_model.partial_rope_head_permutation(HEAD_DIM, ROTARY_DIM)
        torch.testing.assert_close(q_impl, q_ref[..., perm], rtol=1e-4, atol=1e-2)
        torch.testing.assert_close(k_impl, k_ref[..., perm], rtol=1e-4, atol=1e-2)

    @pytest.mark.parametrize("world_size,rank", [(8, 0), (8, 3), (8, 7)])
    def test_loader_after_meta_construction(self, world_size, rank):
        """Construct the module under torch.device("meta"), as the model runner does.

        The loaded QKV weight must be equal to the weight of a CPU-constructed
        module. test_loader_and_rope_equal_hf compares that weight with HF.
        A permutation index on the meta device gives uninitialized values.
        """
        torch.manual_seed(42)
        q_w = torch.randn(NUM_Q_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        k_w = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        v_w = torch.randn(NUM_KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        slices = [MockSlice(q_w), MockSlice(k_w), MockSlice(v_w)]

        with patch.object(
            nemotron_model,
            "get_tp_group",
            return_value=_mock_tp_group(world_size, rank),
        ):
            cpu_attn = nemotron_model.NemotronAttention(NemotronConfig(), layer_idx=0)
            with torch.device("meta"):
                meta_attn = nemotron_model.NemotronAttention(
                    NemotronConfig(), layer_idx=0
                )
        assert meta_attn.qkv_proj_weight.device.type == "meta"

        expected = get_weight_loader(cpu_attn.qkv_proj_weight).load(slices, rank)
        loaded = get_weight_loader(meta_attn.qkv_proj_weight).load(slices, rank)
        assert loaded.device.type == "cpu"
        torch.testing.assert_close(loaded, expected, rtol=0, atol=0)

    def test_o_proj_loader_shard(self):
        torch.manual_seed(42)
        o_w = torch.randn(HIDDEN, NUM_Q_HEADS * HEAD_DIM, dtype=torch.bfloat16)
        with patch.object(
            nemotron_model, "get_tp_group", return_value=_mock_tp_group(8, 5)
        ):
            attn = nemotron_model.NemotronAttention(NemotronConfig(), layer_idx=0)
        loaded = get_weight_loader(attn.o_proj_weight).load([MockSlice(o_w)], 5)
        cols = slice(5 * 768, 6 * 768)
        torch.testing.assert_close(loaded, o_w[:, cols].T.contiguous())


# -----------------------------------------------------------------------------
# Prefill KV cache write
# -----------------------------------------------------------------------------


class TestKvCacheWrite:
    @pytest.mark.parametrize("world_size", [8, 2])
    def test_padding_slot_goes_to_the_null_block(self, world_size):
        """A ``-1`` slot writes into block 0, never over a live block.

        The cache has 4 blocks of 4 slots. Tokens 0 and 1 write slots 5 and
        14; token 2 is padding (``-1``). A ``-1 // block_size`` index would
        write the last block, which holds slot 14.
        """
        torch.manual_seed(42)
        with patch.object(
            nemotron_model, "get_tp_group", return_value=_mock_tp_group(world_size, 0)
        ):
            attn = nemotron_model.NemotronAttention(NemotronConfig(), layer_idx=0)
        kv_heads = attn.num_key_value_heads_per_rank
        assert kv_heads == (1 if world_size == 8 else 4)
        num_blocks, block_size = 4, 4
        shape = (num_blocks, kv_heads, block_size, HEAD_DIM)
        attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)

        k = torch.randn(kv_heads, 3, HEAD_DIM).to(torch.bfloat16)
        v = torch.randn(kv_heads, 3, HEAD_DIM).to(torch.bfloat16)
        slot_mapping = torch.tensor([5, 14, -1])
        attn.write_kv_cache(k, v, slot_mapping, block_size)

        for cache, src in ((attn.k_cache, k), (attn.v_cache, v)):
            torch.testing.assert_close(cache[1, :, 1], src[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(cache[3, :, 2], src[:, 1], rtol=0, atol=0)
            # The padding token lands in block 0 (the null block), position 0.
            torch.testing.assert_close(cache[0, :, 0], src[:, 2], rtol=0, atol=0)
            written = torch.zeros(num_blocks, block_size, dtype=torch.bool)
            written[1, 1] = written[3, 2] = written[0, 0] = True
            # [blocks, positions, kv_heads, head_dim]: every other slot is zero.
            assert cache.permute(0, 2, 1, 3)[~written].abs().sum() == 0


# -----------------------------------------------------------------------------
# LayerNorm1P
# -----------------------------------------------------------------------------


class TestLayerNorm1P:
    def test_weight_fold_and_forward(self):
        NemotronLayerNorm1P = nemotron_model.NemotronLayerNorm1P

        torch.manual_seed(42)
        weight = (torch.randn(HIDDEN) * 0.1).to(torch.bfloat16)
        bias = (torch.randn(HIDDEN) * 0.1).to(torch.bfloat16)
        norm = NemotronLayerNorm1P(HIDDEN, NORM_EPS, torch.bfloat16)

        folded = get_weight_loader(norm.weight).load([MockSlice(weight)], 0)
        # HF adds 1 in the parameter dtype (bfloat16).
        assert folded.dtype == torch.bfloat16
        torch.testing.assert_close(folded, weight + 1.0, rtol=0, atol=0)
        loaded_bias = get_weight_loader(norm.bias).load([MockSlice(bias)], 0)
        torch.testing.assert_close(loaded_bias, bias, rtol=0, atol=0)

        norm.load_state_dict({"weight": folded, "bias": loaded_bias})
        x = torch.randn(16, HIDDEN).to(torch.bfloat16) * 3.0
        out = norm(x)
        ref = _hf_layernorm1p(x, weight, bias, NORM_EPS)
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


# -----------------------------------------------------------------------------
# MLP
# -----------------------------------------------------------------------------


class TestSquaredReluMlp:
    def test_module_loader_and_forward_torch_path(self):
        """NemotronMLP at the TP8 rank shape on the torch path."""
        torch.manual_seed(42)
        world_size, rank = 8, 2
        up_hf = (torch.randn(INTERMEDIATE, HIDDEN) * 0.02).to(torch.bfloat16)
        down_hf = (torch.randn(HIDDEN, INTERMEDIATE) * 0.02).to(torch.bfloat16)
        with patch.object(
            nemotron_model,
            "get_tp_group",
            return_value=_mock_tp_group(world_size, rank),
        ):
            mlp = nemotron_model.NemotronMLP(NemotronConfig(), layer_idx=0)
        up = get_weight_loader(mlp.up_proj_weight).load([MockSlice(up_hf)], rank)
        down = get_weight_loader(mlp.down_proj_weight).load([MockSlice(down_hf)], rank)
        assert up.shape == (HIDDEN, INTERMEDIATE // world_size)
        assert down.shape == (INTERMEDIATE // world_size, HIDDEN)
        mlp.load_state_dict(
            {"up_proj_weight": up, "down_proj_weight": down}, assign=True
        )
        # The test calls forward with world_size 1 so that no collective runs.
        mlp.world_size = 1

        rows = slice(rank * 2048, (rank + 1) * 2048)
        x = torch.randn(8, HIDDEN).to(torch.bfloat16)
        with torch.no_grad():
            out = mlp(x, is_prefill=False)
        ref = _hf_relu2_mlp(x, up_hf[rows], down_hf[:, rows])
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
    def test_tp_reduction_in_float32(self, is_prefill):
        """NemotronMLP adds the TP partial outputs in float32 and casts once.

        The relu2 partial outputs of the ranks are correlated, so a bfloat16
        reduction would round each partial sum. The reduce-scatter (prefill)
        and the all-reduce (decode) must get float32 tensors.
        """
        torch.manual_seed(42)
        world_size, rank, tokens = 8, 2, 4
        group = _mock_tp_group(world_size, rank)
        seen = []

        def all_gather(t, dim=0):
            return torch.cat([t] * world_size, dim=dim)

        def reduce_scatter(t, dim=0):
            seen.append(("reduce_scatter", t.dtype))
            return t.chunk(world_size, dim=dim)[rank].clone()

        def all_reduce(t):
            seen.append(("all_reduce", t.dtype))
            return t.clone()

        group.all_gather.side_effect = all_gather
        group.reduce_scatter.side_effect = reduce_scatter
        group.all_reduce.side_effect = all_reduce

        up_hf = (torch.randn(INTERMEDIATE, HIDDEN) * 0.02).to(torch.bfloat16)
        down_hf = (torch.randn(HIDDEN, INTERMEDIATE) * 0.02).to(torch.bfloat16)
        with patch.object(nemotron_model, "get_tp_group", return_value=group):
            mlp = nemotron_model.NemotronMLP(NemotronConfig(), layer_idx=0)
        up = get_weight_loader(mlp.up_proj_weight).load([MockSlice(up_hf)], rank)
        down = get_weight_loader(mlp.down_proj_weight).load([MockSlice(down_hf)], rank)
        mlp.load_state_dict(
            {"up_proj_weight": up, "down_proj_weight": down}, assign=True
        )

        x = torch.randn(tokens, HIDDEN).to(torch.bfloat16)
        with torch.no_grad():
            out = mlp(x, is_prefill=is_prefill)

        op = "reduce_scatter" if is_prefill else "all_reduce"
        assert seen == [(op, torch.float32)]
        assert out.dtype == torch.bfloat16
        assert out.shape == (tokens, HIDDEN)
        rows = slice(rank * 2048, (rank + 1) * 2048)
        ref = _hf_relu2_mlp(x, up_hf[rows], down_hf[:, rows])
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)

    def test_torch_path_matches_fp32_reference(self, monkeypatch):
        """``torch_squared_relu_mlp`` keeps the up projection in FP32.

        The only BF16 rounding before the down projection is the one cast of
        relu(up) * up. The reference applies that cast to the FP32 value.
        """
        monkeypatch.delenv("NKI_SIMULATOR", raising=False)
        mlp = src_module("mlp")

        torch.manual_seed(42)
        x = torch.randn(16, 512).to(torch.bfloat16)
        up = (torch.randn(512, 1024) * 0.05).to(torch.bfloat16)
        down = (torch.randn(1024, 512) * 0.05).to(torch.bfloat16)

        out = mlp.torch_squared_relu_mlp(x, up, down)
        assert out.dtype == torch.bfloat16
        act = (torch.relu(x.double() @ up.double()) ** 2).to(torch.bfloat16)
        ref = act.double() @ down.double()
        torch.testing.assert_close(out.double(), ref, rtol=1e-2, atol=1e-2)

        # In CPU mode without the NKI simulator, the public entry point takes
        # the torch path. The torch fallback of NF.mlp raises for
        # ActFnType.ReLU, so the entry point must not call it.
        torch.testing.assert_close(
            mlp.squared_relu_mlp(x, up, down), out, rtol=0, atol=0
        )

    @pytest.mark.parametrize("num_tokens", [4, 256], ids=["decode", "prefill"])
    def test_kernel_path_simulator(self, num_tokens, monkeypatch):
        """``squared_relu_mlp`` selects the NKI kernel and matches the reference.

        The NKI simulator runs the gated ReLU kernel with gate=up at a small
        shape: relu(up) * up equals relu(up) ** 2.
        """
        monkeypatch.setenv("NKI_SIMULATOR", "1")
        monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        from vllm_neuron.functional.mlp import _can_use_kernel

        mlp = src_module("mlp")

        torch.manual_seed(42)
        hidden, inter = 512, 512
        x = torch.randn(num_tokens, hidden).to(torch.bfloat16)
        up = (torch.randn(hidden, inter) * 0.05).to(torch.bfloat16)
        down = (torch.randn(inter, hidden) * 0.05).to(torch.bfloat16)

        assert _can_use_kernel(x, up), "The NKI MLP kernel must accept this shape."
        calls = []
        real_nf_mlp = mlp.NF.mlp

        def recording_nf_mlp(*args, **kwargs):
            calls.append(kwargs)
            return real_nf_mlp(*args, **kwargs)

        monkeypatch.setattr(mlp.NF, "mlp", recording_nf_mlp)
        out = mlp.squared_relu_mlp(x, up, down)
        assert len(calls) == 1, "squared_relu_mlp must call NF.mlp one time."
        assert calls[0]["skip_gate"] is False
        assert calls[0]["act_fn"].name == "ReLU"

        ref = (torch.relu(x.float() @ up.float()) ** 2) @ down.float()
        torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2)


# -----------------------------------------------------------------------------
# PytorchBinCheckpoint
# -----------------------------------------------------------------------------


class _TinyShardedModule(nn.Module):
    def __init__(self, world_size: int):
        super().__init__()
        from vllm_neuron.utils.weight_loader import (
            set_weight_loader,
            sharding_weight_loader,
        )

        self.up_proj_weight = nn.Parameter(torch.empty(256, 512 // world_size))
        self.bias = nn.Parameter(torch.empty(256))
        set_weight_loader(
            self.up_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=512 // world_size,
                num_shards=world_size,
                is_storage_transposed=True,
            ),
        )


class TestPytorchBinCheckpoint:
    def _write(self, directory, tensors):
        torch.save(tensors, directory / "pytorch_model.bin")

    def test_open_checkpoint_selects_bin_and_shards(self, tmp_path):
        checkpoints = src_module("checkpoints")
        PytorchBinCheckpoint = checkpoints.PytorchBinCheckpoint
        open_checkpoint = checkpoints.open_checkpoint

        torch.manual_seed(42)
        up = torch.randn(512, 256, dtype=torch.bfloat16)
        bias = torch.randn(256, dtype=torch.bfloat16)
        extra = torch.randn(4)
        self._write(tmp_path, {"mlp.up_proj.weight": up, "bias": bias, "extra": extra})

        checkpoint = open_checkpoint(str(tmp_path))
        assert isinstance(checkpoint, PytorchBinCheckpoint)
        assert checkpoint.get_num_files() == 1
        assert checkpoint.get_tensor_names() == {"mlp.up_proj.weight", "bias", "extra"}

        module = _TinyShardedModule(world_size=4)
        result = checkpoint.load_sharded_pipelined(
            1, 4, module, {"up_proj_weight": "mlp.up_proj.weight"}, torch.device("cpu")
        )
        assert result.missing_keys == []
        assert result.unexpected_keys == ["extra"]
        # The parameter dtype is float32, so the loader casts the bfloat16 shard.
        expected = up[128:256].T.float()
        torch.testing.assert_close(result.state_dict["up_proj_weight"], expected)
        torch.testing.assert_close(result.state_dict["bias"], bias.float())

    def test_shards_are_owned_contiguous_copies(self, tmp_path):
        """Each loaded shard must own new memory at storage offset 0.

        A row shard of rank 1 or higher is a view into the mmap file of the
        checkpoint. The checkpoint dtype equals the parameter dtype here, so
        no dtype cast makes a copy. The device move must get an owned tensor.
        """
        from vllm_neuron.utils.weight_loader import (
            set_weight_loader,
            sharding_weight_loader,
        )

        PytorchBinCheckpoint = src_module("checkpoints").PytorchBinCheckpoint

        world_size = 4
        torch.manual_seed(42)
        embed = torch.randn(512, 64)
        self._write(tmp_path, {"embed": embed})

        module = nn.Module()
        module.embed = nn.Parameter(torch.empty(512 // world_size, 64))
        set_weight_loader(
            module.embed,
            sharding_weight_loader(
                shard_dim=0, shard_size=512 // world_size, num_shards=world_size
            ),
        )
        for rank in range(world_size):
            result = PytorchBinCheckpoint(str(tmp_path)).load_sharded(
                rank, world_size, module, {}, torch.device("cpu")
            )
            shard = result.state_dict["embed"]
            assert shard.storage_offset() == 0
            assert shard.is_contiguous()
            assert (
                shard.untyped_storage().nbytes() == shard.numel() * shard.element_size()
            )
            rows = slice(rank * 128, (rank + 1) * 128)
            torch.testing.assert_close(shard, embed[rows], rtol=0, atol=0)

    def test_missing_key_raises(self, tmp_path):
        PytorchBinCheckpoint = src_module("checkpoints").PytorchBinCheckpoint

        self._write(tmp_path, {"bias": torch.zeros(256)})
        module = _TinyShardedModule(world_size=1)
        with pytest.raises(RuntimeError, match="not found"):
            PytorchBinCheckpoint(str(tmp_path)).load_sharded(
                0, 1, module, {}, torch.device("cpu")
            )
        result = PytorchBinCheckpoint(str(tmp_path)).load_sharded(
            0, 1, module, {}, torch.device("cpu"), strict=False
        )
        assert result.missing_keys == ["up_proj_weight"]

    def test_no_bin_files_raises(self, tmp_path):
        PytorchBinCheckpoint = src_module("checkpoints").PytorchBinCheckpoint

        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(FileNotFoundError, match="pytorch_model"):
            PytorchBinCheckpoint(str(tmp_path))

    def test_open_checkpoint_prefers_safetensors(self, tmp_path):
        from safetensors.torch import save_file

        from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

        open_checkpoint = src_module("checkpoints").open_checkpoint

        save_file({"bias": torch.zeros(256)}, str(tmp_path / "model.safetensors"))
        self._write(tmp_path, {"bias": torch.zeros(256)})
        assert isinstance(open_checkpoint(str(tmp_path)), SafetensorsCheckpoint)


def test_checkpoint_mappings_cover_all_minitron_keys():
    """The mappings plus the direct names must cover each Minitron checkpoint key.

    The expected key list comes from the HF NemotronForCausalLM module names.
    """
    NemotronForCausalLM = nemotron_model.NemotronForCausalLM

    num_layers = 32
    hf_keys = {"model.embed_tokens.weight", "model.norm.weight", "model.norm.bias"}
    hf_keys.add("lm_head.weight")
    for i in range(num_layers):
        p = f"model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            hf_keys.add(f"{p}.self_attn.{proj}.weight")
        hf_keys.update({f"{p}.mlp.up_proj.weight", f"{p}.mlp.down_proj.weight"})
        for norm in ("input_layernorm", "post_attention_layernorm"):
            hf_keys.update({f"{p}.{norm}.weight", f"{p}.{norm}.bias"})

    mappings = NemotronForCausalLM.checkpoint_mappings(num_layers)
    mapped = set()
    for value in mappings.values():
        mapped.update(value if isinstance(value, list) else [value])
    direct = {
        k for k in hf_keys if "layernorm" in k or not k.startswith("model.layers")
    }
    assert mapped | direct == hf_keys
    assert mapped.isdisjoint(direct)
