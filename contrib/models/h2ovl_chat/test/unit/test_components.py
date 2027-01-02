# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component checks of the H2OVL-Mississippi contrib model. CPU only.

These tests check the pieces that the head padding, the patch embedding, the
pixel shuffle and the fp32 MLP output depend on, against plain torch:

1. ``pad_head_dim`` puts the two RoPE halves of each head at the start of the
   two padded halves and leaves the pad zero. With the padded RoPE tables of
   ``model.padded_rope_half``, RoPE and the attention scores on the padded
   head equal those on the real head of size 80.
2. The padded QKV and o_proj loaders give each rank its Q heads and its
   shared KV head (TP 16: 2 Q heads, KV heads on 2 ranks each).
3. The patch embedding as a matmul over ``unfold_pixel_values`` equals the
   checkpoint's Conv2d, and ``pixel_shuffle_v2`` equals the checkpoint's
   pixel shuffle.
4. ``mlp_fp32_out`` gives the SwiGLU output of fp32 down-projection math on
   the torch path.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/h2ovl_chat/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_h2ovl_chat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("h2ovl_chat_reference")

HEAD_DIM = 80
PADDED = 128


class _Slice:
    """A stand-in for a safetensors slice: indexing returns the tensor part."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        return self.tensor[index]

    def get_shape(self):
        return list(self.tensor.shape)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


def _real_rope_tables(positions: torch.Tensor, theta: float):
    inv = 1.0 / theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    freqs = positions.float()[:, None] * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def test_pad_head_dim_layout():
    """The two halves of each head land at the start of the padded halves."""
    loaders = _local_src.load("weight_loaders")
    w = torch.randn(3 * HEAD_DIM, 16)
    padded = loaders.pad_head_dim(w, HEAD_DIM, PADDED).reshape(3, PADDED, 16)
    real = w.reshape(3, HEAD_DIM, 16)
    assert torch.equal(padded[:, :40], real[:, :40])
    assert torch.equal(padded[:, 64:104], real[:, 40:])
    assert torch.all(padded[:, 40:64] == 0)
    assert torch.all(padded[:, 104:] == 0)


def test_padded_rope_and_scores_equal_the_real_head():
    """RoPE and q.k on the padded head equal those on the real 80-dim head."""
    loaders = _local_src.load("weight_loaders")
    model = _local_src.load("model")
    gen = torch.Generator().manual_seed(0)
    positions = torch.arange(0, 4000, 37)
    q = torch.randn(len(positions), HEAD_DIM, generator=gen)
    k = torch.randn(len(positions), HEAD_DIM, generator=gen)

    cos, sin = _real_rope_tables(positions, 10000.0)
    q_real, k_real = _rope(q, cos, sin), _rope(k, cos, sin)

    half_cos, half_sin = model.padded_rope_half(positions, HEAD_DIM, PADDED, 10000.0)
    assert half_cos.shape == (len(positions), PADDED // 2)
    pcos = torch.cat([half_cos, half_cos], dim=-1)
    psin = torch.cat([half_sin, half_sin], dim=-1)

    def pad(x):
        return loaders.pad_head_dim(x.T.contiguous(), HEAD_DIM, PADDED).T

    q_pad, k_pad = _rope(pad(q), pcos, psin), _rope(pad(k), pcos, psin)
    torch.testing.assert_close(q_pad, pad(q_real), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_pad, pad(k_real), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_pad @ k_pad.T, q_real @ k_real.T, rtol=1e-4, atol=1e-4)


def test_padded_qkv_and_o_proj_loaders_at_tp16():
    """Each TP 16 rank gets its 2 Q heads and the KV head it shares with a peer."""
    loaders = _local_src.load("weight_loaders")
    hidden, q_heads, kv_heads, tp = 64, 32, 8, 16
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(q_heads * HEAD_DIM, hidden, generator=gen)
    k = torch.randn(kv_heads * HEAD_DIM, hidden, generator=gen)
    v = torch.randn(kv_heads * HEAD_DIM, hidden, generator=gen)
    o = torch.randn(hidden, q_heads * HEAD_DIM, generator=gen)

    qkv_loader = loaders.padded_qkv_weight_loader(2, 1, 2, HEAD_DIM, PADDED)
    o_loader = loaders.padded_o_proj_weight_loader(2, HEAD_DIM, PADDED)
    for rank in range(tp):
        fused = qkv_loader.transform([_Slice(q), _Slice(k), _Slice(v)], rank)
        assert fused.shape == (hidden, 4 * PADDED)
        rows = fused.T
        expect_q = loaders.pad_head_dim(
            q[2 * rank * HEAD_DIM : (2 * rank + 2) * HEAD_DIM], HEAD_DIM, PADDED
        )
        kv = rank // 2
        expect_k = loaders.pad_head_dim(
            k[kv * HEAD_DIM : (kv + 1) * HEAD_DIM], HEAD_DIM, PADDED
        )
        expect_v = loaders.pad_head_dim(
            v[kv * HEAD_DIM : (kv + 1) * HEAD_DIM], HEAD_DIM, PADDED
        )
        assert torch.equal(rows[: 2 * PADDED], expect_q)
        assert torch.equal(rows[2 * PADDED : 3 * PADDED], expect_k)
        assert torch.equal(rows[3 * PADDED :], expect_v)

        o_rank = o_loader.transform([_Slice(o)], rank)
        expect_o = loaders.pad_head_dim(
            o[:, 2 * rank * HEAD_DIM : (2 * rank + 2) * HEAD_DIM].T.contiguous(),
            HEAD_DIM,
            PADDED,
        )
        assert torch.equal(o_rank, expect_o)


def test_vision_qkv_loaders_take_each_part():
    """The vision QKV loaders take the heads of the rank from Q, K and V."""
    loaders = _local_src.load("weight_loaders")
    hidden, heads_per_rank, head_dim = 64, 2, 16
    w = torch.randn(3 * hidden, hidden)
    b = torch.randn(3 * hidden)
    width = heads_per_rank * head_dim
    w_loader = loaders.vis_qkv_weight_loader(heads_per_rank, head_dim, hidden)
    b_loader = loaders.vis_qkv_bias_loader(heads_per_rank, head_dim, hidden)
    for rank in range(hidden // width):
        cols = w_loader.transform([_Slice(w)], rank)
        bias = b_loader.transform([_Slice(b)], rank)
        for part in range(3):
            start = part * hidden + rank * width
            assert torch.equal(
                cols[:, part * width : (part + 1) * width].T, w[start : start + width]
            )
            assert torch.equal(
                bias[part * width : (part + 1) * width], b[start : start + width]
            )


def test_patch_embedding_matmul_equals_conv():
    """unfold + matmul with the loaded weight equals the checkpoint's Conv2d."""
    loaders = _local_src.load("weight_loaders")
    vision = _local_src.load("vision_encoder")
    gen = torch.Generator().manual_seed(2)
    weight = torch.randn(32, 3, 14, 14, generator=gen)
    bias = torch.randn(32, generator=gen)
    pixels = torch.randn(2, 3, 56, 56, generator=gen)

    matmul_weight = loaders.patch_embedding_weight_loader().transform(
        [_Slice(weight)], 0
    )
    patches = vision.unfold_pixel_values(pixels, 14)
    assert patches.shape == (2, 16, 588)
    ours = patches @ matmul_weight + bias
    conv = F.conv2d(pixels, weight, bias, stride=14).flatten(2).transpose(1, 2)
    torch.testing.assert_close(ours, conv, rtol=1e-4, atol=1e-4)


def test_pixel_shuffle_equals_checkpoint_shuffle():
    """``pixel_shuffle_v2`` on flat tokens equals the checkpoint's 4D shuffle."""
    vision = _local_src.load("vision_encoder")
    x = torch.randn(3, 64, 8)
    ours = vision.pixel_shuffle_v2(x, 2)
    ref = _reference.pixel_shuffle_v2(x.reshape(3, 8, 8, 8), 0.5).reshape(3, 16, 32)
    assert torch.equal(ours, ref)
    assert vision.padded_tile_seq_len(1024) == 1152


def test_flatten_leading_loader_checks_shape():
    """The class and position embeddings drop the leading unit dims."""
    loaders = _local_src.load("weight_loaders")
    pos = torch.randn(1, 1025, 8)
    out = loaders.flatten_leading_loader((1025, 8)).transform([_Slice(pos)], 0)
    assert torch.equal(out, pos.reshape(1025, 8))
    with pytest.raises(ValueError, match="does not match"):
        loaders.flatten_leading_loader((577, 8)).transform([_Slice(pos)], 0)


def test_mlp_fp32_out_torch_path():
    """The torch path multiplies the down projection in fp32."""
    mlp = _local_src.load("mlp_fp32_out")
    gen = torch.Generator().manual_seed(3)
    hidden = torch.randn(5, 256, generator=gen).to(torch.bfloat16)
    gate = (torch.randn(256, 96, generator=gen) * 0.05).to(torch.bfloat16)
    up = (torch.randn(256, 96, generator=gen) * 0.05).to(torch.bfloat16)
    down = (torch.randn(96, 256, generator=gen) * 0.05).to(torch.bfloat16)

    out = mlp.mlp_fp32_out(hidden, gate, up, down)
    assert out.dtype == torch.float32 and out.shape == (5, 256)
    activated = F.silu(hidden @ gate) * (hidden @ up)
    expect = activated.float() @ down.float()
    assert torch.equal(out, expect)
    # The BF16 down projection rounds the output, the fp32 one does not.
    assert not torch.equal(out, (activated @ down).float())
    assert mlp._drop_pad_rows(torch.zeros(4, 8), 1).shape == (3, 8)
    assert mlp._drop_pad_rows(out, 0) is out
