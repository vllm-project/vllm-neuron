# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight-loader math, the vision MLP activation and the encoder buckets. CPU only.

These tests check:

1. The fused CLIP QKV weight and bias loaders give each TP rank the Q, K and V
   rows of its heads, in the ``[Q_r | K_r | V_r]`` layout.
2. The patch-embedding loader and the patchify order reproduce the CLIP
   ``Conv2d`` patch embedding.
3. The torch side of the vision MLP applies ``quick_gelu`` (the activation of
   the NKI kernel for ``ActFnType.Swish``), and matches the HF CLIP MLP after
   its LayerNorm.
4. ``select_encoder_blocks`` picks the block count of the compiled encoder
   graph for a number of image tokens.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/unit -v
"""

import llava_test_utils as utils
import pytest
import torch
import torch.nn.functional as F
from _local_src import src_module


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_clip_qkv_loaders_match_reference(world_size):
    loaders = src_module("weight_loaders")

    torch.manual_seed(42)
    heads, head_dim = 16, 64
    hidden = heads * head_dim
    # Use float64. In fp32, the fused matmul and F.linear round differently.
    q, k, v = (torch.randn(hidden, hidden, dtype=torch.float64) for _ in range(3))
    qb, kb, vb = (torch.randn(hidden, dtype=torch.float64) for _ in range(3))
    x = torch.randn(5, hidden, dtype=torch.float64)
    hpr = heads // world_size
    hd = hpr * head_dim
    w_loader = loaders.clip_qkv_weight_loader(hpr, head_dim)
    b_loader = loaders.clip_qkv_bias_loader(hpr, head_dim)
    for rank in range(world_size):
        w = w_loader.load([q, k, v], rank)
        b = b_loader.load([qb, kb, vb], rank)
        assert w.shape == (hidden, 3 * hd)
        out = x @ w + b
        sl = slice(rank * hd, (rank + 1) * hd)
        torch.testing.assert_close(out[:, :hd], F.linear(x, q[sl], qb[sl]))
        torch.testing.assert_close(out[:, hd : 2 * hd], F.linear(x, k[sl], kb[sl]))
        torch.testing.assert_close(out[:, 2 * hd :], F.linear(x, v[sl], vb[sl]))


def test_qkv_loader_rejects_wrong_slice_count():
    loaders = src_module("weight_loaders")

    with pytest.raises(ValueError, match="received 2 slices"):
        loaders.clip_qkv_weight_loader(2, 64).load(
            [torch.zeros(128, 128), torch.zeros(128, 128)], 0
        )


def test_patchify_and_patch_embed_match_conv2d():
    loaders = src_module("weight_loaders")

    torch.manual_seed(42)
    weight = torch.randn(1024, 3, 14, 14, dtype=torch.float64)
    pixels = torch.randn(2, 3, 336, 336, dtype=torch.float64)
    ref = F.conv2d(pixels, weight, stride=14).flatten(2).transpose(1, 2)
    w = loaders.clip_patch_embed_loader().load([weight], 0)
    assert w.shape == (3 * 14 * 14, 1024)
    out = utils.patchify(pixels, 14) @ w
    assert out.shape == (2, utils.NUM_IMAGE_TOKENS, 1024)
    torch.testing.assert_close(out, ref)


def test_swish_activation_is_quick_gelu():
    """The torch activation for ``Swish`` is ``quick_gelu``, not SiLU."""
    from nkilib.core.utils.common_types import ActFnType
    from transformers.activations import QuickGELUActivation

    activation = src_module("activation")

    torch.manual_seed(42)
    x = torch.randn(1000) * 4
    swish = activation._get_activation_fn(ActFnType.Swish)
    torch.testing.assert_close(swish(x), QuickGELUActivation()(x))
    assert not torch.allclose(swish(x), F.silu(x))
    torch.testing.assert_close(
        activation._get_activation_fn(ActFnType.SiLU)(x), F.silu(x)
    )


def test_vision_mlp_matches_hf_clip_mlp():
    """On CPU, ``vision_mlp`` takes its torch path and matches HF CLIP in FP32."""
    from transformers import CLIPVisionConfig
    from transformers.models.clip.modeling_clip import CLIPMLP

    activation = src_module("activation")

    torch.manual_seed(42)
    hidden, inter = 128, 256
    config = CLIPVisionConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_attention_heads=4,
        hidden_act="quick_gelu",
    )
    mlp = CLIPMLP(config).eval()
    norm = torch.nn.LayerNorm(hidden, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.1 * torch.randn(hidden))
        norm.bias.copy_(0.1 * torch.randn(hidden))
    x = torch.randn(10, hidden)
    with torch.no_grad():
        ref = mlp(norm(x)) - mlp.fc2.bias
        out = activation.vision_mlp(
            x,
            norm.weight,
            norm.bias,
            norm.eps,
            mlp.fc1.weight.T.contiguous(),
            mlp.fc1.bias,
            mlp.fc2.weight.T.contiguous(),
        )
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_select_encoder_blocks():
    select = src_module("model").select_encoder_blocks

    # One 576-token bucket at encoder DP 16 compiles 16 blocks.
    assert select(576, [576], 576, 16) == 16
    assert select(576, [576, 2304], 576, 1) == 1
    assert select(1152, [576, 2304], 576, 1) == 4
    assert select(1152, [2304, 576], 576, 2) == 4
    with pytest.raises(ValueError, match="largest encoder bucket"):
        select(1152, [576], 576, 1)
