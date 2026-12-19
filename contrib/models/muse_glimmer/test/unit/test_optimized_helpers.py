# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the optimized Muse-Glimmer helpers (no device needed).

Covers the pieces the tiny end-to-end test does not reach directly: the FP8
weight quantization and ROW MLP fallback, the FP8 activation row
quantization, the FP8 KV scale handling, and the encoder-cache layout hooks.
"""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from muse_glimmer_neuron.optimized import fp8, fp8_ops, kv_fp8
from muse_glimmer_neuron.optimized.factory import (
    MuseGlimmerForConditionalGeneration as OptFactory,
)
from vllm_neuron.model.neuron_config import EncoderNeuronConfig

FP8_MAX = 448.0


def _hf_config():
    return SimpleNamespace(vision_config=SimpleNamespace(merge_size=2))


def _enc(attn=4096, buckets=(1024, 2048, 3072, 4096)):
    return EncoderNeuronConfig(
        encoder_attention_block_size=attn, num_encoder_input_buckets=list(buckets)
    )


# -- FP8 weights ---------------------------------------------------------------


def test_weight_quantization_round_trip():
    torch.manual_seed(0)
    w = torch.randn(256, 384) * 0.05
    q, s = fp8.quantize_per_out_channel(w)
    assert q.dtype == torch.float8_e4m3fn and q.shape == w.shape
    back = fp8.dequant(q, s, torch.float32)
    # e4m3 has 3 mantissa bits: per-element relative error below 2**-4 of the row max.
    rel = (back - w).abs() / w.abs().amax(dim=0, keepdim=True)
    assert float(rel.max()) < 2**-4


def test_row_quant_layout_and_dequant():
    torch.manual_seed(1)
    x = torch.randn(40, 128).to(torch.bfloat16)
    packed = fp8_ops._torch_row_quant(x)
    assert packed.shape == (40, 128 + 4) and packed.dtype == torch.float8_e4m3fn
    u = packed.view(torch.uint8)
    data = u[:, :128].contiguous().view(torch.float8_e4m3fn).float()
    scale = u[:, 128:].contiguous().view(torch.float32)
    assert torch.allclose(scale.squeeze(1), x.float().abs().amax(dim=1) / FP8_MAX)
    back = data * scale
    assert (
        float(
            ((back - x.float()).abs() / x.float().abs().amax(dim=1, keepdim=True)).max()
        )
        < 2**-4
    )


def test_row_mlp_fallback_matches_dequantized_reference():
    torch.manual_seed(2)
    T, H, inter = 24, 128, 256

    def q(w):
        s = w.abs().amax(0, keepdim=True) / FP8_MAX
        return (w / s).to(torch.float8_e4m3fn), s.expand(128, -1).contiguous().float()

    x = torch.randn(T, H).to(torch.bfloat16)
    g, gs = q(torch.randn(H, inter) * 0.05)
    up, us = q(torch.randn(H, inter) * 0.05)
    d, ds = q(torch.randn(inter, H) * 0.05)
    out = fp8_ops.row_mlp(x, g, up, d, gs, us, ds, output_dtype="bfloat16")

    def dq(w, s):
        return w.float() * s[0:1]

    xf = x.float()
    ref = (torch.nn.functional.silu(xf @ dq(g, gs)) * (xf @ dq(up, us))) @ dq(d, ds)
    assert out.shape == (T, H) and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    # A ROW-packed input (quantized activations) gives the same result within FP8 noise.
    out_packed = fp8_ops.row_mlp(
        fp8_ops._torch_row_quant(x), g, up, d, gs, us, ds, output_dtype="bfloat16"
    )
    torch.testing.assert_close(out_packed.float(), ref, rtol=0.1, atol=0.1)


def test_fp8_modules_accepts_only_mlp(monkeypatch):
    monkeypatch.setenv("MUSE_GLIMMER_FP8", "mlp")
    assert fp8.fp8_modules() == frozenset({"mlp"})
    monkeypatch.setenv("MUSE_GLIMMER_FP8", "attn")
    with pytest.raises(ValueError):
        fp8.fp8_modules()


# -- FP8 KV cache ---------------------------------------------------------------


def test_k_scale_is_the_analytic_bound():
    # |k| <= sqrt(head_dim) after the weightless Q/K norm; the dequant scale maps that to FP8 max.
    assert math.isclose(
        kv_fp8.k_dequant_scale(128) * kv_fp8.fp8_max(),
        kv_fp8.K_MARGIN * math.sqrt(128),
    )


def test_v_scales_file(tmp_path, monkeypatch):
    path = tmp_path / "kv_scales.json"
    path.write_text(json.dumps({"layers": [{"v_absmax": 2.0}, {"v_absmax": 5.5}]}))
    monkeypatch.setenv("MUSE_GLIMMER_KV_SCALES", str(path))
    assert kv_fp8.load_v_absmax(2) == [2.0, 5.5]
    with pytest.raises(ValueError):
        kv_fp8.load_v_absmax(3)


def test_quantize_clamps_to_fp8_range():
    x = torch.tensor([[1.0, -1000.0, 1000.0]])
    q = kv_fp8.quantize(x, torch.tensor([[1.0]]), torch.float8_e4m3fn)
    assert float(q.float().abs().max()) <= kv_fp8.fp8_max()


# -- encoder-cache layout ------------------------------------------------------------


def test_encoder_cache_block_defaults_to_one_token(monkeypatch):
    monkeypatch.delenv("MUSE_GLIMMER_ENC_CACHE_BLOCK", raising=False)
    assert OptFactory.get_encoder_cache_block_size(_hf_config(), _enc()) == 1
    # One block per merged token: a request holds at most the largest bucket's tokens.
    assert (
        OptFactory.get_max_encoder_blocks_per_request(_hf_config(), _enc()) == 4096 // 4
    )
    # Block 1 pads nothing: the cache needs exactly the token budget.
    assert (
        OptFactory.get_encoder_cache_blocks_needed(_hf_config(), _enc(), 8192) == 8192
    )


def test_encoder_cache_block_override(monkeypatch):
    monkeypatch.setenv("MUSE_GLIMMER_ENC_CACHE_BLOCK", "128")
    assert OptFactory.get_encoder_cache_block_size(_hf_config(), _enc()) == 128
    assert OptFactory.get_max_encoder_blocks_per_request(_hf_config(), _enc()) == 8
    # Items pad their last block: twice the token budget in blocks.
    assert OptFactory.get_encoder_cache_blocks_needed(_hf_config(), _enc(), 8192) == 128
    monkeypatch.setenv("MUSE_GLIMMER_ENC_CACHE_BLOCK", "100")
    with pytest.raises(ValueError):
        OptFactory.get_encoder_cache_block_size(_hf_config(), _enc())


def test_merge_factor_and_embed_budget():
    assert OptFactory.get_vision_token_merge_factor(_hf_config()) == 4
    assert OptFactory.get_max_encoder_embed_budget(_hf_config(), _enc()) == 1024


def test_swa_model_trim_gathers_the_window(monkeypatch):
    import torch

    from muse_glimmer_neuron.optimized import model_bf16 as mb

    monkeypatch.setenv(mb.SWA_MODEL_TRIM_ENV, "3072")
    table = torch.arange(2 * 128, dtype=torch.int32).view(
        2, 128
    )  # 4096 tokens at block 32
    pos = torch.tensor([[100.0], [4000.0]])
    meta = {}
    out, off = mb._trim_swa_decode_table(meta, table, pos, 2, 1, 32, 2048)
    assert out.shape == (2, 96)
    # 68 window blocks (2048 / 32 + 1, rounded up to 4), then the DMA-skip sentinel.
    assert out[0, :68].tolist() == list(range(68)) and out[0, 68:].eq(-1).all()
    start = 4000 // 32 - 67
    assert out[1, :68].tolist() == list(range(128 + start, 128 + start + 68))
    assert off.tolist() == [0, start * 32]
    assert (
        mb._trim_swa_decode_table(meta, table, pos, 2, 1, 32, 2048)[0] is out
    )  # cached per step
    monkeypatch.setenv(mb.SWA_MODEL_TRIM_ENV, "0")
    assert mb._trim_swa_decode_table({}, table, pos, 2, 1, 32, 2048)[1] is None
