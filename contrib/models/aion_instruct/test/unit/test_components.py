# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of the Aion Instruct model against HF. CPU only.

The references are the transformers Qwen3 classes (``modeling_qwen3``), which
the checkpoint's modeling code matches layer for layer, with one RoPE for
each layer type (``test/aion_instruct_reference.py``).

1. ``test_yarn_parameters_match_hf``: the YaRN inverse frequencies and the
   attention factor of the pinned config, against
   ``_compute_yarn_parameters`` of transformers.
2. ``test_rotary_matches_hf``: the RoPE table of each layer type of the pinned
   config at positions up to 32,767, against ``Qwen3RotaryEmbedding``, in fp32
   and after the cast to BF16.
3. ``test_rms_norm_matches_hf``: the RMSNorm cast order, against
   ``Qwen3RMSNorm``.
4. ``test_decoder_layer_prefill_matches_hf``: one sliding layer and one full
   layer of the tiny config, prefill of 384 tokens with a 256-token window,
   against the reference decoder layer with the HF mask (three-way: HF FP32,
   HF BF16 and this model in BF16, through the CPU paths of the kernels).
5. ``test_prefill_kv_write_padding_slot``: a padding slot (``-1``) in the
   prefill ``slot_mapping`` does not write into the last cache block.
6. ``test_mlp_chunk_layout``: the prefill MLP chunks of the TP degrees.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/aion_instruct/test/unit/test_components.py -v
"""

import copy
import importlib.util
import math
import pathlib
import sys

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_aion_instruct_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("aion_instruct_test_utils")
tiny = _local_src.helper("aion_instruct_tiny")
reference = _local_src.helper("aion_instruct_reference")
model_module = _local_src.load("model")
AionInstructConfig = _local_src.load("config").AionInstructConfig

BLOCK_SIZE = 32
PREFILL_LEN = 384
LAYER_TYPES = ("full_attention", "sliding_attention")


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


@pytest.fixture
def tp1(monkeypatch):
    monkeypatch.setattr(model_module, "get_tp_group", lambda: FakeTPGroup())


def test_yarn_parameters_match_hf():
    from transformers.modeling_rope_utils import _compute_yarn_parameters

    pinned = copy.deepcopy(utils.PINNED_CONFIG)
    params = pinned["rope_parameters"]["full_attention"]
    hf_inv_freq, hf_factor = _compute_yarn_parameters(
        reference.qwen3_config(pinned, params)
    )
    factor, low, high, attention_factor = model_module.yarn_parameters(
        params, pinned["head_dim"], pinned["max_position_embeddings"]
    )
    assert factor == 16.0
    assert attention_factor == hf_factor == 0.1 * math.log(16.0) + 1.0
    # The ramp runs from frequency 14 to frequency 36 of the 64.
    assert (low, high) == (14.0, 36.0)
    rotary = model_module.AionInstructRotaryEmbedding(
        AionInstructConfig.from_configs(pinned), "full_attention"
    )
    inv_freq = rotary.compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv_freq, hf_inv_freq, rtol=0, atol=0)


@pytest.mark.parametrize("layer_type", LAYER_TYPES)
def test_rotary_matches_hf(layer_type):
    pinned = copy.deepcopy(utils.PINNED_CONFIG)
    cfg = AionInstructConfig.from_configs(pinned)
    ours = model_module.AionInstructRotaryEmbedding(cfg, layer_type)
    hf = reference.rotary_embeddings(pinned)[layer_type]
    positions = torch.tensor(
        [0, 1, 17, 2047, 2048, 2049, 4095, 4096, 8191, 16000, 32767]
    )
    for dtype in (torch.float32, torch.bfloat16):
        cos, sin = ours(positions, dtype=dtype)
        x = torch.zeros(1, positions.numel(), 128, dtype=dtype)
        hf_cos, hf_sin = hf(x, positions[None])
        assert hf_cos.dtype == dtype
        # HF repeats the 64 frequencies over the two halves of the head.
        torch.testing.assert_close(cos, hf_cos[0, :, :64], rtol=0, atol=0)
        torch.testing.assert_close(sin, hf_sin[0, :, :64], rtol=0, atol=0)
        torch.testing.assert_close(hf_cos[0, :, 64:], hf_cos[0, :, :64])
    # YaRN scales cos and sin by the attention factor on the full layers only.
    expected = 0.1 * math.log(16.0) + 1.0 if layer_type == "full_attention" else 1.0
    assert ours.attention_scaling == pytest.approx(expected)
    torch.testing.assert_close(
        ours.cos_half[0], torch.full((64,), expected), rtol=1e-6, atol=1e-6
    )


def test_rms_norm_matches_hf():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    gen = torch.Generator().manual_seed(3)
    weight = 1.0 + 0.1 * torch.randn(256, generator=gen)
    x = (4.0 * torch.randn(7, 256, generator=gen)).to(torch.bfloat16)
    ours = model_module.AionInstructRMSNorm(256, 1e-6, torch.bfloat16)
    hf = Qwen3RMSNorm(256, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        ours.weight.copy_(weight)
        hf.weight.copy_(weight)
    torch.testing.assert_close(ours(x), hf(x), rtol=0, atol=0)


def _layer_metadata(layer_idx: int, num_tokens: int, slot_mapping=None) -> dict:
    if slot_mapping is None:
        # Block 0 is the null block; the prompt starts at block 1.
        slot_mapping = torch.arange(num_tokens) + BLOCK_SIZE
    num_blocks = num_tokens // BLOCK_SIZE + 1
    return {
        f"layers.{layer_idx}.self_attn": {
            "max_query_len": num_tokens,
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(1, num_blocks + 1)[None],
        }
    }


def _copy_hf_layer(ours, hf) -> None:
    """Copy the weights of an HF decoder layer into this model's layer."""
    with torch.no_grad():
        attn = hf.self_attn
        qkv = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]).T
        ours.self_attn.qkv_proj_weight.copy_(qkv)
        ours.self_attn.o_proj_weight.copy_(attn.o_proj.weight.T)
        ours.self_attn.q_norm.weight.copy_(attn.q_norm.weight)
        ours.self_attn.k_norm.weight.copy_(attn.k_norm.weight)
        ours.input_layernorm.weight.copy_(hf.input_layernorm.weight)
        ours.post_attention_layernorm.weight.copy_(hf.post_attention_layernorm.weight)
        mlp = hf.mlp
        ours.mlp.gate_proj_weight.copy_(mlp.gate_proj.weight.T[None])
        ours.mlp.up_proj_weight.copy_(mlp.up_proj.weight.T[None])
        ours.mlp.down_proj_weight.copy_(mlp.down_proj.weight.T[None])


def _hf_mask(hf_cfg, x, positions, sliding: bool):
    """Return the 4D additive mask that the HF model gives the layer."""
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    fn = create_sliding_window_causal_mask if sliding else create_causal_mask
    return fn(
        config=hf_cfg,
        inputs_embeds=x,
        attention_mask=None,
        past_key_values=None,
        position_ids=positions,
        allow_is_causal_skip=False,
    )


def _hf_layer_forward(layer, rotary, hf_cfg, hidden, sliding, dtype):
    layer = copy.deepcopy(layer).to(dtype)
    x = hidden.to(dtype)[None]
    positions = torch.arange(hidden.shape[0])[None]
    position_embeddings = rotary(x, positions)
    mask = _hf_mask(hf_cfg, x, positions, sliding)
    with torch.no_grad():
        out = layer(
            x,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=position_embeddings,
        )
    out = out[0] if isinstance(out, tuple) else out
    return out[0].float()


@pytest.mark.parametrize("layer_idx", [0, 1], ids=["sliding_layer0", "full_layer1"])
def test_decoder_layer_prefill_matches_hf(tp1, layer_idx):
    config_dict = tiny.tiny_config_dict()
    hf_cfg = reference.qwen3_config(config_dict)
    cfg = AionInstructConfig.from_configs(config_dict, NeuronConfig())
    sliding = cfg.is_sliding_layer(layer_idx)
    assert sliding == (layer_idx == 0)
    layer_type = cfg.layer_types[layer_idx]

    hf_layer = reference.decoder_layer_class()(hf_cfg, layer_idx).float().eval()
    tiny.random_weights(hf_layer, seed=layer_idx)
    layer = model_module.AionInstructDecoderLayer(cfg, layer_idx)
    _copy_hf_layer(layer, copy.deepcopy(hf_layer).to(torch.bfloat16))
    attn = layer.self_attn
    assert attn.sliding_window == (tiny.SLIDING_WINDOW if sliding else None)
    num_blocks = PREFILL_LEN // BLOCK_SIZE + 2
    attn.k_cache = torch.zeros(
        num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim
    ).to(torch.bfloat16)
    attn.v_cache = torch.zeros_like(attn.k_cache)

    gen = torch.Generator().manual_seed(1)
    hidden = torch.randn(PREFILL_LEN, cfg.hidden_size, generator=gen)
    rotary = model_module.AionInstructRotaryEmbedding(cfg, layer_type)
    positions = torch.arange(PREFILL_LEN, dtype=torch.int32)
    cos, sin = rotary(positions, dtype=torch.bfloat16)
    with torch.no_grad():
        ours = layer(
            hidden.to(torch.bfloat16),
            positions=positions,
            position_embeddings=(cos, sin),
            attn_metadata=_layer_metadata(layer_idx, PREFILL_LEN),
        ).float()

    hf_rotary = reference.RopeByLayerType(config_dict)
    args = (hf_layer, hf_rotary, hf_cfg, hidden, sliding)
    ref_fp32 = _hf_layer_forward(*args, torch.float32)
    ref_bf16 = _hf_layer_forward(*args, torch.bfloat16)
    # The window must matter at this length: without it the output differs.
    if sliding:
        no_window = _hf_layer_forward(
            hf_layer, hf_rotary, hf_cfg, hidden, False, torch.float32
        )
        window = tiny.SLIDING_WINDOW
        assert (no_window[window:] - ref_fp32[window:]).abs().max() > 1e-3
        torch.testing.assert_close(no_window[:window], ref_fp32[:window])
    assert_close_three_way(ref_fp32, ref_bf16, ours, name=f"layer{layer_idx}")

    # The prompt K/V are in the cache blocks 1 to 12; the null block and the
    # spare block stay empty.
    assert torch.count_nonzero(attn.k_cache[1 : PREFILL_LEN // BLOCK_SIZE + 1]) > 0
    assert torch.count_nonzero(attn.k_cache[0]) == 0
    assert torch.count_nonzero(attn.k_cache[num_blocks - 1]) == 0


def test_layer_types_use_their_own_rope():
    """The YaRN table of the full layers and the default table differ."""
    cfg = AionInstructConfig.from_configs(tiny.tiny_config_dict())
    positions = torch.arange(1, 1024)
    full = model_module.AionInstructRotaryEmbedding(cfg, "full_attention")
    sliding = model_module.AionInstructRotaryEmbedding(cfg, "sliding_attention")
    assert full.rope_type == "yarn" and sliding.rope_type == "default"
    full_cos, _ = full(positions, dtype=torch.float32)
    sliding_cos, _ = sliding(positions, dtype=torch.float32)
    assert (full_cos - sliding_cos).abs().max() > 0.1


def test_prefill_kv_write_padding_slot(tp1):
    """A ``-1`` slot goes to the null block, not to the last block of the cache.

    ``-1 // block_size`` is ``-1``, which indexes the last block. The model
    derives the cache coordinates with ``paged_slot_indices``, which sends a
    padding slot to the null block of the scheduler.
    """
    cfg = AionInstructConfig.from_configs(tiny.tiny_config_dict(), NeuronConfig())
    attn = model_module.AionInstructAttention(cfg, layer_idx=0)
    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        attn.qkv_proj_weight.copy_(
            0.02 * torch.randn(attn.qkv_proj_weight.shape, generator=gen)
        )
        attn.o_proj_weight.copy_(
            0.02 * torch.randn(attn.o_proj_weight.shape, generator=gen)
        )
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
    num_blocks, sentinel = 4, 7.0
    attn.k_cache = torch.zeros(num_blocks, 2, BLOCK_SIZE, attn.head_dim).to(
        torch.bfloat16
    )
    attn.v_cache = torch.zeros_like(attn.k_cache)
    attn.k_cache[-1] = sentinel
    attn.v_cache[-1] = sentinel

    # 40 real tokens in blocks 1 and 2, then 24 padding slots.
    num_tokens = 64
    slot_mapping = torch.full((num_tokens,), -1)
    slot_mapping[:40] = torch.arange(40) + BLOCK_SIZE
    hidden = torch.randn(num_tokens, cfg.hidden_size, generator=gen).to(torch.bfloat16)
    rotary = model_module.AionInstructRotaryEmbedding(cfg, "sliding_attention")
    positions = torch.arange(num_tokens, dtype=torch.int32)
    cos, sin = rotary(positions, dtype=torch.bfloat16)
    with torch.no_grad():
        attn.forward_prefill(
            hidden,
            positions,
            (cos, sin),
            _layer_metadata(0, num_tokens, slot_mapping),
        )
    assert torch.all(attn.k_cache[-1] == sentinel)
    assert torch.all(attn.v_cache[-1] == sentinel)
    assert torch.count_nonzero(attn.k_cache[1]) > 0
    assert torch.count_nonzero(attn.k_cache[2, :, :8]) > 0
    assert torch.count_nonzero(attn.k_cache[2, :, 8:]) == 0


@pytest.mark.parametrize(
    "tp, expected", [(1, (2, 4096)), (2, (1, 4096)), (4, (1, 2048)), (8, (1, 1024))]
)
def test_mlp_chunk_layout(tp, expected):
    """Each prefill MLP chunk has at most 4,096 intermediate columns."""
    assert model_module.mlp_chunk_layout(8192 // tp) == expected
