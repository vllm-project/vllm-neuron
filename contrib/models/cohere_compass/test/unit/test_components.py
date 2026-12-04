# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of the Cohere Compass text decoder against HF. CPU only.

The references are the transformers Cohere Compass classes
(``modeling_cohere_compass``).

1. ``test_inv_freq_matches_hf``: the pre-rotated M-RoPE frequencies of the
   pinned config, against ``CohereCompassRotaryEmbedding``.
2. ``test_rotary_matches_hf``: cos and sin at text positions up to 12,000
   (the three M-RoPE rows equal), against the HF M-RoPE with its section
   recomposition.
3. ``test_layer_norm_matches_hf``: the FP32 LayerNorm without bias, against
   ``CohereCompassLayerNorm``.
4. ``test_decoder_layer_prefill_matches_hf``: one sliding layer (M-RoPE and a
   256-token window) and one full layer (NoPE) of the tiny config, prefill of
   384 tokens, against ``CohereCompassDecoderLayer`` with the HF mask
   (three-way: HF FP32, HF BF16 and this model in BF16, through the CPU paths
   of the kernels).
5. ``test_prefill_kv_write_padding_slot``: a padding slot (``-1``) in the
   prefill ``slot_mapping`` does not write into the last cache block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/cohere_compass/test/unit/test_components.py -v
"""

import copy
import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_cohere_compass_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("cohere_compass_test_utils")
tiny = _local_src.helper("cohere_compass_tiny")
model_module = _local_src.load("model")
CohereCompassTextConfig = _local_src.load("config").CohereCompassTextConfig

BLOCK_SIZE = 32
PREFILL_LEN = 384


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


@pytest.fixture
def tp1(monkeypatch):
    monkeypatch.setattr(model_module, "get_tp_group", lambda: FakeTPGroup())


def _hf_text_config(text: dict):
    from transformers import CohereCompassTextConfig as HFTextConfig

    cfg = HFTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    return cfg


def _text_positions(positions: torch.Tensor) -> torch.Tensor:
    """HF M-RoPE positions ``[3, 1, T]`` of a text prompt: three equal rows."""
    return positions[None, None].expand(3, 1, -1)


def test_inv_freq_matches_hf():
    from transformers.models.cohere_compass.modeling_cohere_compass import (
        CohereCompassRotaryEmbedding,
    )

    text = copy.deepcopy(utils.PINNED_TEXT_CONFIG)
    hf_inv_freq, scaling = CohereCompassRotaryEmbedding.compute_default_rope_parameters(
        _hf_text_config(text), layer_type="sliding_attention"
    )
    assert scaling == 1.0
    ours = model_module.cohere_compass_inv_freq(128, 50000.0, [24, 20, 20])
    torch.testing.assert_close(ours, hf_inv_freq, rtol=0, atol=0)
    # The pre-rotation changes the order of the first 44 frequencies.
    plain = 1.0 / (50000.0 ** (torch.arange(0, 128, 2).float() / 128))
    assert not torch.equal(ours, plain)
    torch.testing.assert_close(ours.sort().values, plain.sort().values)


def test_rotary_matches_hf():
    from transformers.models.cohere_compass.modeling_cohere_compass import (
        CohereCompassRotaryEmbedding,
    )

    text = copy.deepcopy(utils.PINNED_TEXT_CONFIG)
    ours = model_module.CohereCompassRotaryEmbedding(
        CohereCompassTextConfig.from_configs(text)
    )
    hf = CohereCompassRotaryEmbedding(_hf_text_config(text))
    positions = torch.tensor([0, 1, 17, 4095, 4096, 4097, 8191, 8192, 12000])
    cos, sin = ours(positions, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.zeros(1, positions.numel(), 128)
    hf_cos, hf_sin = hf(x, _text_positions(positions), layer_type="sliding_attention")
    # HF repeats the 64 frequencies over the two halves of the head.
    torch.testing.assert_close(cos, hf_cos[0, :, :64], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, hf_sin[0, :, :64], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hf_cos[0, :, 64:], hf_cos[0, :, :64])


def test_layer_norm_matches_hf():
    from transformers.models.cohere_compass.modeling_cohere_compass import (
        CohereCompassLayerNorm,
    )

    gen = torch.Generator().manual_seed(3)
    weight = 1.0 + 0.1 * torch.randn(256, generator=gen)
    x = (4.0 * torch.randn(7, 256, generator=gen) + 1.5).to(torch.bfloat16)
    ours = model_module.CohereCompassLayerNorm(256, 1e-5, torch.bfloat16)
    hf = CohereCompassLayerNorm(256, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        ours.weight.copy_(weight)
        hf.weight.copy_(weight)
    torch.testing.assert_close(ours(x), hf(x), rtol=0, atol=0)
    # The norm subtracts the mean: a constant shift of the input changes nothing.
    torch.testing.assert_close(ours(x.float() + 3.0), ours(x.float()))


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
        ours.input_layernorm.weight.copy_(hf.input_layernorm.weight)
        mlp = hf.mlp
        ours.mlp.gate_proj_weight.copy_(mlp.gate_proj.weight.T)
        ours.mlp.up_proj_weight.copy_(mlp.up_proj.weight.T)
        ours.mlp.down_proj_weight.copy_(mlp.down_proj.weight.T)


def _hf_mask(seq_len: int, sliding_window: int | None) -> torch.Tensor:
    """Return the ``[1, 1, S, S]`` additive mask of a causal or sliding layer.

    A sliding layer lets query ``q`` see key ``k`` when ``0 <= q - k < W``.
    """
    q = torch.arange(seq_len)[:, None]
    k = torch.arange(seq_len)[None, :]
    allowed = k <= q
    if sliding_window is not None:
        allowed = allowed & ((q - k) < sliding_window)
    mask = torch.zeros(seq_len, seq_len)
    mask.masked_fill_(~allowed, torch.finfo(torch.float32).min)
    return mask[None, None]


def _hf_layer_forward(layer, rotary, hidden, sliding_window, use_rope, dtype):
    layer = copy.deepcopy(layer).to(dtype)
    x = hidden.to(dtype)[None]
    position_embeddings = None
    if use_rope:
        positions = _text_positions(torch.arange(hidden.shape[0]))
        cos, sin = rotary(x, positions, layer_type="sliding_attention")
        position_embeddings = (cos.to(dtype), sin.to(dtype))
    mask = _hf_mask(hidden.shape[0], sliding_window).to(dtype)
    with torch.no_grad():
        out = layer(
            x,
            attention_mask=mask,
            position_embeddings=position_embeddings,
        )
    out = out[0] if isinstance(out, tuple) else out
    return out[0].float()


@pytest.mark.parametrize("layer_idx", [0, 3], ids=["sliding_layer0", "full_layer3"])
def test_decoder_layer_prefill_matches_hf(tp1, layer_idx):
    from transformers.models.cohere_compass.modeling_cohere_compass import (
        CohereCompassDecoderLayer,
        CohereCompassRotaryEmbedding,
    )

    text = tiny.tiny_config_dict()["text_config"]
    hf_cfg = _hf_text_config(text)
    cfg = CohereCompassTextConfig.from_configs(text, NeuronConfig())
    is_sliding = layer_idx == 0
    assert cfg.is_sliding_layer(layer_idx) == is_sliding
    assert cfg.uses_rope(layer_idx) == is_sliding

    torch.manual_seed(0)
    hf_layer = CohereCompassDecoderLayer(hf_cfg, layer_idx).float().eval()
    with torch.no_grad():
        for name, param in hf_layer.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.copy_(0.05 * torch.randn_like(param))
    layer = model_module.CohereCompassDecoderLayer(cfg, layer_idx)
    _copy_hf_layer(layer, hf_layer.to(torch.bfloat16))
    hf_layer = hf_layer.float()
    attn = layer.self_attn
    num_blocks = PREFILL_LEN // BLOCK_SIZE + 2
    attn.k_cache = torch.zeros(
        num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim
    ).to(torch.bfloat16)
    attn.v_cache = torch.zeros_like(attn.k_cache)

    gen = torch.Generator().manual_seed(1)
    hidden = torch.randn(PREFILL_LEN, cfg.hidden_size, generator=gen)
    rotary = model_module.CohereCompassRotaryEmbedding(cfg)
    positions = torch.arange(PREFILL_LEN, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    with torch.no_grad():
        ours = layer(
            hidden.to(torch.bfloat16),
            positions=positions,
            position_embeddings=(cos, sin),
            attn_metadata=_layer_metadata(layer_idx, PREFILL_LEN),
        ).float()

    window = cfg.sliding_window if is_sliding else None
    hf_rotary = CohereCompassRotaryEmbedding(hf_cfg)
    args = (hf_layer, hf_rotary, hidden, window, is_sliding)
    ref_fp32 = _hf_layer_forward(*args, torch.float32)
    ref_bf16 = _hf_layer_forward(*args, torch.bfloat16)
    if window is not None:
        # The sliding mask and the RoPE must matter at this length.
        no_window = _hf_layer_forward(
            hf_layer, hf_rotary, hidden, None, True, torch.float32
        )
        assert (no_window[window:] - ref_fp32[window:]).abs().max() > 1e-3
        no_rope = _hf_layer_forward(
            hf_layer, hf_rotary, hidden, window, False, torch.float32
        )
        assert (no_rope - ref_fp32).abs().max() > 1e-3
    assert_close_three_way(ref_fp32, ref_bf16, ours, name=f"layer{layer_idx}")

    # The prompt K/V are in the cache blocks 1 to 12; the null block and the
    # spare block stay empty.
    assert torch.count_nonzero(attn.k_cache[1 : PREFILL_LEN // BLOCK_SIZE + 1]) > 0
    assert torch.count_nonzero(attn.k_cache[0]) == 0
    assert torch.count_nonzero(attn.k_cache[num_blocks - 1]) == 0


def test_prefill_kv_write_padding_slot(tp1):
    """A ``-1`` slot goes to the null block, not to the last block of the cache.

    ``-1 // block_size`` is ``-1``, which indexes the last block. The model
    derives the cache coordinates with ``paged_slot_indices``, which sends a
    padding slot to the null block of the scheduler.
    """
    text = tiny.tiny_config_dict()["text_config"]
    cfg = CohereCompassTextConfig.from_configs(text, NeuronConfig())
    attn = model_module.CohereCompassAttention(cfg, layer_idx=0)
    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        attn.qkv_proj_weight.copy_(
            0.02 * torch.randn(attn.qkv_proj_weight.shape, generator=gen)
        )
        attn.o_proj_weight.copy_(
            0.02 * torch.randn(attn.o_proj_weight.shape, generator=gen)
        )
    num_blocks, sentinel = 4, 7.0
    attn.k_cache = torch.zeros(
        num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim
    ).to(torch.bfloat16)
    attn.v_cache = torch.zeros_like(attn.k_cache)
    attn.k_cache[-1] = sentinel
    attn.v_cache[-1] = sentinel

    # 40 real tokens in blocks 1 and 2, then 24 padding slots.
    num_tokens = 64
    slot_mapping = torch.full((num_tokens,), -1)
    slot_mapping[:40] = torch.arange(40) + BLOCK_SIZE
    hidden = torch.randn(num_tokens, cfg.hidden_size, generator=gen).to(torch.bfloat16)
    rotary = model_module.CohereCompassRotaryEmbedding(cfg)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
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
