# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""PanguEmbedded component tests (CPU).

1. ``test_llama_reference_matches_remote_code``: the decoder layer and the
   RMSNorm of the remote modeling code of the pinned revision give the
   outputs of the transformers Llama ones (the HF reference of the
   integration test) for the same random weights, Q/K/V and O biases
   included.
2. ``test_rope_matches_reference``: the RoPE tables of ``src/model.py`` are
   equal to those of the transformers Llama rotary embedding with the real
   config (default RoPE, theta 1.6e7) at every position below 32768.
   ``test_rope_refuses_scaling``: the model refuses RoPE scaling.
3. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   sends a padding slot (-1) to the null block and leaves the blocks of the
   sequence past its tokens unchanged.
4. ``test_attention_goldens_depend_on_the_bias``: the O bias of the tiny
   checkpoint is more than 20x the error that the attention tests allow, so
   those tests fail on a missing or a wrongly scaled bias.
   ``test_attention_prefill_decode``: the layer-0 attention with its Q/K/V and
   O biases at TP 2 (2 KV heads per rank) and TP 4 (1 KV head per rank) on a
   tiny random-weight checkpoint: a 256-token single-step prefill and 4 decode
   steps on the same paged KV cache, through the NKI kernels in the simulator
   and through the torch fallbacks.
5. ``test_attention_segmented_prefill``: a 1224-token prefill in chunks of
   512 (the last chunk padded, the padding written to the null block), each
   chunk reading the earlier chunks from the KV cache, then 2 decode steps,
   at TP 2 through the NKI kernels in the simulator and through the torch
   fallbacks.

Attention accuracy rule (4 and 5): against the FP32 HF Llama attention with
bias, the L-inf error of the output must be at most 5x that of the BF16 HF
Llama attention, with a floor of 1% of the largest FP32 value
(``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/pangu_embedded/test/unit/test_components.py -v
"""

import copy
import types

import pytest
import torch

from _local_src import src_module
from pangu_embedded_test_utils import (
    BLOCK_SIZE,
    LAYER_IDX,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_E2E_TP,
    TINY_TP,
    assert_within_bf16_error,
    attention_goldens,
    llama_reference_config,
    load_remote_config,
    make_tiny_checkpoint,
    metadata_path,
    read_checkpoint_tensors,
    remote_modeling_module,
    run_attention,
    run_segmented_attention,
)


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_pangu_embedded_comp"))
    )


# =============================================================================
# 1. HF reference
# =============================================================================

_SMALL = {
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1000,
}


def test_llama_reference_matches_remote_code(metadata_dir):
    """The remote PanguEmbedded decoder layer and the transformers Llama one agree.

    The remote modeling code imports ``torch_npu`` and a type name that
    transformers 5 no longer has, so it loads with stand-ins for both
    (``remote_modeling_code``). It then takes its eager attention path. Its
    full-model forward does not run on transformers 5.17 (``create_causal_mask``
    changed its arguments, and ``ROPE_INIT_FUNCTIONS`` has no ``"default"``
    entry), so the test compares the parts that make up the model: two stacked
    decoder layers (attention with the Q/K/V and O biases, MLP, both RMSNorms,
    residuals) on the same RoPE tables and causal mask, and the final RMSNorm
    in BF16. The embedding and the LM head are a plain ``nn.Embedding`` and a
    bias-free ``nn.Linear`` in both models.
    """
    from transformers.models.llama import modeling_llama

    remote = remote_modeling_module(metadata_dir)
    assert remote.NPU_ATTN_INFR is False
    assert not hasattr(torch, "npu"), "The torch.npu stand-in must be removed."

    remote_cfg = load_remote_config(metadata_dir)
    for k, v in _SMALL.items():
        setattr(remote_cfg, k, v)
    remote_cfg._attn_implementation = "eager"
    llama_cfg = llama_reference_config({**copy.deepcopy(PINNED_CONFIG), **_SMALL})
    llama_cfg._attn_implementation = "eager"

    torch.manual_seed(0)
    remote_layers = torch.nn.ModuleList(
        [remote.PanguEmbeddedDecoderLayer(remote_cfg, i) for i in range(2)]
    )
    with torch.no_grad():
        for name, param in remote_layers.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(".bias"):
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.05)
    remote_layers = remote_layers.float().eval()
    llama_layers = torch.nn.ModuleList(
        [modeling_llama.LlamaDecoderLayer(llama_cfg, i) for i in range(2)]
    )
    llama_layers.load_state_dict(remote_layers.state_dict(), strict=True)
    llama_layers = llama_layers.float().eval()
    names = {n for n, _ in llama_layers.named_parameters()}
    for proj in ("q", "k", "v", "o"):
        assert f"0.self_attn.{proj}_proj.bias" in names

    tokens = 48
    hidden = torch.randn(
        2, tokens, _SMALL["hidden_size"], generator=torch.Generator().manual_seed(1)
    )
    positions = torch.arange(tokens)[None].expand(2, tokens)
    cos, sin = modeling_llama.LlamaRotaryEmbedding(llama_cfg)(hidden, positions)
    mask = torch.triu(
        torch.full((tokens, tokens), torch.finfo(torch.float32).min), diagonal=1
    )[None, None]
    want, got = hidden, hidden
    with torch.no_grad():
        for remote_layer, llama_layer in zip(remote_layers, llama_layers):
            want = remote_layer(
                want,
                attention_mask=mask,
                position_ids=positions,
                position_embeddings=(cos, sin),
            )[0]
            got = llama_layer(
                got,
                attention_mask=mask,
                position_ids=positions,
                position_embeddings=(cos, sin),
            )
            got = got[0] if isinstance(got, tuple) else got
    assert want.abs().max().item() > 1.0
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    # The final RMSNorm in BF16: both cast to BF16 before the weight multiply.
    remote_norm = remote.PanguEmbeddedRMSNorm(_SMALL["hidden_size"], eps=1e-5)
    llama_norm = modeling_llama.LlamaRMSNorm(_SMALL["hidden_size"], eps=1e-5)
    with torch.no_grad():
        remote_norm.weight.copy_(1.0 + 0.1 * torch.randn(_SMALL["hidden_size"]))
        llama_norm.weight.copy_(remote_norm.weight)
        x = hidden.to(torch.bfloat16)
        torch.testing.assert_close(
            llama_norm.to(torch.bfloat16)(x),
            remote_norm.to(torch.bfloat16)(x),
            rtol=0,
            atol=0,
        )


# =============================================================================
# 2. RoPE
# =============================================================================


def test_rope_matches_reference():
    """src RoPE == transformers Llama RoPE (FP32) at every position below 32768."""
    from transformers.models.llama import modeling_llama

    config = src_module("config").PanguEmbeddedConfig.from_configs(
        copy.deepcopy(PINNED_CONFIG)
    )
    rotary = src_module("model").PanguEmbeddedRotaryEmbedding(config)
    positions = torch.arange(32768, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)

    llama_cfg = llama_reference_config(copy.deepcopy(PINNED_CONFIG))
    reference = modeling_llama.LlamaRotaryEmbedding(llama_cfg)
    want_cos, want_sin = reference(
        torch.zeros(1, dtype=torch.float32), positions[None].to(torch.int64)
    )
    assert cos.shape == want_cos[0].shape == (32768, 128)
    torch.testing.assert_close(cos, want_cos[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, want_sin[0], rtol=0, atol=1e-6)

    # The default RoPE frequencies of rope_theta, written out.
    inv_freq = 1.0 / (1.6e7 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    torch.testing.assert_close(
        rotary._compute_inv_freq(torch.device("cpu")), inv_freq, rtol=0, atol=0
    )


def test_rope_refuses_scaling():
    """The model refuses RoPE scaling at construction, like the factory."""
    config = src_module("config").PanguEmbeddedConfig.from_configs(
        {**copy.deepcopy(PINNED_CONFIG), "rope_scaling": {"rope_type": "linear"}}
    )
    with pytest.raises(NotImplementedError, match="default RoPE"):
        src_module("model").PanguEmbeddedRotaryEmbedding(config)


# =============================================================================
# 3. Padding slots of the prefill KV write
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").PanguEmbeddedAttention
    num_blocks, nkh, head_dim, tokens = 4, 1, 8, 6
    # 4 real tokens at slots 32..35 (block 1), then 2 padding slots.
    slots = torch.tensor([32, 33, 34, 35, -1, -1], dtype=torch.long)
    fake = types.SimpleNamespace(
        k_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        v_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        head_dim=head_dim,
        num_key_value_heads_per_rank=nkh,
    )
    k = torch.arange(1, tokens + 1, dtype=torch.float32)[None, :, None].expand(
        nkh, tokens, head_dim
    )
    v = -k
    attention_cls._write_paged_kv_cache(fake, k, v, slots, BLOCK_SIZE)

    for t in range(4):
        assert torch.all(fake.k_cache[1, 0, t] == t + 1)
        assert torch.all(fake.v_cache[1, 0, t] == -(t + 1))
    # The rest of block 1 and the last block (where -1 would wrap) are untouched.
    assert torch.all(fake.k_cache[1, 0, 4:] == 0)
    assert torch.all(fake.k_cache[num_blocks - 1] == 0)
    assert torch.all(fake.k_cache[2] == 0)
    # The padding tokens went to slot 0 of the null block.
    assert fake.k_cache[NULL_BLOCK, 0, 0, 0].item() in (5.0, 6.0)
    assert torch.all(fake.k_cache[NULL_BLOCK, 0, 1:] == 0)


# =============================================================================
# 4. and 5. Attention on CPU ranks
# =============================================================================

PREFILL_LEN = 256
DECODE_STEPS = 4
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_DECODE_STEPS = 2
N_SAMPLES = 2


def _check_attention(prefill_out, decode_out, goldens, prefill_len, label):
    for s, (pre, dec) in enumerate(zip(prefill_out, decode_out)):
        fp32, bf16 = goldens["fp32"][s], goldens["bf16"][s]
        assert pre.shape == fp32[:prefill_len].shape
        assert_within_bf16_error(
            f"{label} sample {s} prefill",
            pre,
            fp32[:prefill_len],
            bf16[:prefill_len],
        )
        steps = dec.shape[0]
        assert_within_bf16_error(
            f"{label} sample {s} decode",
            dec,
            fp32[prefill_len : prefill_len + steps],
            bf16[prefill_len : prefill_len + steps],
        )


def test_attention_goldens_depend_on_the_bias(tiny_checkpoint):
    """The O bias of the tiny checkpoint is large against the accuracy bound.

    The O bias adds to every output row, so an output without it, or with the
    per-rank share not summed back, would be off by up to the largest bias
    element. That must be far above the error that the attention tests allow,
    or those tests could pass with a missing or a wrongly scaled bias.
    """
    goldens = attention_goldens(tiny_checkpoint, 64, 1)
    o_bias = read_checkpoint_tensors(
        tiny_checkpoint, [f"model.layers.{LAYER_IDX}.self_attn.o_proj.bias"]
    ).popitem()[1]
    fp32 = goldens["fp32"][0]
    bf16_err = (goldens["bf16"][0].float() - fp32).abs().max().item()
    shift = o_bias.float().abs().max().item()
    assert shift > 20 * max(bf16_err, 0.01 * fp32.abs().max().item())


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
@pytest.mark.parametrize(
    "world_size",
    [pytest.param(TINY_TP, id="tp2"), pytest.param(TINY_E2E_TP, id="tp4")],
)
def test_attention_prefill_decode(tiny_checkpoint, world_size, nki_simulator):
    prefill_out, decode_out = run_attention(
        tiny_checkpoint,
        world_size,
        PREFILL_LEN,
        DECODE_STEPS,
        N_SAMPLES,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(tiny_checkpoint, PREFILL_LEN + DECODE_STEPS, N_SAMPLES)
    _check_attention(prefill_out, decode_out, goldens, PREFILL_LEN, f"tp{world_size}")


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(tiny_checkpoint, nki_simulator):
    prefill_out, decode_out = run_segmented_attention(
        tiny_checkpoint,
        TINY_TP,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        1,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(
        tiny_checkpoint, SEGMENTED_PREFILL_LEN + SEGMENTED_DECODE_STEPS, 1
    )
    _check_attention(
        prefill_out, decode_out, goldens, SEGMENTED_PREFILL_LEN, "segmented tp2"
    )
