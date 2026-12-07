# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Apertus component tests (CPU).

1. ``test_rope_matches_hf``: the RoPE tables of ``src/model.py`` are equal to
   those of the transformers Apertus rotary embedding at every position below
   65536, with the pinned config (Llama3 scaling, theta 12e6).
2. ``test_xielu_torch_path_matches_hf``: the xIELU transforms and the torch
   path of ``src/xielu_mlp.py`` agree with the transformers
   ``XIELUActivation`` (FP32).
3. ``test_xielu_kernel_matches_reference`` and
   ``test_o_proj_kernel_matches_reference``: the two NKI kernels of
   ``src/kernels/`` in the NKI simulator (``NKI_SIMULATOR=1``) against their
   torch references, at decode and prefill token counts, with the per-rank
   shapes of Apertus-8B at TP 8 (H 4096, 2688 MLP columns, 4 query heads).
4. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   sends a padding slot (-1) to the null block and leaves the blocks of the
   sequence past its tokens unchanged.
5. ``test_mlp_prefill_decode``: the layer-0 MLP at TP 2 (2688 MLP columns per
   rank) on a tiny random-weight checkpoint, against the transformers
   ``ApertusMLP``: a 256-token prefill (SP all-gather and reduce-scatter) and
   a 4-token decode (all-reduce), through the NKI kernel in the simulator and
   through the torch fallback.
6. ``test_attention_prefill_decode``: the layer-0 attention at TP 1 (2 KV
   heads per rank), TP 2 (4 query heads and 1 KV head per rank) and TP 4
   (each KV head on 2 ranks) on the tiny checkpoint: a 256-token single-step
   prefill and 4 decode steps on the same paged KV cache, through the NKI
   kernels in the simulator and through the torch fallbacks.
7. ``test_attention_segmented_prefill``: a 1224-token prefill in chunks of
   512 (the last chunk padded, the padding written to the null block), each
   chunk reading the earlier chunks from the KV cache, then 2 decode steps,
   at TP 2 through the NKI kernels in the simulator and through the torch
   fallbacks.

Accuracy criterion (5, 6 and 7): against the FP32 HF module, the L-inf error of the
output must be at most 5x that of the BF16 HF module, with a floor of 1% of
the largest FP32 value (``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/apertus/test/unit/test_components.py -v
"""

import copy
import types

import pytest
import torch

from _local_src import src_module
from apertus_test_utils import (
    BLOCK_SIZE,
    NKI_SIMULATOR_ENV,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_TP,
    assert_within_bf16_error,
    attention_goldens,
    hf_mlp,
    make_tiny_checkpoint,
    run_attention,
    run_mlp,
    run_segmented_attention,
    sample_hidden,
)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_apertus_comp")))


@pytest.fixture
def nki_simulator(monkeypatch):
    """Run the NKI kernels of this process in the NKI simulator."""
    for name, value in NKI_SIMULATOR_ENV.items():
        monkeypatch.setenv(name, value)


def _pinned_hf_config():
    from transformers import ApertusConfig as HFApertusConfig

    values = copy.deepcopy(PINNED_CONFIG)
    for key in ("architectures", "model_type", "transformers_version"):
        values.pop(key)
    return HFApertusConfig(**values)


# =============================================================================
# 1. RoPE
# =============================================================================


def test_rope_matches_hf():
    """src RoPE == HF Apertus RoPE (FP32) at every position below 65536."""
    from transformers.models.apertus.modeling_apertus import (
        ApertusRotaryEmbedding as HFRotary,
    )

    config = src_module("config").ApertusConfig.from_configs(
        copy.deepcopy(PINNED_CONFIG)
    )
    rotary = src_module("model").ApertusRotaryEmbedding(config)
    positions = torch.arange(65536, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)

    hf_rotary = HFRotary(_pinned_hf_config())
    x = torch.zeros(1, dtype=torch.float32)
    want_cos, want_sin = hf_rotary(x, positions[None].to(torch.int64))
    assert cos.shape == want_cos[0].shape == (65536, 128)
    torch.testing.assert_close(cos, want_cos[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(sin, want_sin[0], rtol=0, atol=1e-5)


# =============================================================================
# 2. xIELU torch path
# =============================================================================


@pytest.mark.parametrize("alpha_p, alpha_n", [(0.3, -0.4), (-0.2, 0.6)])
def test_xielu_torch_path_matches_hf(alpha_p, alpha_n):
    """xIELU transforms and the torch MLP path == HF XIELUActivation (FP32)."""
    from transformers.activations import XIELUActivation

    xielu = src_module("xielu_mlp")
    hf_act = XIELUActivation(dtype=torch.float32)
    with torch.no_grad():
        hf_act.alpha_p.fill_(alpha_p)
        hf_act.alpha_n.fill_(alpha_n)
    params = xielu.xielu_transformed_params(
        hf_act.alpha_p.detach(), hf_act.alpha_n.detach(), hf_act.beta, hf_act.eps
    )

    torch.manual_seed(0)
    x = torch.randn(16, 256)
    up = torch.randn(256, 384) * 0.1
    down = torch.randn(384, 256) * 0.1
    want = hf_act._xielu_python(x @ up) @ down
    got = xielu._torch_impl(x, up, down, params)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


# =============================================================================
# 3. NKI kernels in the simulator
# =============================================================================


@pytest.mark.parametrize("tokens", [4, 200])
def test_xielu_kernel_matches_reference(nki_simulator, tokens):
    """The xIELU MLP kernel == its torch reference, at the TP 8 rank shape."""
    xielu = src_module("xielu_mlp")
    kernel = src_module("kernels.xielu_mlp")
    torch.manual_seed(tokens)
    x = torch.randn(tokens, 4096, dtype=torch.bfloat16)
    up = (torch.randn(4096, 2688) * 0.02).to(torch.bfloat16)
    down = (torch.randn(2688, 4096) * 0.02).to(torch.bfloat16)
    one = torch.ones(1)
    raw = (0.3 * one, -0.4 * one, 0.5 * one, -1e-6 * one)

    assert xielu.kernel_refusal_reason(x, up, down) == ""
    got = xielu.xielu_mlp(x, up, down, *raw)
    params = xielu.xielu_transformed_params(*raw)
    want = kernel.xielu_mlp_torch_ref(x, up, down, params)["out"]
    assert got.dtype == torch.float32
    assert got.shape == want.shape == (tokens, 4096)
    # Both round the xIELU output to BF16 before the down projection. A value
    # near a rounding boundary can round the other way (the kernel uses
    # exp() - 1, the reference expm1()), which moves the output by a small
    # fraction of its scale.
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= 1e-3 * scale, f"max error {err} at output scale {scale}"


@pytest.mark.parametrize("batch, tokens", [(1, 1), (4, 1), (1, 160)])
def test_o_proj_kernel_matches_reference(nki_simulator, batch, tokens):
    """The FP32-output O projection kernel == its torch reference."""
    o_proj = src_module("o_proj_fp32_out")
    torch.manual_seed(batch * 1000 + tokens)
    active = torch.randn(batch, 4, 128, tokens, dtype=torch.bfloat16)
    weight = (torch.randn(512, 4096) * 0.05).to(torch.bfloat16)

    assert o_proj.kernel_refusal_reason(active, weight) == ""
    got = o_proj.o_proj_fp32_out(active, weight)
    # Row b * S + s holds batch b and decode position s.
    want = torch.einsum(
        "bnds,ndh->bsh", active.float(), weight.float().view(4, 128, -1)
    )
    want = want.reshape(batch * tokens, 4096)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)


def test_kernels_refuse_on_cpu_without_simulator(monkeypatch):
    """On the CPU without the simulator both wrappers take the torch path."""
    monkeypatch.setenv("NKI_SIMULATOR", "0")
    xielu = src_module("xielu_mlp")
    o_proj = src_module("o_proj_fp32_out")
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    up = torch.zeros(128, 64, dtype=torch.bfloat16)
    down = torch.zeros(64, 128, dtype=torch.bfloat16)
    assert xielu.kernel_refusal_reason(x, up, down) == "kernels-unavailable"
    active = torch.zeros(1, 2, 128, 1, dtype=torch.bfloat16)
    weight = torch.zeros(256, 128, dtype=torch.bfloat16)
    assert o_proj.kernel_refusal_reason(active, weight) == "kernels-unavailable"


# =============================================================================
# 4. Padding slots of the prefill KV write
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").ApertusAttention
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
# 5. MLP on CPU ranks
# =============================================================================

MLP_PREFILL_LEN = 256
MLP_DECODE_TOKENS = 4
N_SAMPLES = 2


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("use_simulator", [True, False], ids=["nki", "torch"])
@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_mlp_prefill_decode(tiny_checkpoint, is_prefill, use_simulator):
    config_cls = src_module("config").ApertusConfig
    hidden_size = config_cls.from_configs(f"{tiny_checkpoint}/config.json").hidden_size
    tokens = MLP_PREFILL_LEN if is_prefill else MLP_DECODE_TOKENS
    inputs = [sample_hidden(s, tokens, hidden_size) for s in range(N_SAMPLES)]
    got = run_mlp(tiny_checkpoint, TINY_TP, inputs, is_prefill, use_simulator)

    mlp16 = hf_mlp(tiny_checkpoint)
    mlp32 = copy.deepcopy(mlp16).float()
    for s, (h, out) in enumerate(zip(inputs, got)):
        with torch.no_grad():
            want32 = mlp32(h.float())
            want16 = mlp16(h)
        assert out.dtype == torch.bfloat16
        assert out.shape == want32.shape
        assert_within_bf16_error(
            f"mlp {'prefill' if is_prefill else 'decode'} sample {s}",
            out,
            want32,
            want16,
        )


# =============================================================================
# 6. and 7. Attention on CPU ranks
# =============================================================================

PREFILL_LEN = 256
DECODE_STEPS = 4
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_DECODE_STEPS = 2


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
        # Decode attention returns the FP32 sum of the ranks (the decoder
        # layer casts after the residual add).
        assert dec.dtype == torch.float32
        assert_within_bf16_error(
            f"{label} sample {s} decode",
            dec,
            fp32[prefill_len : prefill_len + steps],
            bf16[prefill_len : prefill_len + steps],
        )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("use_simulator", [True, False], ids=["nki", "torch"])
@pytest.mark.parametrize("world_size", [1, 2, 4], ids=["tp1", "tp2", "tp4"])
def test_attention_prefill_decode(tiny_checkpoint, world_size, use_simulator):
    prefill_out, decode_out = run_attention(
        tiny_checkpoint,
        world_size,
        PREFILL_LEN,
        DECODE_STEPS,
        N_SAMPLES,
        nki_simulator=use_simulator,
    )
    goldens = attention_goldens(tiny_checkpoint, PREFILL_LEN + DECODE_STEPS, N_SAMPLES)
    _check_attention(prefill_out, decode_out, goldens, PREFILL_LEN, f"tp{world_size}")


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("use_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(tiny_checkpoint, use_simulator):
    prefill_out, decode_out = run_segmented_attention(
        tiny_checkpoint,
        TINY_TP,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        1,
        nki_simulator=use_simulator,
    )
    goldens = attention_goldens(
        tiny_checkpoint, SEGMENTED_PREFILL_LEN + SEGMENTED_DECODE_STEPS, 1
    )
    _check_attention(
        prefill_out, decode_out, goldens, SEGMENTED_PREFILL_LEN, "segmented tp2"
    )
