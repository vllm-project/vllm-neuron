# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Arcee (AFM-4.5B) component tests in CPU mode (torch fallbacks and NKI simulator).

The references come from the HF ``transformers.models.arcee`` modules. The
code under ``src/`` does not make a reference.

- YaRN RoPE: the inverse frequencies, the attention factor and the cos/sin
  tables agree with the HF ``ArceeRotaryEmbedding`` of the pinned AFM-4.5B
  config, at positions to 65535. RoPE has no weights, so this case uses the
  real config.
- The MLP call of ``src/mlp.py``: ReLU through the gated form (gate = up)
  gives HF's ``relu(x) ** 2`` MLP, and the activation table has the ReLU and
  SquaredReLU arms that the plugin's torch fallback lacks.
- The MLP kernel at the chunk shapes of AFM-4.5B (hidden 2560; chunks of 3072
  columns at TP 2 and of 2304 columns at TP 4, the integration-test TP), for a
  decode batch of 4 tokens and a 256-token prefill, in the NKI simulator
  (``NKI_SIMULATOR=1``), against the FP32 and BF16 ``relu(x) ** 2`` MLP.
- MLP (squared ReLU through the gated ReLU identity, chunked): prefill and
  decode at TP 4 and TP 2 against the HF ``ArceeMLP``. At TP 2 each rank
  splits its 6144 columns into 2 chunks.
- Attention: prefill (SP, 1024 tokens) and 4 decode steps on the same KV
  cache at TP 4 (1 KV head per rank) and TP 2 (2 KV heads per rank) against
  the HF ``ArceeAttention``. CPU mode has no decode kernel, so TP 2 keeps the
  2D block table of the torch fallback.
- Segmented (chunked) prefill attention: 1224 tokens in chunks of 512 (the
  last chunk padded), where each chunk reads the earlier chunks from the
  paged KV cache, then 2 decode steps, at TP 4 and TP 2 against the HF
  ``ArceeAttention``. This is the prefill path of the integration test,
  which runs 8k-token prompts in chunks of 4096 at TP 4. Each case runs once
  through the NKI kernels in the simulator (``NKI_SIMULATOR=1``: the QKV,
  segmented-attention, O projection and decode kernels; at TP 4 the decode
  kernel reads the shared block table and writes the cache itself, at TP 2 it
  reads the per-head block table) and once through the torch fallbacks.

- Padding slots: a prefill step whose slot mapping ends in padding slots
  (-1) writes the real tokens to their slots and the padding tokens to the
  null block, and leaves the other cache blocks unchanged.

The MLP and attention cases use a tiny random-weight checkpoint
(``arcee_test_utils.TINY_OVERRIDES``) and the default thresholds of
``assert_close_three_way`` (FP32 HF, BF16 HF, BF16 ``src/`` model).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/arcee/test/unit/test_components.py -v
"""

import pytest
import torch
from nkilib.core.utils.common_types import ActFnType

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from arcee_test_utils import (
    BLOCK_SIZE,
    LAYER_NAME,
    PINNED_CONFIG,
    attention_goldens,
    load_hf_config,
    make_tiny_checkpoint,
    mlp_goldens,
    run_attention,
    run_mlp,
    run_segmented_attention,
    tiny_hf_config,
    write_pinned_config,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

PREFILL_LEN = 1024
DECODE_STEPS = 4
# Two full 512-token chunks and one chunk of 200 tokens and 312 padding tokens.
SEGMENTED_PREFILL_LEN = 1224
SEGMENTED_DECODE_STEPS = 2
ATTN_SAMPLES = 2
MLP_SAMPLES = 4
# The serving tests use max_num_seqs 4, so one decode step has 4 tokens.
MLP_DECODE_TOKENS = 4
MLP_PREFILL_TOKENS = 256


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_arcee")))


def test_yarn_rope_matches_hf(tmp_path):
    from transformers.models.arcee.modeling_arcee import (
        ArceeRotaryEmbedding as HFRotary,
    )

    checkpoint = write_pinned_config(str(tmp_path))
    hf_rotary = HFRotary(load_hf_config(checkpoint))
    config = src_module("config").ArceeConfig.from_configs(
        PINNED_CONFIG, NeuronConfig()
    )
    rotary = src_module("model").ArceeRotaryEmbedding(config)

    assert rotary.rope_type == "yarn"
    assert rotary.attention_factor == pytest.approx(
        float(hf_rotary.attention_scaling), rel=1e-12
    )
    inv_freq = rotary._compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv_freq, hf_rotary.inv_freq.float(), rtol=1e-6, atol=0)

    max_pos = PINNED_CONFIG["max_position_embeddings"]
    short = torch.arange(0, 4096, dtype=torch.int64)
    long = torch.arange(max_pos - 2048, max_pos, dtype=torch.int64)
    for positions, atol in ((short, 1e-5), (long, 1e-2)):
        x = torch.zeros(1, positions.numel(), 8, dtype=torch.float32)
        hf_cos, hf_sin = hf_rotary(x, positions[None])
        cos, sin = rotary(
            positions.to(torch.int32), device=torch.device("cpu"), dtype=torch.float32
        )
        torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=atol)
        torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=atol)


def test_gated_relu_mlp_matches_relu_squared():
    """``mlp(x, up, up, down, ReLU)`` is HF's ``down(relu(up(x)) ** 2)``."""
    mlp_module = src_module("mlp")

    torch.manual_seed(42)
    hidden, inter = 256, 512
    x = torch.randn(16, hidden, dtype=torch.bfloat16)
    up = torch.randn(hidden, inter, dtype=torch.bfloat16) / hidden**0.5
    down = torch.randn(inter, hidden, dtype=torch.bfloat16) / inter**0.5

    # HF ArceeMLP: down_proj(relu2(up_proj(x))) with relu2(u) = relu(u) ** 2.
    expected = (torch.relu(x @ up) ** 2) @ down
    actual = mlp_module.mlp(x, up, up, down, act_fn=ActFnType.ReLU)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # The SquaredReLU arm, without a gate in the product, gives the same.
    relu2 = mlp_module._get_activation_fn(ActFnType.SquaredReLU)
    torch.testing.assert_close(relu2(x @ up) @ down, expected, rtol=0, atol=0)

    # The arms that the plugin fallback already has stay the same.
    u = torch.randn(64)
    silu = mlp_module._get_activation_fn(ActFnType.SiLU)
    torch.testing.assert_close(silu(u), torch.nn.functional.silu(u))


# (TP size, MLP chunk width) of AFM-4.5B: 9216 columns per rank in 3 chunks
# at TP 2, 4608 columns per rank in 2 chunks at TP 4.
AFM_HIDDEN = 2560
AFM_MLP_CHUNKS = [(2, 3072), (4, 2304)]
MLP_KERNEL_SAMPLES = 2


@pytest.mark.parametrize(
    "tp_size, chunk", AFM_MLP_CHUNKS, ids=[f"tp{t}" for t, _ in AFM_MLP_CHUNKS]
)
@pytest.mark.parametrize("num_tokens", [MLP_DECODE_TOKENS, MLP_PREFILL_TOKENS])
def test_mlp_kernel_afm_chunks(monkeypatch, tp_size: int, chunk: int, num_tokens: int):
    """Three-way: the MLP kernel (simulator) at the AFM-4.5B chunk shapes."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    mlp_module = src_module("mlp")

    torch.manual_seed(1000 + chunk)
    up = (torch.randn(AFM_HIDDEN, chunk) * 2 / AFM_HIDDEN**0.5).to(torch.bfloat16)
    down = (torch.randn(chunk, AFM_HIDDEN) / chunk**0.5).to(torch.bfloat16)
    fp32, bf16, actual = [], [], []
    for _ in range(MLP_KERNEL_SAMPLES):
        x = (torch.randn(num_tokens, AFM_HIDDEN) * 2).to(torch.bfloat16)
        # The plugin's torch fallback raises on ReLU, so an output here comes
        # from the MLP kernel.
        fp32.append((torch.relu(x.float() @ up.float()) ** 2) @ down.float())
        bf16.append(((torch.relu(x @ up) ** 2) @ down).float())
        actual.append(mlp_module.mlp(x, up, up, down, act_fn=ActFnType.ReLU).float())
    assert_close_three_way(
        baseline=fp32,
        expected=bf16,
        actual=actual,
        name=f"arcee_mlp_kernel/tp{tp_size}/i{chunk}/t{num_tokens}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
@pytest.mark.parametrize(
    "phase, num_tokens",
    [
        pytest.param("prefill", MLP_PREFILL_TOKENS, id="prefill"),
        pytest.param("decode", MLP_DECODE_TOKENS, id="decode"),
    ],
)
def test_mlp(tiny_checkpoint, world_size: int, phase: str, num_tokens: int):
    """Three-way: the chunked squared-ReLU MLP against the HF ArceeMLP."""
    goldens = mlp_goldens(tiny_checkpoint, num_tokens, MLP_SAMPLES)
    outputs = run_mlp(
        tiny_checkpoint, world_size, num_tokens, phase == "prefill", MLP_SAMPLES
    )
    assert_close_three_way(
        baseline=goldens["all_fp32"],
        expected=goldens["all_bf16"],
        actual=outputs,
        name=f"arcee_mlp_{phase}/t{num_tokens}/tp{world_size}/n{MLP_SAMPLES}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
def test_attention_prefill_decode(tiny_checkpoint, world_size: int):
    """Three-way: attention prefill, then decode steps on the paged KV cache."""
    goldens = attention_goldens(
        tiny_checkpoint, PREFILL_LEN, DECODE_STEPS, ATTN_SAMPLES
    )
    prefill_out, decode_out = run_attention(
        tiny_checkpoint, world_size, PREFILL_LEN, DECODE_STEPS, ATTN_SAMPLES
    )
    P = PREFILL_LEN
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=f"arcee_attn_prefill/seq{P}/tp{world_size}/n{ATTN_SAMPLES}",
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=f"arcee_attn_decode/ctx{P}+{DECODE_STEPS}/tp{world_size}/n{ATTN_SAMPLES}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [4, 2])
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(
    tiny_checkpoint, world_size: int, nki_simulator: bool
):
    """Three-way: chunked prefill through the segmented branch, then decode."""
    goldens = attention_goldens(
        tiny_checkpoint, SEGMENTED_PREFILL_LEN, SEGMENTED_DECODE_STEPS, ATTN_SAMPLES
    )
    prefill_out, decode_out = run_segmented_attention(
        tiny_checkpoint,
        world_size,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        ATTN_SAMPLES,
        nki_simulator,
    )
    P = SEGMENTED_PREFILL_LEN
    path = "nki" if nki_simulator else "torch"
    assert_close_three_way(
        baseline=[g[:P] for g in goldens["all_fp32"]],
        expected=[g[:P] for g in goldens["all_bf16"]],
        actual=prefill_out,
        name=(
            f"arcee_attn_segmented_prefill/{path}/seq{P}/tp{world_size}/n{ATTN_SAMPLES}"
        ),
    )
    assert_close_three_way(
        baseline=[g[P:] for g in goldens["all_fp32"]],
        expected=[g[P:] for g in goldens["all_bf16"]],
        actual=decode_out,
        name=(
            f"arcee_attn_segmented_decode/{path}/ctx{P}+{SEGMENTED_DECODE_STEPS}"
            f"/tp{world_size}/n{ATTN_SAMPLES}"
        ),
    )


class _SingleRankTPGroup:
    """The TP group of a single rank, without a process group."""

    world_size = 1
    rank_in_group = 0
    device_group = None


def test_prefill_padding_slots_write_the_null_block(monkeypatch):
    """Padding slots (-1) of a prefill step go to the null block, not the last block."""
    model_module = src_module("model")
    monkeypatch.setattr(model_module, "get_tp_group", lambda: _SingleRankTPGroup())
    config = src_module("config").ArceeConfig.from_configs(
        tiny_hf_config(), NeuronConfig()
    )
    attn = model_module.ArceeAttention(config, layer_idx=0)
    torch.manual_seed(42)
    with torch.no_grad():
        for param in attn.parameters():
            param.normal_(0.0, 0.05)

    num_blocks, real_tokens, padded_tokens = 4, 40, 64
    shape = (num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, config.head_dim)
    sentinel = 7.0
    attn.k_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, sentinel, dtype=torch.bfloat16)

    # Sequence block i is cache block i + 1. Block 0 is the null block.
    slots = torch.cat(
        [
            BLOCK_SIZE + torch.arange(real_tokens, dtype=torch.long),
            torch.full((padded_tokens - real_tokens,), -1, dtype=torch.long),
        ]
    )
    positions = torch.cat(
        [
            torch.arange(real_tokens, dtype=torch.int32),
            torch.zeros(padded_tokens - real_tokens, dtype=torch.int32),
        ]
    )
    cos, sin = model_module.ArceeRotaryEmbedding(config)(
        positions, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    metadata = {
        LAYER_NAME: {
            "max_query_len": padded_tokens,
            "decode_token_threshold": 1,
            "slot_mapping": slots,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(1, num_blocks, dtype=torch.int32)[None],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }
    hidden = (torch.randn(padded_tokens, config.hidden_size) * 0.5).to(torch.bfloat16)
    attn.forward_prefill(hidden, positions, (cos, sin), metadata)

    for cache in (attn.k_cache, attn.v_cache):
        flat = cache.permute(0, 2, 1, 3).reshape(num_blocks * BLOCK_SIZE, -1)
        written = (flat != sentinel).any(dim=-1)
        # The real tokens fill slots 32 to 71: block 1 and 8 slots of block 2.
        assert written[BLOCK_SIZE : BLOCK_SIZE + real_tokens].all()
        assert not written[BLOCK_SIZE + real_tokens :].any(), (
            "A padding slot wrote a cache block of a live sequence."
        )
        # The padding tokens write slot 0 of the null block.
        assert written[0]
