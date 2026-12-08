# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiniCPM component tests (CPU).

1. ``test_reference_matches_remote_code``: the torch reference of the
   integration test (``test/minicpm_reference.py``) and the remote modeling
   code of the pinned revision give the same logits for the same random
   weights, in FP32 and in BF16. ``test_reference_kv_cache``: the reference
   gives the same logits with its KV cache (prefill, then decode steps) as in
   one forward pass.
2. ``test_rmsnorm_matches_reference`` and ``test_rope_matches_remote_code``:
   the RMSNorm of ``src/model.py`` is bit-equal to the reference, and its RoPE
   tables are equal to those of the remote rotary embedding at positions 0 to
   4095.
3. ``test_prefill_padding_slots_write_the_null_block``: the prefill KV write
   sends a padding slot (-1) to the null block and leaves the blocks of the
   sequence past its tokens unchanged.
4. ``test_attention_prefill_decode``: the layer-0 attention at TP 2 (18 query
   and 18 KV heads per rank, as the checkpoint has at TP 2) on a random-weight
   layer with the checkpoint geometry: a 256-token single-step prefill, then 4
   decode steps on the same paged KV cache. The prefill o_proj runs as 2
   kernel calls of 9 heads.
5. ``test_attention_segmented_prefill``: a 600-token prefill in chunks of 512
   (the last chunk padded, the padding written to the null block), each chunk
   reading the earlier chunk from the KV cache, then 2 decode steps, at TP 2.
6. ``test_mlp``: the layer-0 MLP at TP 2 (2880 columns per rank) at a prefill
   (256) and a decode (4) token count.

Cases 4 to 6 run through the NKI kernels in the simulator (the device code
path) and through the torch fallbacks. Accuracy rule: against the FP32
reference, the L-inf error of the output must be at most 5x that of the BF16
reference, with a floor of 1% of the largest FP32 value
(``assert_within_bf16_error``).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpm/test/unit/test_components.py -v
"""

import types

import pytest
import torch

import minicpm_reference as ref
from _local_src import src_module
from minicpm_test_utils import (
    BLOCK_SIZE,
    DEVICE_TP,
    NULL_BLOCK,
    PINNED_CONFIG,
    TINY_OVERRIDES,
    assert_within_bf16_error,
    attention_goldens,
    config_with,
    make_layer_checkpoint,
    metadata_path,
    mlp_goldens,
    random_state,
    read_raw_config,
    remote_causal_lm,
    remote_modeling_code,
    run_attention,
    run_mlp,
    sample_hidden,
    src_config,
)


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def layer_checkpoint(tmp_path_factory) -> str:
    return make_layer_checkpoint(str(tmp_path_factory.mktemp("minicpm_layer")))


# =============================================================================
# 1. The reference against the remote modeling code
# =============================================================================

_REF_INPUT = torch.tensor([[1, 17, 202, 33, 480, 5, 91, 264, 12, 300, 7, 44]])


def test_reference_matches_remote_code(metadata_dir):
    """The torch reference and the remote modeling code give the same logits."""
    config = config_with(**TINY_OVERRIDES)
    state = random_state(config)
    cfg = types.SimpleNamespace(**{"rope_theta": 10000.0, **config})

    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 0.0)):
        remote = remote_causal_lm(metadata_dir, config, state, dtype)
        with torch.no_grad():
            want = remote(_REF_INPUT, use_cache=False).logits.float()
        got = ref.MiniCPMReference(cfg, state, dtype)(
            _REF_INPUT, use_cache=False
        ).logits
        print(f"{dtype}: max |reference - remote| = {(got - want).abs().max():.6f}")
        if tol == 0.0:
            # BF16: the same operations in the same order give the same bits.
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        else:
            torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_reference_kv_cache():
    """Prefill, then decode with the KV cache, equals one full forward pass."""
    config = config_with(**TINY_OVERRIDES)
    cfg = types.SimpleNamespace(**{"rope_theta": 10000.0, **config})
    model = ref.MiniCPMReference(cfg, random_state(config), torch.float32)
    full = model(_REF_INPUT, use_cache=False).logits[0]

    prefill = _REF_INPUT.shape[1] - 4
    out = model(_REF_INPUT[:, :prefill], cache_position=torch.arange(prefill))
    rows = [out.logits[0]]
    cache = out.past_key_values
    for pos in range(prefill, _REF_INPUT.shape[1]):
        out = model(
            _REF_INPUT[:, pos : pos + 1],
            cache_position=torch.tensor([pos]),
            past_key_values=cache,
        )
        cache = out.past_key_values
        rows.append(out.logits[0])
    torch.testing.assert_close(torch.cat(rows, dim=0), full, rtol=1e-5, atol=1e-5)


# =============================================================================
# 2. RMSNorm and RoPE
# =============================================================================


def test_rmsnorm_matches_reference():
    """The src RMSNorm is bit-equal to the reference in BF16."""
    cfg = src_config(PINNED_CONFIG)
    g = torch.Generator().manual_seed(0)
    x = (4.0 * torch.randn(64, cfg.hidden_size, generator=g)).to(torch.bfloat16)
    weight = (1.0 + 0.1 * torch.randn(cfg.hidden_size, generator=g)).to(torch.bfloat16)
    norm = src_module("model").MiniCPMRMSNorm(
        cfg.hidden_size, cfg.rms_norm_eps, torch.bfloat16
    )
    with torch.no_grad():
        norm.weight.copy_(weight)
        got = norm(x)
    want = ref.rms_norm_ref(x, weight, cfg.rms_norm_eps)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)


def test_rope_matches_remote_code(metadata_dir):
    """The src RoPE tables equal the remote tables at positions 0 to 4095."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg = src_config(PINNED_CONFIG)
    with remote_modeling_code():
        remote_cls = get_class_from_dynamic_module(
            "modeling_minicpm.MiniCPMRotaryEmbedding", metadata_dir
        )
    remote = remote_cls(
        cfg.head_dim,
        max_position_embeddings=cfg.max_position_embeddings,
        base=cfg.rope_theta,
    )
    positions = torch.arange(cfg.max_position_embeddings)
    rotary = src_module("model").MiniCPMRotaryEmbedding(cfg)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(cos, remote.cos_cached, rtol=0, atol=2e-6)
    torch.testing.assert_close(sin, remote.sin_cached, rtol=0, atol=2e-6)
    ref_cos, ref_sin = ref.rope_cos_sin_ref(positions, cfg.head_dim, cfg.rope_theta)
    torch.testing.assert_close(cos, ref_cos, rtol=0, atol=2e-6)
    torch.testing.assert_close(sin, ref_sin, rtol=0, atol=2e-6)

    # The kernels get the tables in the model dtype.
    cos16, sin16 = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert torch.equal(cos16, cos.to(torch.bfloat16))
    assert torch.equal(sin16, sin.to(torch.bfloat16))


# =============================================================================
# 3. KV write of padding slots
# =============================================================================


def test_prefill_padding_slots_write_the_null_block():
    """Padding slots (-1) go to the null block; the sequence blocks are kept."""
    attention_cls = src_module("model").MiniCPMAttention
    num_blocks, nkh, head_dim, tokens = 4, 2, 8, 6
    # 4 real tokens at slots 32..35 (block 1), then 2 padding slots.
    slots = torch.tensor([32, 33, 34, 35, -1, -1], dtype=torch.long)
    fake = types.SimpleNamespace(
        k_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        v_cache=torch.zeros(num_blocks, nkh, BLOCK_SIZE, head_dim),
        head_dim=head_dim,
        num_key_value_heads_per_rank=nkh,
    )
    # Head h, token t has the value 10 * h + t + 1.
    k = (
        10.0 * torch.arange(nkh)[:, None, None]
        + torch.arange(1, tokens + 1)[None, :, None]
    ).expand(nkh, tokens, head_dim)
    v = -k
    attention_cls._write_paged_kv_cache(fake, k, v, slots, BLOCK_SIZE)

    for h in range(nkh):
        for t in range(4):
            assert torch.all(fake.k_cache[1, h, t] == 10 * h + t + 1)
            assert torch.all(fake.v_cache[1, h, t] == -(10 * h + t + 1))
        # The rest of block 1 and the last block (where -1 would wrap) are
        # untouched.
        assert torch.all(fake.k_cache[1, h, 4:] == 0)
        # The padding tokens went to slot 0 of the null block.
        assert fake.k_cache[NULL_BLOCK, h, 0, 0].item() in (10 * h + 5, 10 * h + 6)
        assert torch.all(fake.k_cache[NULL_BLOCK, h, 1:] == 0)
    assert torch.all(fake.k_cache[num_blocks - 1] == 0)
    assert torch.all(fake.k_cache[2] == 0)


# =============================================================================
# 4. to 6. Attention and MLP on CPU ranks
# =============================================================================

PREFILL_LEN = 256
DECODE_STEPS = 4
SEGMENTED_PREFILL_LEN = 600
SEGMENTED_DECODE_STEPS = 2


def _check_attention(prefill_out, decode_out, goldens, prefill_len, label):
    for s, (pre, dec) in enumerate(zip(prefill_out, decode_out)):
        fp32, bf16 = goldens["fp32"][s], goldens["bf16"][s]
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


def test_layer_checkpoint_geometry(layer_checkpoint):
    """The layer checkpoint has the attention and MLP geometry of MiniCPM-2B."""
    config = read_raw_config(layer_checkpoint)
    for key in ("hidden_size", "num_attention_heads", "intermediate_size"):
        assert config[key] == PINNED_CONFIG[key]
    attn_heads = config["num_attention_heads"] // DEVICE_TP
    assert attn_heads == 18
    assert src_module("model")._o_proj_head_groups(attn_heads) == 2


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_prefill_decode(layer_checkpoint, nki_simulator):
    prefill_out, decode_out = run_attention(
        layer_checkpoint,
        DEVICE_TP,
        PREFILL_LEN,
        DECODE_STEPS,
        1,
        nki_simulator=nki_simulator,
    )
    goldens = attention_goldens(layer_checkpoint, PREFILL_LEN + DECODE_STEPS, 1)
    _check_attention(prefill_out, decode_out, goldens, PREFILL_LEN, "tp2")


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_attention_segmented_prefill(layer_checkpoint, nki_simulator):
    prefill_out, decode_out = run_attention(
        layer_checkpoint,
        DEVICE_TP,
        SEGMENTED_PREFILL_LEN,
        SEGMENTED_DECODE_STEPS,
        1,
        nki_simulator=nki_simulator,
        segmented=True,
    )
    goldens = attention_goldens(
        layer_checkpoint, SEGMENTED_PREFILL_LEN + SEGMENTED_DECODE_STEPS, 1
    )
    _check_attention(
        prefill_out, decode_out, goldens, SEGMENTED_PREFILL_LEN, "segmented tp2"
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", [True, False], ids=["nki", "torch"])
def test_mlp(layer_checkpoint, nki_simulator):
    hidden = PINNED_CONFIG["hidden_size"]
    inputs = [sample_hidden(i, n, hidden) for i, n in enumerate((PREFILL_LEN, 4))]
    outputs = run_mlp(layer_checkpoint, DEVICE_TP, inputs, nki_simulator)
    goldens = mlp_goldens(layer_checkpoint, inputs)
    for i, out in enumerate(outputs):
        assert_within_bf16_error(
            f"mlp tp2 tokens {inputs[i].shape[0]}",
            out,
            goldens["fp32"][i],
            goldens["bf16"][i],
        )
