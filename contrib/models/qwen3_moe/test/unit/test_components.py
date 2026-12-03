# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen3-MoE component tests (CPU): the prefill router and the KV cache writes.

1. Router (``src/router.py``):

   - ``test_torch_router_matches_hf_router``: the PyTorch path picks the same
     experts as the HF ``Qwen3MoeTopKRouter`` in FP32 on the same BF16 inputs,
     with the same renormalized weights, scattered to a ``[T, E]`` matrix.
   - ``test_router_kernel_gate``: the ``router_topk`` kernel path is off on
     CPU and on a platform other than Trn2, and on device it follows the
     kernel limits (top-k, expert count, hidden size and token count).
   - ``test_router_kernel_call``: on an admitted input the router calls the
     kernel with the softmax -> top-k -> renorm flags, BF16 inputs, a
     contiguous weight, and the launch grid and token sharding of the LNC
     degree. The kernel itself is replaced by a stub: no device is needed.
   - ``test_router_rejects_bad_inputs``: shape and top-k errors.

2. KV cache writes with padding slots (``slot_mapping`` -1):

   - ``test_prefill_kv_write_sends_padding_to_null_block``: a padding token of
     a prefill writes to the null block, not to the last block of the cache.
   - ``test_decode_kv_write_sends_padding_to_null_block``: the same for a
     padding row of a decode batch, with 1 KV head per rank (the layout of the
     real model at TP 16) and with 2 KV heads per rank.

No Neuron hardware and no checkpoint are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_moe/test/unit/test_components.py -v
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_qwen3_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_test_utils()

# The module names under which the loader registers ``src/``. ``mock.patch``
# needs them as strings.
_SRC_MODEL = f"{_local_src.SRC_PACKAGE}.model"
_SRC_ROUTER = f"{_local_src.SRC_PACKAGE}.router"

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

# The real router geometry: 2048 hidden, 128 experts, top-8.
HIDDEN = 2048
NUM_EXPERTS = 128
TOP_K = 8


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


@contextlib.contextmanager
def _fake_tp(world_size: int = 1, rank: int = 0):
    """Give the model a TP group of ``world_size`` without a process group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = MagicMock()
    with patch(f"{_SRC_MODEL}.get_tp_group", return_value=group):
        yield group


def _router_inputs(num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 hidden states ``[T, H]`` and an HF-layout BF16 gate weight ``[E, H]``."""
    hidden = torch.randn(num_tokens, HIDDEN).to(torch.bfloat16)
    gate = (0.05 * torch.randn(NUM_EXPERTS, HIDDEN)).to(torch.bfloat16)
    return hidden, gate


def _hf_router(hidden: torch.Tensor, gate: torch.Tensor):
    """The HF ``Qwen3MoeTopKRouter`` in FP32 with the given BF16 weight."""
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

    config = _utils.tiny_hf_config(
        hidden_size=HIDDEN, num_experts=NUM_EXPERTS, num_experts_per_tok=TOP_K
    )
    router = Qwen3MoeTopKRouter(config)
    with torch.no_grad():
        router.weight.copy_(gate.float())
        _, scores, indices = router(hidden.float())
    return scores, indices


# =============================================================================
# 1. Router
# =============================================================================


@pytest.mark.parametrize("num_tokens", [1, 128, 300])
def test_torch_router_matches_hf_router(num_tokens: int):
    """Same experts and renormalized weights as the HF FP32 router."""
    router = _local_src.load("router")
    hidden, gate = _router_inputs(num_tokens)

    affinities = router.softmax_topk_renorm_router(hidden, gate.T, TOP_K)
    assert affinities.shape == (num_tokens, NUM_EXPERTS)
    assert affinities.dtype == torch.float32

    hf_scores, hf_indices = _hf_router(hidden, gate)
    # Exactly top_k experts per token, and they are the HF experts.
    assert bool((affinities > 0).sum(dim=-1).eq(TOP_K).all())
    chosen = torch.sort(torch.topk(affinities, TOP_K, dim=-1).indices, dim=-1).values
    torch.testing.assert_close(chosen, torch.sort(hf_indices, dim=-1).values)
    # The renormalized weights sum to 1 and match HF at the chosen experts.
    torch.testing.assert_close(
        affinities.sum(dim=-1), torch.ones(num_tokens), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        affinities.gather(1, hf_indices), hf_scores, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "num_tokens, top_k, num_experts, hidden, admitted",
    [
        pytest.param(128, 8, 128, 2048, True, id="tp16-2048-bucket"),
        pytest.param(64, 8, 128, 2048, True, id="small-T"),
        pytest.param(2048, 8, 128, 2048, True, id="T-2048"),
        pytest.param(384, 8, 128, 2048, True, id="T-384"),
        pytest.param(200, 8, 128, 2048, False, id="T-not-multiple-of-128"),
        pytest.param(4096, 8, 128, 2048, False, id="T-over-2048"),
        pytest.param(128, 9, 128, 2048, False, id="top-k-9"),
        pytest.param(128, 8, 640, 2048, False, id="640-experts"),
        pytest.param(128, 8, 128, 2000, False, id="hidden-2000"),
    ],
)
def test_router_kernel_gate(num_tokens, top_k, num_experts, hidden, admitted):
    """The kernel gate follows the platform and the kernel limits."""
    router = _local_src.load("router")
    x = torch.zeros(num_tokens, hidden, dtype=torch.bfloat16)
    w = torch.zeros(hidden, num_experts, dtype=torch.bfloat16)

    # CPU mode without the NKI simulator: never the kernel.
    assert not router.can_use_router_kernel(x, w, top_k)

    with patch(f"{_SRC_ROUTER}.can_run_kernel", return_value=True):
        with patch(f"{_SRC_ROUTER}._is_router_kernel_platform", return_value=True):
            assert router.can_use_router_kernel(x, w, top_k) is admitted
        # A platform other than Trn2: never the kernel.
        with patch(f"{_SRC_ROUTER}._is_router_kernel_platform", return_value=False):
            assert not router.can_use_router_kernel(x, w, top_k)


@pytest.mark.parametrize("platform, expected", [("trn2", True), ("trn3", False)])
def test_router_kernel_platform(platform: str, expected: bool):
    """Only a Trn2 platform target admits the kernel."""
    router = _local_src.load("router")
    with patch(f"{_SRC_ROUTER}.get_platform_target", return_value=platform):
        assert router._is_router_kernel_platform() is expected
    with patch(f"{_SRC_ROUTER}.get_platform_target", side_effect=RuntimeError("x")):
        assert router._is_router_kernel_platform() is False


@pytest.mark.parametrize(
    "lnc, num_tokens, shard_on_tokens",
    [(2, 128, True), (2, 64, False), (1, 128, False)],
)
def test_router_kernel_call(lnc: int, num_tokens: int, shard_on_tokens: bool):
    """The kernel call: flags, dtypes, a contiguous weight, the LNC grid."""
    router = _local_src.load("router")
    hidden, gate = _router_inputs(num_tokens)
    expected = torch.rand(num_tokens, NUM_EXPERTS)

    calls = []

    class _Kernel:
        def __getitem__(self, grid):
            def run(**kwargs):
                calls.append((grid, kwargs))
                return (
                    kwargs["router_logits"],
                    kwargs["expert_index"],
                    expected,
                )

            return run

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_ROUTER}.can_run_kernel", return_value=True))
        stack.enter_context(
            patch(f"{_SRC_ROUTER}._is_router_kernel_platform", return_value=True)
        )
        stack.enter_context(
            patch(f"{_SRC_ROUTER}.get_logical_nc_config", return_value=lnc)
        )
        stack.enter_context(patch(f"{_SRC_ROUTER}.wrap_nki", return_value=_Kernel()))
        out = router.softmax_topk_renorm_router(hidden, gate.T, TOP_K)

    assert out is expected
    assert len(calls) == 1
    grid, kwargs = calls[0]
    assert grid == lnc
    assert kwargs["shard_on_tokens"] is shard_on_tokens
    assert kwargs["act_fn"] == router.RouterActFnType.SOFTMAX
    assert kwargs["router_pre_norm"] is True
    assert kwargs["norm_topk_prob"] is True
    assert kwargs["k"] == TOP_K
    assert kwargs["x_hbm_layout"] == 1
    assert kwargs["w_bias"] is None
    assert kwargs["x"].dtype == torch.bfloat16
    assert kwargs["w"].dtype == torch.bfloat16
    assert kwargs["w"].is_contiguous()
    torch.testing.assert_close(kwargs["w"], gate.T, rtol=0, atol=0)
    assert kwargs["expert_affinities"].shape == (num_tokens, NUM_EXPERTS)
    assert kwargs["expert_affinities"].dtype == torch.float32


def test_router_rejects_bad_inputs():
    router = _local_src.load("router")
    hidden, gate = _router_inputs(4)
    with pytest.raises(ValueError, match="hidden size"):
        router.softmax_topk_renorm_router(hidden[:, :100], gate.T, TOP_K)
    with pytest.raises(ValueError, match="top_k"):
        router.softmax_topk_renorm_router(hidden, gate.T, NUM_EXPERTS + 1)
    with pytest.raises(ValueError, match=r"\[T, H\]"):
        router.softmax_topk_renorm_router(hidden[None], gate.T, TOP_K)


# =============================================================================
# 2. KV cache writes with padding slots
# =============================================================================


def _small_attention(num_kv_heads: int):
    """A one-layer attention of the model, at TP 1, with small random weights."""
    model = _local_src.load("model")
    config = _local_src.load("config").Qwen3MoeConfig.from_configs(
        _utils.tiny_hf_config(num_attention_heads=4, num_key_value_heads=num_kv_heads)
    )
    with _fake_tp():
        attn = model.Qwen3MoeAttention(config, layer_idx=0)
    with torch.no_grad():
        for param in attn.parameters():
            param.copy_((0.05 * torch.randn_like(param, dtype=torch.float32)))
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
    rope = model.Qwen3MoeRotaryEmbedding(config)
    return config, attn, rope


def test_prefill_kv_write_sends_padding_to_null_block():
    """A padding slot (-1) of a prefill must not write into the last block.

    ``slot // block_size`` maps -1 to block -1, the last block, which then
    holds the K/V of a padding token. The model maps the slots through
    ``paged_slot_indices``, which sends -1 to the null block (block 0).
    """
    config, attn, rope = _small_attention(num_kv_heads=1)
    num_blocks, block_size, real, pad = 4, 8, 12, 4
    shape = (num_blocks, 1, block_size, config.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    # The real tokens go to blocks 1 and 2. Block 3 stays free.
    slots = torch.cat(
        [torch.arange(block_size, block_size + real), torch.full((pad,), -1)]
    )
    positions = torch.cat(
        [torch.arange(real), torch.full((pad,), real - 1, dtype=torch.long)]
    )
    metadata = {
        "layers.0.self_attn": {
            "max_query_len": real + pad,
            "decode_token_threshold": 1,
            "slot_mapping": slots,
            "block_size": block_size,
            "block_table_tensor": torch.tensor([[1, 2, 0, 0]]),
        }
    }
    hidden = torch.randn(real + pad, config.hidden_size).to(torch.bfloat16)
    with torch.no_grad():
        out = attn.forward_prefill(
            hidden, positions, rope(positions, hidden.device, hidden.dtype), metadata
        )

    assert out.shape == hidden.shape
    assert bool(torch.isfinite(out.float()).all())
    assert not attn.k_cache[3].any(), "a padding token wrote into the last block"
    assert not attn.v_cache[3].any(), "a padding token wrote into the last block"
    k_real = attn.k_cache[1:3].transpose(0, 1).reshape(1, -1, config.head_dim)
    assert bool(k_real[:, :real].float().abs().sum(-1).gt(0).all())


@pytest.mark.parametrize("num_kv_heads", [1, 2], ids=["1-kv-head", "2-kv-heads"])
def test_decode_kv_write_sends_padding_to_null_block(num_kv_heads: int):
    """A padding row (slot -1) of a decode batch must not write into the last block."""
    config, attn, rope = _small_attention(num_kv_heads)
    # 8 blocks of 32 tokens per sequence: a 256-token decode context, as the
    # decode mask needs. Block 0 is the null block, blocks 1 to 8 hold the
    # real sequence, and block 9 is free.
    block_size, blocks_per_seq = 32, 8
    num_blocks = blocks_per_seq + 2
    shape = (num_blocks, num_kv_heads, block_size, config.head_dim)
    attn.k_cache = (0.1 * torch.randn(shape)).to(torch.bfloat16)
    attn.v_cache = (0.1 * torch.randn(shape)).to(torch.bfloat16)
    attn.k_cache[-1].zero_()
    attn.v_cache[-1].zero_()
    before_k = attn.k_cache.clone()

    # Row 0 is a real sequence at position 40 (block 2, offset 8). Row 1 is a
    # padding row of the decode bucket: null block table, slot -1.
    position = 40
    block_table = torch.zeros(2, blocks_per_seq, dtype=torch.int32)
    block_table[0] = torch.arange(1, blocks_per_seq + 1)
    slots = torch.tensor([2 * block_size + position % block_size, -1])
    positions = torch.tensor([position, 0], dtype=torch.long)
    metadata = {
        "layers.0.self_attn": {
            "max_query_len": 1,
            "decode_token_threshold": 1,
            "slot_mapping": slots,
            "block_size": block_size,
            "max_blocks_per_seq": blocks_per_seq,
            "block_table_tensor": block_table,
        }
    }
    hidden = torch.randn(2, config.hidden_size).to(torch.bfloat16)
    with torch.no_grad():
        out = attn.forward_decode(
            hidden, positions, rope(positions, hidden.device, hidden.dtype), metadata
        )

    assert out.shape == hidden.shape
    assert bool(torch.isfinite(out[0].float()).all())
    assert not attn.k_cache[-1].any(), "a padding row wrote into the last block"
    assert not attn.v_cache[-1].any(), "a padding row wrote into the last block"
    # The real token is written at its slot, and no other slot of the real
    # sequence changes.
    changed = (attn.k_cache != before_k).any(dim=-1)  # [blocks, heads, block_size]
    assert bool(changed[2, :, position % block_size].all())
    changed[2, :, position % block_size] = False
    changed[0] = False  # the null block takes the padding row
    assert not changed.any()
