# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mellum component tests against the transformers Mellum modules (CPU mode).

These tests need no Neuron device and no Mellum weights. CPU mode runs the
PyTorch paths of the kernels, so these tests check the model code, not the NKI
kernels. They check:

1. RoPE. The YaRN table of the full-attention layers and the default table of
   the sliding layers match the transformers ``MellumRotaryEmbedding`` of the
   pinned config.
2. Router. The exact fp32 top-k selection of the decode router matches the
   transformers router (softmax, top-8, renormalization), the bf16 split is
   exact, and the split router logits match an fp32 matmul.
3. MoE block. The prefill path (``NF.router``, blockwise mapping and
   ``NF.moe_cte``) and the decode path (fp32 router and the PyTorch expert
   path) match the transformers RMSNorm and ``MellumSparseMoeBlock``.
4. Attention. The prefill path with the sliding window matches the
   transformers ``MellumAttention`` past the window, and a padding slot (-1)
   writes to the null block, not to the last KV block.
5. Helpers. The fp32 output projection, the decode block-table padding and
   the decode positions of the sliding layers.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/mellum/test/unit/ -v
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_mellum_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mellum_test_utils")

_SRC_MODEL = f"{_local_src.SRC_PACKAGE}.model"
_PARALLEL_STATE = "vllm_neuron.parallel.neuron_parallel_state"

# Accuracy rule of the three-way checks: the largest error of the Neuron
# model code against FP32 must be at most LINF_RATIO times the largest error
# of the transformers BF16 module against FP32. The BF16 error has a floor of
# BASE_FLOOR_FRACTION of the largest FP32 value, about one BF16 ULP.
LINF_RATIO = 3.0
BASE_FLOOR_FRACTION = 0.01


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


def _tiny_hf_config(**overrides):
    """A small Mellum config: 8 experts, top-2, a 32-token window."""
    cfg = dict(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        layer_types=["sliding_attention", "full_attention"],
        mlp_layer_types=["sparse", "sparse"],
        sliding_window=32,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 128,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.1,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
        dtype="bfloat16",
    )
    cfg.update(overrides)
    return utils.hf_config(**cfg)


@contextlib.contextmanager
def _single_rank():
    """Give the model code a TP group of one rank, without EP."""
    group = MagicMock()
    group.world_size = 1
    group.rank_in_group = 0
    group.device_group = MagicMock()
    vllm_config = MagicMock()
    vllm_config.parallel_config.enable_expert_parallel = False
    vllm_config.parallel_config.data_parallel_size = 1
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch(f"{_SRC_MODEL}.get_tp_group", return_value=group))
        stack.enter_context(
            patch("vllm.config.get_current_vllm_config", return_value=vllm_config)
        )
        stack.enter_context(
            patch(f"{_PARALLEL_STATE}.get_neuron_mlp_tp_group", return_value=group)
        )
        yield group


def _assert_three_way(got: torch.Tensor, fp32: torch.Tensor, bf16: torch.Tensor):
    got, fp32, bf16 = got.float(), fp32.float(), bf16.float()
    tgt_err = (got - fp32).abs().max().item()
    base_err = max(
        (bf16 - fp32).abs().max().item(),
        BASE_FLOOR_FRACTION * fp32.abs().max().item(),
    )
    print(f"tgt_linf={tgt_err:.5f} base_linf={base_err:.5f}")
    assert tgt_err <= LINF_RATIO * base_err, (
        f"The error {tgt_err:.5f} against FP32 is more than {LINF_RATIO}x the "
        f"BF16 reference error {base_err:.5f}."
    )


# =============================================================================
# 1. RoPE
# =============================================================================


class TestRope:
    @pytest.mark.parametrize("layer_type", ["full_attention", "sliding_attention"])
    def test_rope_matches_hf(self, layer_type):
        """Same inverse frequencies, scaling and cos/sin as transformers."""
        from transformers.models.mellum.modeling_mellum import MellumRotaryEmbedding

        model = _local_src.load("model")
        MellumConfig = _local_src.load("config").MellumConfig

        hf_cfg = utils.hf_config()
        cfg = MellumConfig.from_configs(hf_cfg)
        params = (
            cfg.full_rope_parameters
            if layer_type == "full_attention"
            else cfg.sliding_rope_parameters
        )
        ours = model.MellumRotaryEmbedding(params, cfg.head_dim)
        hf = MellumRotaryEmbedding(hf_cfg)

        torch.testing.assert_close(
            ours.inv_freq,
            getattr(hf, f"{layer_type}_inv_freq").float(),
            rtol=1e-6,
            atol=0,
        )
        assert ours.attention_scaling == pytest.approx(
            getattr(hf, f"{layer_type}_attention_scaling"), rel=1e-12
        )
        expected_scaling = 1.2772588722239782 if layer_type == "full_attention" else 1.0
        assert ours.attention_scaling == pytest.approx(expected_scaling, rel=1e-12)

        positions = torch.tensor([0, 1, 17, 1023, 1024, 1500, 2047, 8191, 9000])
        cos, sin = ours(positions, torch.device("cpu"), torch.float32)
        x = torch.zeros(1, len(positions), cfg.head_dim)
        hf_cos, hf_sin = hf(x, positions[None], layer_type)
        torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=2e-6)
        torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=2e-6)

    def test_unsupported_rope_type_raises(self):
        model = _local_src.load("model")
        with pytest.raises(ValueError, match="not supported"):
            model.compute_rope_inv_freq(
                {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0}, 128
            )


# =============================================================================
# 2. Router
# =============================================================================


def _hf_router_affinities(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """The transformers router as dense [B, E] affinities (0 outside the top-k)."""
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probs, top_k, dim=-1)
    values = values / values.sum(dim=-1, keepdim=True)
    return torch.zeros_like(probs).scatter(-1, indices, values)


class TestRouter:
    def _moe(self, cfg=None):
        MellumConfig = _local_src.load("config").MellumConfig
        model = _local_src.load("model")
        cfg = MellumConfig.from_configs(cfg or utils.hf_config())
        with _single_rank():
            return model.MellumSparseMoeBlock(cfg)

    def test_exact_topk_softmax_matches_hf_router(self):
        moe = self._moe()
        logits = torch.randn(32, 64)
        got = moe._exact_topk_softmax(logits)
        torch.testing.assert_close(
            got, _hf_router_affinities(logits, 8), rtol=1e-6, atol=1e-7
        )
        assert torch.equal((got > 0).sum(-1), torch.full((32,), 8))

    def test_exact_topk_softmax_breaks_ties_to_the_lower_index(self):
        """Experts 7 and 9 tie for the 8th place: expert 7 is selected."""
        moe = self._moe()
        logits = torch.full((1, 64), -5.0)
        logits[0, :7] = torch.linspace(3.0, 1.0, 7)
        logits[0, 7] = 0.5
        logits[0, 9] = 0.5
        got = moe._exact_topk_softmax(logits)
        assert got[0, 7] > 0
        assert got[0, 9] == 0
        assert got[0].sum().item() == pytest.approx(1.0, abs=1e-6)

    def test_split_bf16_exact_is_exact(self):
        moe = _local_src.load("model").MellumSparseMoeBlock
        x = torch.randn(64, 2304) * 7.0
        parts = moe._split_bf16_exact(x)
        assert torch.equal(parts[0] + parts[1] + parts[2], x)
        for part in parts:
            assert torch.equal(part.to(torch.bfloat16).float(), part)

    def test_exact_router_logits_match_fp32_matmul(self):
        moe = self._moe()
        with torch.no_grad():
            moe.router_weight.copy_(torch.randn(64, 2304).to(torch.bfloat16))
        x = torch.randn(4, 2304)
        got = moe._exact_router_logits(x)
        ref = (x.double() @ moe.router_weight.double().T).float()
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-4)


# =============================================================================
# 3. MoE block against transformers
# =============================================================================


class TestMoeBlock:
    def _build(self):
        from transformers.models.mellum.modeling_mellum import (
            MellumRMSNorm,
            MellumSparseMoeBlock,
        )

        MellumConfig = _local_src.load("config").MellumConfig
        model = _local_src.load("model")
        hf_cfg = _tiny_hf_config()
        E, H, I = 8, 256, 64  # noqa: E741

        hf_norm = MellumRMSNorm(H, eps=hf_cfg.rms_norm_eps)
        hf_moe = MellumSparseMoeBlock(hf_cfg)
        with torch.no_grad():
            hf_norm.weight.copy_(1.0 + 0.1 * torch.randn(H))
            # A larger router weight gives clear gaps between the expert
            # scores, so BF16 rounding does not change the expert choice.
            hf_moe.gate.weight.copy_(0.5 * torch.randn(E, H))
            hf_moe.experts.gate_up_proj.copy_(0.05 * torch.randn(E, 2 * I, H))
            hf_moe.experts.down_proj.copy_(0.05 * torch.randn(E, H, I))
        hf_norm, hf_moe = hf_norm.to(torch.bfloat16), hf_moe.to(torch.bfloat16)

        with _single_rank():
            moe = model.MellumSparseMoeBlock(MellumConfig.from_configs(hf_cfg))
        gu = hf_moe.experts.gate_up_proj.data
        with torch.no_grad():
            moe.post_attention_layernorm.weight.copy_(hf_norm.weight)
            moe.router_weight.copy_(hf_moe.gate.weight)
            moe.gate_up_proj_weight.copy_(
                torch.cat([gu[:, :I, :], gu[:, I:, :]], dim=1).transpose(1, 2)
            )
            moe.down_proj_weight.copy_(hf_moe.experts.down_proj.data.transpose(1, 2))
        return moe, hf_norm, hf_moe

    @staticmethod
    def _hf(hf_norm, hf_moe, hidden, dtype):
        norm = hf_norm.to(dtype)
        block = hf_moe.to(dtype)
        with torch.no_grad():
            return block(norm(hidden.to(dtype))[None])[0].float()

    def test_prefill_matches_hf(self):
        moe, hf_norm, hf_moe = self._build()
        hidden = torch.randn(256, 256).to(torch.bfloat16)
        positions = torch.arange(256)
        with torch.no_grad():
            got = moe.forward_prefill(hidden, positions)
        assert got.shape == hidden.shape and got.dtype == torch.bfloat16
        fp32 = self._hf(hf_norm, hf_moe, hidden, torch.float32)
        bf16 = self._hf(hf_norm, hf_moe, hidden, torch.bfloat16)
        _assert_three_way(got, fp32, bf16)

    def test_decode_matches_hf(self):
        moe, hf_norm, hf_moe = self._build()
        hidden = torch.randn(4, 256).to(torch.bfloat16)
        with torch.no_grad():
            got = moe.forward_decode(hidden)
        assert got.shape == hidden.shape and got.dtype == torch.bfloat16
        fp32 = self._hf(hf_norm, hf_moe, hidden, torch.float32)
        bf16 = self._hf(hf_norm, hf_moe, hidden, torch.bfloat16)
        _assert_three_way(got, fp32, bf16)


# =============================================================================
# 4. Attention
# =============================================================================


def _attention_pair(layer_idx: int):
    """The Neuron attention of one layer and the transformers attention."""
    from transformers.models.mellum.modeling_mellum import MellumAttention

    MellumConfig = _local_src.load("config").MellumConfig
    model = _local_src.load("model")
    hf_cfg = _tiny_hf_config()
    hf_cfg._attn_implementation = "eager"
    hf_attn = MellumAttention(hf_cfg, layer_idx)
    with torch.no_grad():
        for name, param in hf_attn.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.copy_(0.05 * torch.randn_like(param))
    hf_attn = hf_attn.to(torch.bfloat16).eval()

    cfg = MellumConfig.from_configs(hf_cfg)
    with _single_rank():
        attn = model.MellumAttention(cfg, layer_idx=layer_idx)
    with torch.no_grad():
        attn.qkv_proj_weight.copy_(
            torch.cat(
                [
                    hf_attn.q_proj.weight,
                    hf_attn.k_proj.weight,
                    hf_attn.v_proj.weight,
                ],
                dim=0,
            ).T
        )
        attn.o_proj_weight.copy_(hf_attn.o_proj.weight.T)
        attn.q_norm.weight.copy_(hf_attn.q_norm.weight)
        attn.k_norm.weight.copy_(hf_attn.k_norm.weight)
    rope = model.MellumRotaryEmbedding(
        cfg.sliding_rope_parameters
        if cfg.layer_types[layer_idx] == "sliding_attention"
        else cfg.full_rope_parameters,
        cfg.head_dim,
    )
    return attn, hf_attn, hf_cfg, rope


def _prefill_metadata(layer_idx, slots, block_size, block_table, num_tokens):
    return {
        f"layers.{layer_idx}.self_attn": {
            "max_query_len": num_tokens,
            "decode_token_threshold": 1,
            "slot_mapping": slots,
            "block_size": block_size,
            "block_table_tensor": block_table,
        }
    }


class TestAttention:
    def test_sliding_prefill_matches_hf_past_the_window(self):
        """96 tokens with a 32-token window: every query after 32 drops keys."""
        from transformers.models.mellum.modeling_mellum import MellumRotaryEmbedding

        attn, hf_attn, hf_cfg, rope = _attention_pair(layer_idx=0)
        assert attn.sliding_window == 32
        T, block_size, num_blocks = 96, 32, 4
        cache_shape = (num_blocks, 2, block_size, 128)
        attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
        hidden = torch.randn(T, 256).to(torch.bfloat16)
        positions = torch.arange(T)
        metadata = _prefill_metadata(
            0,
            torch.arange(block_size, block_size + T),
            block_size,
            torch.tensor([[1, 2, 3, 0]]),
            T,
        )
        with torch.no_grad():
            got = attn.forward_prefill(
                hidden,
                positions,
                rope(positions, hidden.device, hidden.dtype),
                metadata,
            )

        def hf_out(dtype):
            module = hf_attn.to(dtype)
            x = hidden.to(dtype)[None]
            cos, sin = MellumRotaryEmbedding(hf_cfg)(
                x, positions[None], "sliding_attention"
            )
            i = torch.arange(T)[:, None]
            j = torch.arange(T)[None, :]
            allowed = (j <= i) & (i - j < 32)
            mask = torch.zeros(T, T, dtype=dtype)
            mask[~allowed] = torch.finfo(dtype).min
            with torch.no_grad():
                out, _ = module(x, (cos, sin), mask[None, None])
            return out[0].float()

        _assert_three_way(got, hf_out(torch.float32), hf_out(torch.bfloat16))

    def test_prefill_kv_write_sends_padding_to_null_block(self):
        """A padding slot (-1) must not write into the last KV block.

        ``slot // block_size`` maps -1 to block -1, the last block, which then
        holds the K/V of a padding token. The model maps the slots through
        ``paged_slot_indices``, which sends -1 to the null block (slot 0).
        """
        attn, _, _, rope = _attention_pair(layer_idx=1)
        num_blocks, block_size, real, pad = 4, 8, 12, 4
        shape = (num_blocks, 2, block_size, 128)
        attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
        # The real tokens go to blocks 1 and 2. Block 3 stays free.
        slots = torch.cat(
            [torch.arange(block_size, block_size + real), torch.full((pad,), -1)]
        )
        positions = torch.cat([torch.arange(real), torch.zeros(pad, dtype=torch.long)])
        hidden = torch.randn(real + pad, 256).to(torch.bfloat16)
        metadata = _prefill_metadata(
            1, slots, block_size, torch.tensor([[1, 2, 0, 0]]), real + pad
        )
        with torch.no_grad():
            out = attn.forward_prefill(
                hidden,
                positions,
                rope(positions, hidden.device, hidden.dtype),
                metadata,
            )

        assert out.shape == hidden.shape
        assert bool(torch.isfinite(out.float()).all())
        assert not attn.k_cache[3].any(), "a padding token wrote into the last block"
        assert not attn.v_cache[3].any(), "a padding token wrote into the last block"
        k_blocks = attn.k_cache[1:3].transpose(0, 1).reshape(2, -1, 128)
        assert bool(k_blocks[:, :real].float().abs().sum(-1).gt(0).all())


# =============================================================================
# 5. Helpers
# =============================================================================


class TestHelpers:
    def test_o_proj_fp32_cpu_path_is_an_fp32_matmul(self):
        o_proj = _local_src.load("o_proj_fp32")
        attention = torch.randn(2, 128, 5).to(torch.bfloat16)
        weight = torch.randn(256, 64).to(torch.bfloat16)
        assert not o_proj.can_use_o_proj_fp32_kernel(attention, weight)
        out = o_proj.o_proj_fp32(attention, weight)
        assert out.dtype == torch.float32 and tuple(out.shape) == (5, 64)
        flat = attention.permute(2, 0, 1).reshape(5, 256).double()
        torch.testing.assert_close(
            out.double(), flat @ weight.double(), rtol=1e-6, atol=1e-5
        )

    def test_kernel_module_exports_the_nki_kernel(self):
        kernels = _local_src.load("kernels")
        assert callable(kernels.o_proj_fp32_partial)

    def test_reduce_partials_fp32_rounds_once(self):
        model = _local_src.load("model")
        seen = []

        def reduce_fn(t):
            seen.append(t.dtype)
            return t * 16

        out = model.reduce_partials_fp32(
            torch.ones(2, 4, dtype=torch.bfloat16), reduce_fn
        )
        assert seen == [torch.float32]
        assert out.dtype == torch.bfloat16 and out[0, 0].item() == 16.0

    def test_decode_block_table_padding(self):
        model = _local_src.load("model")
        # 36 blocks of 32 tokens (the trimmed table of a 1024-token window)
        # pad to 40 blocks: 1280 tokens, a multiple of 256.
        assert model.decode_num_blocks(36, 32) == 40
        assert model.decode_num_blocks(64, 32) == 64
        assert model.decode_num_blocks(5, 16) == 16
        table = torch.arange(72).view(2, 36)
        padded = model.pad_decode_block_table(table, 36, 32)
        assert tuple(padded.shape) == (2, 40)
        assert torch.equal(padded[:, :36], table)
        assert torch.equal(padded[:, 36:], table[:, -1:].expand(2, 4))
        same = torch.arange(64).view(1, 64)
        assert model.pad_decode_block_table(same, 64, 32) is same

    def test_swa_decode_positions_use_the_trimmed_frame(self):
        model = _local_src.load("model")
        positions = torch.tensor([1100, 5, 3])
        offsets = torch.tensor([64, 0, 32])
        pos, start = model._swa_decode_positions(
            positions, {"swa_kv_pos_offset": offsets}, 3, 1, 1024
        )
        assert pos.tolist() == [[1036, 5, 0]]
        assert start.tolist() == [[13, 0, 0]]
        pos, start = model._swa_decode_positions(positions, {}, 3, 1, 1024)
        assert pos.tolist() == [[1100, 5, 3]]
        assert start.tolist() == [[77, 0, 0]]
