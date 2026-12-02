# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Glm4MoeLite component tests against transformers (CPU mode, TP 1).

Each test builds one component of the model in ``src/model.py`` from the
weights of the transformers module of the tiny config, loads the weights with
the model's own loaders (from the per-expert checkpoint layout), and compares
the output with the transformers module in FP32 and in BF16 (three-way). CPU
mode runs the PyTorch paths of the kernels; part 4 runs the kernels of this
folder on the NKI CPU simulator.

1. Multi-latent attention: a prefill, then decode steps that read the paged
   KV cache, against transformers eager attention on the whole sequence.
2. The MoE block (router, routed experts and shared expert) in prefill and in
   decode, and the ``noaux_tc`` routing against the transformers router.
3. The helpers of this folder: the decode attention reference against dense
   causal attention, the KV write of padding slots (-1), and the kernel
   gates.
4. The NKI kernels of this folder (decode attention, router logits) and the
   d-tiled ``attention_cte`` call on the NKI CPU simulator, at the LNC 1 and
   LNC 2 launch grids, against their PyTorch paths.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/glm4_moe_lite/test/unit/test_components.py -v
"""

import contextlib
import copy
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` helper by file location."""
    name = "contrib_glm4_moe_lite_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_lite_test_utils")

_SRC_MODEL = f"{_local_src.SRC_PACKAGE}.model"

PROMPT_LEN = 24
DECODE_STEPS = 8
BLOCK_SIZE = 16
NUM_BLOCKS = 5
MAX_BLOCKS_PER_SEQ = 2


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


@contextlib.contextmanager
def _single_rank():
    """Give the model a TP group of one rank, without a process group."""
    group = MagicMock()
    group.world_size = 1
    group.rank_in_group = 0
    with patch(f"{_SRC_MODEL}.get_tp_group", return_value=group):
        yield group


class _TensorSlice:
    """Minimal ``PySafeSlice`` stand-in over a torch tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def get_shape(self):
        return list(self._t.shape)

    def __getitem__(self, idx):
        return self._t[idx]


@pytest.fixture(scope="module")
def tiny_hf():
    """The tiny transformers model in BF16, and its checkpoint tensors."""
    model = utils.make_tiny_hf_model(seed=42)
    return model, utils.hf_state_dict_to_checkpoint(model)


@pytest.fixture(scope="module")
def tiny_config(tiny_hf):
    config = _local_src.load("config")
    return config.Glm4MoeLiteConfig.from_configs(tiny_hf[0].config)


def _load_module(module, prefix: str, checkpoint: dict, mappings: dict):
    """Load each parameter of ``module`` with its loader, from the checkpoint."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    state = {}
    for name, param in module.named_parameters():
        keys = mappings.get(prefix + name, prefix + name)
        keys = keys if isinstance(keys, list) else [keys]
        slices = [_TensorSlice(checkpoint[k]) for k in keys]
        state[name] = get_weight_loader(param).load(slices, 0).to(param.dtype)
    module.load_state_dict(state, strict=True, assign=True)
    return module


def _three_way(baseline, expected, actual, name):
    from vllm_neuron.accuracy.testing import assert_close_three_way

    assert_close_three_way(
        baseline=baseline, expected=expected, actual=actual, name=name
    )


# =============================================================================
# 1. Multi-latent attention
# =============================================================================


def _hf_attention(hf_model, hidden: torch.Tensor, layer_idx: int, dtype):
    """Run the transformers attention of one layer on [T, H] causally."""
    hf = copy.deepcopy(hf_model).to(dtype)
    attn = hf.model.layers[layer_idx].self_attn
    tokens = hidden.shape[0]
    x = hidden.unsqueeze(0).to(dtype)
    position_ids = torch.arange(tokens).unsqueeze(0)
    cos, sin = hf.model.rotary_emb(x, position_ids)
    mask = torch.triu(
        torch.full((tokens, tokens), torch.finfo(dtype).min, dtype=dtype), diagonal=1
    )[None, None]
    with torch.no_grad():
        out, _ = attn(x, position_embeddings=(cos, sin), attention_mask=mask)
    return out[0].float()


def _attn_metadata(max_query_len: int, slot_mapping, block_table) -> dict:
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[1],
        "kv_segment_size": None,
    }
    return {"layers.0.self_attn": meta}


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_attention_prefill_and_decode_match_transformers(
    tiny_hf, tiny_config, layer_idx
):
    """Prefill fills the paged cache, and each decode step reads it back."""
    model = _local_src.load("model")
    hf_model, checkpoint = tiny_hf
    with _single_rank():
        attn = model.Glm4MoeLiteAttention(tiny_config, layer_idx=layer_idx)
        rotary = model.Glm4MoeLiteRotaryEmbedding(tiny_config)
    mappings = model.build_weight_mappings(tiny_config)
    _load_module(attn, f"model.layers.{layer_idx}.self_attn.", checkpoint, mappings)
    # The model sees layer ``layer_idx`` under the metadata of layer 0.
    attn.layer_idx = 0
    shape = (NUM_BLOCKS, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)

    total = PROMPT_LEN + DECODE_STEPS
    hidden = torch.randn(total, tiny_config.hidden_size)
    ref_fp32 = _hf_attention(hf_model, hidden, layer_idx, torch.float32)
    ref_bf16 = _hf_attention(hf_model, hidden, layer_idx, torch.bfloat16)

    # Blocks 2 and 4 hold the sequence. Block 0 is the null block.
    block_table = torch.tensor([[2, 4]], dtype=torch.int32)

    def slots(positions):
        blocks = block_table[0, positions // BLOCK_SIZE].long()
        return blocks * BLOCK_SIZE + positions % BLOCK_SIZE

    def run(start, end, is_prefill):
        positions = torch.arange(start, end)
        meta = _attn_metadata(end - start, slots(positions), block_table)
        cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
        with torch.no_grad():
            return attn(
                hidden[start:end].to(torch.bfloat16),
                positions.to(torch.int32),
                (cos, sin),
                meta,
                is_prefill,
            ).float()

    prefill = run(0, PROMPT_LEN, True)
    decode = [run(p, p + 1, False) for p in range(PROMPT_LEN, total)]
    _three_way(
        ref_fp32[:PROMPT_LEN],
        ref_bf16[:PROMPT_LEN],
        prefill,
        f"attention_prefill/layer{layer_idx}",
    )
    _three_way(
        [ref_fp32[p : p + 1] for p in range(PROMPT_LEN, total)],
        [ref_bf16[p : p + 1] for p in range(PROMPT_LEN, total)],
        decode,
        f"attention_decode/layer{layer_idx}",
    )
    # The null block stays empty: no write went to it.
    assert not attn.k_cache[0].any()


# =============================================================================
# 2. MoE block and routing
# =============================================================================


def test_routing_matches_transformers_router(tiny_hf, tiny_config):
    """The dense affinities equal the top-k weights of the transformers router."""
    model = _local_src.load("model")
    hf_model, checkpoint = tiny_hf
    gate = copy.deepcopy(hf_model.model.layers[1].mlp.gate).float()
    hidden = torch.randn(64, tiny_config.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        _, ref_weights, ref_idx = gate(hidden)
    ref = torch.zeros(64, tiny_config.n_routed_experts)
    ref.scatter_(1, ref_idx, ref_weights)

    weight = checkpoint["model.layers.1.mlp.gate.weight"].float().T
    bias = checkpoint["model.layers.1.mlp.gate.e_score_correction_bias"].float()
    affinities, topk_idx = model.glm4_moe_lite_route(
        hidden,
        weight,
        bias,
        tiny_config.num_experts_per_tok,
        tiny_config.routed_scaling_factor,
        tiny_config.norm_topk_prob,
    )
    assert affinities.dtype == torch.float32
    assert torch.equal(topk_idx.sort(dim=-1).values, ref_idx.sort(dim=-1).values)
    torch.testing.assert_close(affinities, ref, rtol=1e-6, atol=1e-6)
    # The correction bias changes the choice: without it the choice differs
    # for some token of this input.
    no_bias, _ = model.glm4_moe_lite_route(
        hidden, weight, torch.zeros_like(bias), 2, 1.8, True
    )
    assert not torch.equal(no_bias > 0, affinities > 0)


def _hf_moe(hf_model, hidden: torch.Tensor, dtype):
    source = hf_model.model.layers[1].mlp
    moe = copy.deepcopy(source).to(dtype)
    # Module.to() also casts the buffer. Keep the FP32 correction bias.
    moe.gate.e_score_correction_bias.data = (
        source.gate.e_score_correction_bias.float().clone()
    )
    with torch.no_grad():
        return moe(hidden.unsqueeze(0).to(dtype))[0].float()


@pytest.mark.parametrize("is_prefill, tokens", [(True, 48), (False, 4)])
def test_moe_block_matches_transformers(tiny_hf, tiny_config, is_prefill, tokens):
    model = _local_src.load("model")
    hf_model, checkpoint = tiny_hf
    with _single_rank():
        moe = model.Glm4MoeLiteMoE(tiny_config)
    mappings = model.build_weight_mappings(tiny_config)
    _load_module(moe, "model.layers.1.mlp.", checkpoint, mappings)
    assert moe.router_weight.dtype == torch.float32

    hidden = torch.randn(tokens, tiny_config.hidden_size)
    with torch.no_grad():
        out = moe(hidden.to(torch.bfloat16), is_prefill=is_prefill).float()
    _three_way(
        _hf_moe(hf_model, hidden, torch.float32),
        _hf_moe(hf_model, hidden, torch.bfloat16),
        out,
        f"moe/{'prefill' if is_prefill else 'decode'}",
    )


def test_dense_mlp_matches_transformers(tiny_hf, tiny_config):
    model = _local_src.load("model")
    hf_model, checkpoint = tiny_hf
    with _single_rank():
        mlp = model.Glm4MoeLiteMLP(tiny_config, tiny_config.intermediate_size)
    _load_module(
        mlp, "model.layers.0.mlp.", checkpoint, model.build_weight_mappings(tiny_config)
    )
    hidden = torch.randn(16, tiny_config.hidden_size)

    def ref(dtype):
        hf_mlp = copy.deepcopy(hf_model.model.layers[0].mlp).to(dtype)
        with torch.no_grad():
            return hf_mlp(hidden.to(dtype)).float()

    with torch.no_grad():
        out = mlp(hidden.to(torch.bfloat16), is_prefill=True).float()
    _three_way(ref(torch.float32), ref(torch.bfloat16), out, "dense_mlp")


# =============================================================================
# 3. Helpers of this folder
# =============================================================================


def test_decode_attention_reference_matches_dense_attention():
    """The PyTorch path reads the right blocks and masks past the position."""
    attention = _local_src.load("block_kv_decode_attention")
    batch, heads, d, block_len, blocks = 2, 2, 256, 4, 8
    k_cache = torch.randn(blocks, heads, block_len, d, dtype=torch.bfloat16)
    v_cache = torch.randn(blocks, heads, block_len, d, dtype=torch.bfloat16)
    # Sequence 0 uses blocks 3, 1 (6 prior tokens). Sequence 1 uses block 5
    # (2 prior tokens) and an inactive entry.
    block_table = torch.tensor([[3, 1], [5, -1]], dtype=torch.int32)
    positions = torch.tensor([6, 2])
    q = torch.randn(batch, heads, d, dtype=torch.bfloat16)
    k = torch.randn(batch, heads, d, dtype=torch.bfloat16)
    v = torch.randn(batch, heads, d, dtype=torch.bfloat16)
    scale = d**-0.5
    out = attention.block_kv_decode_attention(
        q, k, v, k_cache, v_cache, block_table, positions, scale, use_kernel=False
    )
    assert tuple(out.shape) == (batch, heads * d)
    assert out.dtype == torch.bfloat16

    for b in range(batch):
        prior = int(positions[b])
        table = [int(x) for x in block_table[b] if x >= 0]
        k_seq = torch.cat([k_cache[i] for i in table], dim=1)[:, :prior]
        v_seq = torch.cat([v_cache[i] for i in table], dim=1)[:, :prior]
        k_all = torch.cat([k_seq, k[b].unsqueeze(1)], dim=1).float()  # [H, prior+1, d]
        v_all = torch.cat([v_seq, v[b].unsqueeze(1)], dim=1).float()
        scores = torch.einsum("hd,hsd->hs", q[b].float() * scale, k_all)
        ref = torch.einsum("hs,hsd->hd", scores.softmax(-1), v_all).reshape(-1)
        torch.testing.assert_close(out[b].float(), ref, rtol=2e-2, atol=2e-2)


def test_kv_write_sends_padding_slots_to_the_null_block(tiny_config):
    """A slot of -1 writes to the null block 0 and never to another block."""
    model = _local_src.load("model")
    with _single_rank():
        attn = model.Glm4MoeLiteAttention(tiny_config, layer_idx=0)
    shape = (NUM_BLOCKS, attn.num_key_value_heads_per_rank, BLOCK_SIZE, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    heads = attn.num_key_value_heads_per_rank
    k = torch.randn(3, heads, attn.head_dim, dtype=torch.bfloat16)
    v = torch.randn(3, heads, attn.head_dim, dtype=torch.bfloat16)
    # Token 1 is padding. Without the redirect, -1 // 16 is block -1, the
    # last block of the cache.
    slot_mapping = torch.tensor([2 * BLOCK_SIZE + 5, -1, 4 * BLOCK_SIZE + 15])
    attn._write_kv_cache(k, v, slot_mapping, BLOCK_SIZE)
    torch.testing.assert_close(attn.k_cache[2, :, 5], k[0], rtol=0, atol=0)
    torch.testing.assert_close(attn.v_cache[4, :, 15], v[2], rtol=0, atol=0)
    written = attn.k_cache.abs().sum(dim=(1, 3)) > 0  # [blocks, positions]
    expected = torch.zeros_like(written)
    expected[2, 5] = expected[4, 15] = expected[0, 0] = True
    assert torch.equal(written, expected)


def test_flash_attention_gate_and_fallback(monkeypatch):
    """The d-tiled gate takes head dims 256 to 512 in steps of 128."""
    flash = _local_src.load("flash_attention")
    # CPU without the simulator: no kernel.
    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    assert not flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 256))
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    assert flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 256))
    assert flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 512))
    # 128 or less goes to NF.flash_attention, which takes it itself.
    assert not flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 128))
    assert not flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 320))
    assert not flash.can_use_d_tiled_kernel(torch.zeros(5, 16, 640))
    monkeypatch.delenv("NKI_SIMULATOR")

    # The PyTorch path is causal attention.
    q, k, v = (torch.randn(2, 8, 256, dtype=torch.bfloat16) for _ in range(3))
    out = flash.flash_attention(q, k, v, scale=256**-0.5)
    mask = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
    scores = (q.float() @ k.float().transpose(1, 2)) * 256**-0.5
    ref = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v.float()
    torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize(
    "tokens, hidden, lnc, refused",
    [
        (1, 128, 2, True),  # qkv_tkg cannot shard 1 tile over 2 cores
        (1, 128, 1, False),
        (128, 128, 2, False),  # qkv_cte for a prefill bucket
        (4, 512, 2, False),  # kv_b_proj of the released model
        (4, 768, 2, False),  # q_b_proj of the released model
        (4, 2048, 2, False),  # q_a_proj and kv_a_proj_with_mqa
    ],
)
def test_qkv_tkg_gate(tokens, hidden, lnc, refused):
    model = _local_src.load("model")
    with patch(f"{_SRC_MODEL}.get_logical_nc_config", return_value=lnc):
        assert model.qkv_tkg_refuses(torch.zeros(1, tokens, hidden)) is refused


def test_router_logits_gate_and_reference(monkeypatch):
    router = _local_src.load("router_logits_fp32")
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    w = torch.randn(256, 8)
    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    assert router.router_logits_fp32_kernel_eligibility(x, w) == (
        False,
        "nki_kernels_unavailable",
    )
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    assert router.router_logits_fp32_kernel_eligibility(x, w) == (True, "eligible")
    assert not router.router_logits_fp32_kernel_eligibility(x, w.bfloat16())[0]
    assert not router.router_logits_fp32_kernel_eligibility(x[:, :200], w[:200])[0]
    monkeypatch.delenv("NKI_SIMULATOR")
    out = router.router_logits_fp32(x, w, use_kernel=False)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x.float() @ w, rtol=0, atol=0)


# =============================================================================
# 4. NKI kernels on the NKI CPU simulator
# =============================================================================


@contextlib.contextmanager
def _simulated_kernels(monkeypatch, module_name: str, lnc: int):
    """Run NKI kernels on the CPU simulator with a launch grid of ``lnc``."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    module = _local_src.load(module_name)
    with patch.object(module, "get_logical_nc_config", return_value=lnc):
        yield module


@pytest.mark.parametrize("lnc", [1, 2])
def test_router_logits_kernel_on_simulator(monkeypatch, lnc):
    """The FP32 router kernel equals FP32(x) @ w on 40 tokens."""
    with _simulated_kernels(monkeypatch, "router_logits_fp32", lnc) as router:
        x = torch.randn(40, 512, dtype=torch.bfloat16)
        w = torch.randn(512, 64)
        assert router.router_logits_fp32_kernel_eligibility(x, w)[0]
        out = router.router_logits_fp32(x, w, use_kernel=True)
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (40, 64)
    torch.testing.assert_close(out, x.float() @ w, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("lnc", [1, 2])
def test_decode_attention_kernel_on_simulator(monkeypatch, lnc):
    """The block KV decode kernel (head dim 256) matches its PyTorch path."""
    with _simulated_kernels(monkeypatch, "block_kv_decode_attention", lnc) as attn:
        batch, heads, d, block_len, blocks = 2, 2, 256, 32, 10
        k_cache = torch.randn(blocks, heads, block_len, d, dtype=torch.bfloat16)
        v_cache = torch.randn(blocks, heads, block_len, d, dtype=torch.bfloat16)
        # 8 blocks of 32 give a prior of 256, a multiple of 128 * LNC.
        block_table = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8], [9, 2, 3, -1, -1, -1, -1, -1]],
            dtype=torch.int32,
        )
        positions = torch.tensor([100, 70])
        q, k, v = (torch.randn(batch, heads, d, dtype=torch.bfloat16) for _ in "qkv")
        ok, reason = attn.block_kv_decode_attention_kernel_eligibility(
            q, k_cache, block_table, 1
        )
        assert ok, reason
        args = (q, k, v, k_cache, v_cache, block_table, positions, d**-0.5)
        out = attn.block_kv_decode_attention(*args, use_kernel=True)
        ref = attn.block_kv_decode_attention(*args, use_kernel=False)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("lnc", [1, 2])
def test_d_tiled_flash_attention_on_simulator(monkeypatch, lnc):
    """attention_cte with a 256-dim head matches the PyTorch causal attention."""
    with _simulated_kernels(monkeypatch, "flash_attention", lnc) as flash:
        q, k, v = (torch.randn(2, 128, 256, dtype=torch.bfloat16) for _ in "qkv")
        assert flash.can_use_d_tiled_kernel(v)
        out = flash.flash_attention(q, k, v, scale=256**-0.5)
    mask = torch.triu(torch.ones(128, 128, dtype=torch.bool), diagonal=1)
    scores = (q.float() @ k.float().transpose(1, 2)) * 256**-0.5
    ref = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v.float()
    torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2)
