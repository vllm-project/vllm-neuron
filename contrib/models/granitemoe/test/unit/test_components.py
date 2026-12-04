# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""GraniteMoe component tests against the HF modules (CPU).

The HF references are the modules of ``transformers.models.granitemoe``,
loaded from the same random-weight checkpoint as the code under ``src/``
(``granitemoe_test_utils.make_tiny_checkpoint``). CPU mode runs the PyTorch
fallback of every NF operation, and the PyTorch decode experts of the model
(``NF.moe_tkg`` has no PyTorch path).

1. ``test_router_matches_hf``: ``src/router.py`` (PyTorch path) against the
   HF top-k router at the MoE geometry of the reference checkpoint (32
   experts, top-8, hidden size 1024). ``test_router_kernel_gate``: the kernel
   constraints of ``can_use_router_kernel``.
2. ``test_expert_loaders_match_hf_semantics``: the TP shards of the expert
   loaders, summed over the ranks, give the HF expert outputs at TP 1, 2 and 4.
3. ``test_moe_block_matches_hf``: the post-attention RMSNorm, the router and
   the experts of layer 0 (``GraniteMoeMoE``) at the MoE geometry of the
   reference checkpoint, in prefill (256 tokens) and in decode (1 and 4
   tokens), three-way against HF in FP32 and in BF16.
4. ``test_attention_matches_hf``: the attention of layer 0, a 40-token prefill
   in a 64-token step (24 padding slots of -1) and 2 decode steps on the same
   paged KV cache, three-way against HF. It runs with 8, 2 and 1 KV heads in
   the cache (16 Q heads), the per-rank KV heads at TP 1, TP 4 and TP 8 of the
   reference checkpoint. The test also checks that the padding slots write
   only the null block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/granitemoe/test/unit/test_components.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from _local_src import src_module
from granitemoe_test_utils import PINNED_CONFIG, make_tiny_checkpoint

LAYER = 0
PREFIX = f"model.layers.{LAYER}"
LAYER_NAME = f"layers.{LAYER}.self_attn"
BLOCK_SIZE = 32
NUM_BLOCKS = 16
# Cache block 0 is the null block. The sequence uses blocks 1 to 4, so the
# decode context is 4 * 32 = 128 slots (a multiple of 128, as the decode mask
# needs).
BLOCK_TABLE = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
PREFILL_TOKENS = 40
PREFILL_STEP = 64
DECODE_STEPS = 2
# Relative floor of the reference error: about one BF16 ULP at the scale of
# the output.
BASE_FLOOR = 0.01

# The MoE geometry of the reference checkpoint.
MOE_GEOMETRY = {
    "num_local_experts": PINNED_CONFIG["num_local_experts"],
    "num_experts_per_tok": PINNED_CONFIG["num_experts_per_tok"],
    "intermediate_size": PINNED_CONFIG["intermediate_size"],
    "num_hidden_layers": 1,
}


class MockSlice:
    """Mock checkpoint slice with __getitem__ and get_shape."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return self.tensor.shape


class _FakeTPGroup:
    """Give the TP size and the rank without a process group (TP 1 only)."""

    world_size = 1
    rank_in_group = 0
    device_group = None
    rank_in_group_tensor = torch.tensor(0, dtype=torch.int32)


@pytest.fixture
def tp1(monkeypatch):
    monkeypatch.setattr(src_module("model"), "get_tp_group", lambda: _FakeTPGroup())


@pytest.fixture(scope="module")
def attention_checkpoints(tmp_path_factory) -> dict[int, str]:
    """Tiny checkpoints with 8, 2 and 1 KV heads (16 Q heads each)."""
    return {
        kv: make_tiny_checkpoint(
            str(tmp_path_factory.mktemp(f"tiny_gm_kv{kv}")),
            num_key_value_heads=kv,
        )
        for kv in (8, 2, 1)
    }


@pytest.fixture(scope="module")
def moe_checkpoint(tmp_path_factory) -> str:
    """A one-layer checkpoint with the MoE geometry of the reference checkpoint."""
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("gm_moe")), **MOE_GEOMETRY)


def _hf_model(checkpoint: str, dtype: torch.dtype):
    from transformers import GraniteMoeForCausalLM as HFModel

    model = HFModel.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


def _src_config(checkpoint: str):
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    hf_config = AutoConfig.from_pretrained(checkpoint)
    return src_module("config").GraniteMoeConfig.from_configs(hf_config, NeuronConfig())


def _load(module: torch.nn.Module, checkpoint: str, mappings: dict) -> None:
    """Load the mapped tensors, cast to the parameter dtypes as the model does."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    shards = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        0, 1, module, mappings, "cpu"
    )
    state = src_module("model").cast_to_param_dtypes(module, shards.state_dict)
    module.load_state_dict(state, strict=True, assign=True)


def _three_way(name: str, fp32, bf16, got) -> None:
    from vllm_neuron.accuracy.testing import assert_close_three_way

    result = assert_close_three_way(
        baseline=[t.float() for t in fp32],
        expected=[t.float() for t in bf16],
        actual=[t.float() for t in got],
        name=name,
        base_linf_floor=BASE_FLOOR,
        base_l2_floor=BASE_FLOOR,
    )
    print(f"{name}: {result}")


# =============================================================================
# 1. Router
# =============================================================================


def test_router_matches_hf(moe_checkpoint):
    """Linear -> top-k on the logits -> softmax over the top-k, as HF routes."""
    hf_router = (
        _hf_model(moe_checkpoint, torch.float32).model.layers[0].block_sparse_moe.router
    )
    torch.manual_seed(7)
    x = torch.randn(96, PINNED_CONFIG["hidden_size"])
    with torch.no_grad():
        outputs = hf_router(x)
    # HF returns the top-k indices (int64), the top-k gates and the logits.
    (top_index,) = [t for t in outputs if t.dtype == torch.int64]
    top_weights, logits = [t for t in outputs if t.is_floating_point()]
    assert top_index.shape == top_weights.shape == (96, 8)
    assert logits.shape == (96, 32)
    expected = torch.zeros(x.shape[0], 32)
    expected.scatter_(1, top_index, top_weights)

    router = src_module("router")
    weight = hf_router.weight.T
    assert not router.can_use_router_kernel(x, weight, 8)
    got, got_index = router.topk_softmax_router(x, weight, 8)
    assert got.dtype == torch.float32
    assert got.shape == expected.shape
    assert got_index.dtype == torch.int32
    assert got_index.shape == (96, 8)
    assert torch.equal(got != 0, expected != 0), "different experts selected"
    # The indices name the experts with nonzero affinity.
    selected = torch.zeros_like(got, dtype=torch.bool)
    selected.scatter_(1, got_index.long(), True)
    assert torch.equal(selected, got != 0)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got.sum(-1), torch.ones(x.shape[0]))


@pytest.mark.parametrize(
    "tokens, top_k, experts, hidden, trn3, admitted",
    [
        (128, 8, 32, 1024, False, True),
        (512, 8, 32, 1024, False, True),  # 2048 tokens at TP 4
        (2048, 8, 32, 1024, False, True),
        (4, 8, 32, 1024, False, True),  # decode, batch 4
        (1000, 8, 32, 1024, False, False),  # not a multiple of 128
        (4096, 8, 32, 1024, False, False),  # above 2048
        (128, 9, 32, 1024, False, False),
        (128, 8, 513, 1024, False, False),
        (128, 8, 32, 1000, False, False),
        (128, 8, 32, 1024, True, False),  # the kernel is not used on Trn3
    ],
)
def test_router_kernel_gate(
    monkeypatch, tokens, top_k, experts, hidden, trn3, admitted
):
    router = src_module("router")
    monkeypatch.setattr(router, "can_run_kernel", lambda *args, **kwargs: True)
    monkeypatch.setattr(router, "_is_trn3_platform", lambda: trn3)
    x = torch.zeros(tokens, hidden)
    w = torch.zeros(hidden, experts)
    assert router.can_use_router_kernel(x, w, top_k) is admitted


# =============================================================================
# 2. Expert loaders
# =============================================================================

# Small geometry with the structure of the reference checkpoint.
E, H, I_EXP, TOP_K = 6, 64, 32, 2


def _hf_routed_reference(x, router_w, w_in, w_out):
    """HF experts: linear -> top-k -> softmax, silu(gate) * up, down."""
    logits = x.float() @ router_w.float().T
    top_vals, top_idx = logits.topk(TOP_K, dim=-1)
    gates = torch.softmax(top_vals, dim=-1)
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.shape[0]):
        for j in range(TOP_K):
            e = int(top_idx[t, j])
            h = x[t].float() @ w_in[e].float().T
            gate, up = h.chunk(2, dim=-1)
            out[t] += gates[t, j] * ((F.silu(gate) * up) @ w_out[e].float().T)
    return out


def _routed_from_shards(x, router_w, gate_up_shards, down_shards):
    """Experts from the loaded layouts, summed over the TP ranks."""
    logits = x.float() @ router_w.float().T
    top_vals, top_idx = logits.topk(TOP_K, dim=-1)
    gates = torch.softmax(top_vals, dim=-1)
    out = torch.zeros_like(x, dtype=torch.float32)
    for gate_up, down in zip(gate_up_shards, down_shards):
        i_rank = down.shape[1]
        gu4 = gate_up.reshape(E, H, 2, i_rank)
        for t in range(x.shape[0]):
            for j in range(TOP_K):
                e = int(top_idx[t, j])
                gate = x[t].float() @ gu4[e, :, 0, :].float()
                up = x[t].float() @ gu4[e, :, 1, :].float()
                out[t] += gates[t, j] * ((F.silu(gate) * up) @ down[e].float())
    return out


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_expert_loaders_match_hf_semantics(tp_size: int):
    loaders = src_module("weight_loaders")
    torch.manual_seed(42)
    x = torch.randn(5, H)
    router_w = torch.randn(E, H)
    w_in = torch.randn(E, 2 * I_EXP, H) * 0.1
    w_out = torch.randn(E, H, I_EXP) * 0.1

    i_rank = I_EXP // tp_size
    gu_loader = loaders.expert_gate_up_weight_loader(I_EXP, tp_size)
    down_loader = loaders.expert_down_weight_loader(I_EXP, tp_size)
    gate_up_shards = [gu_loader.load([MockSlice(w_in)], r) for r in range(tp_size)]
    down_shards = [down_loader.load([MockSlice(w_out)], r) for r in range(tp_size)]
    for gu, dn in zip(gate_up_shards, down_shards):
        assert gu.shape == (E, H, 2 * i_rank)
        assert dn.shape == (E, i_rank, H)

    expected = _hf_routed_reference(x, router_w, w_in, w_out)
    actual = _routed_from_shards(x, router_w, gate_up_shards, down_shards)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_expert_loaders_refuse_indivisible_tp():
    loaders = src_module("weight_loaders")
    for make in (
        loaders.expert_gate_up_weight_loader,
        loaders.expert_down_weight_loader,
    ):
        with pytest.raises(ValueError, match="not divisible"):
            make(100, 8)


# =============================================================================
# 3. MoE block
# =============================================================================


def _moe_mappings() -> dict:
    return {
        "post_attention_layernorm.weight": f"{PREFIX}.post_attention_layernorm.weight",
        "router_weight": f"{PREFIX}.block_sparse_moe.router.layer.weight",
        "gate_up_proj_weight": f"{PREFIX}.block_sparse_moe.input_linear.weight",
        "down_proj_weight": f"{PREFIX}.block_sparse_moe.output_linear.weight",
    }


def _hf_moe_output(layer, x):
    """HF post-attention norm, then the sparse MoE block."""
    with torch.no_grad():
        return layer.block_sparse_moe(layer.post_attention_layernorm(x)[None])[0]


@pytest.mark.parametrize(
    "phase, tokens",
    [("prefill", 256), ("decode", 1), ("decode", 4)],
    ids=["prefill-T256", "decode-T1", "decode-T4"],
)
def test_moe_block_matches_hf(tp1, moe_checkpoint, phase: str, tokens: int):
    """RMSNorm, router and experts of layer 0 against HF, three-way (TP 1)."""
    model = src_module("model")
    config = _src_config(moe_checkpoint)
    moe = model.GraniteMoeMoE(config)
    _load(moe, moe_checkpoint, _moe_mappings())
    assert moe.router_weight.dtype == torch.float32

    hf32 = _hf_model(moe_checkpoint, torch.float32).model.layers[LAYER]
    hf16 = _hf_model(moe_checkpoint, torch.bfloat16).model.layers[LAYER]

    fp32, bf16, got = [], [], []
    for sample in range(3):
        torch.manual_seed(100 + sample)
        x = torch.randn(tokens, config.hidden_size)
        ref32 = _hf_moe_output(hf32, x)
        ref16 = _hf_moe_output(hf16, x.to(torch.bfloat16))
        with torch.no_grad():
            if phase == "prefill":
                out = moe(x.to(torch.bfloat16), torch.arange(tokens), is_decode=False)
            else:
                out = moe(x.to(torch.bfloat16), None, is_decode=True)
        assert out.shape == (tokens, config.hidden_size)
        assert torch.isfinite(out.float()).all()
        fp32.append(ref32)
        bf16.append(ref16)
        got.append(out)
    _three_way(f"moe_{phase}_T{tokens}", fp32, bf16, got)


# =============================================================================
# 4. Attention
# =============================================================================


def _attention_mappings() -> dict:
    p = f"{PREFIX}.self_attn"
    return {
        "qkv_proj_weight": [
            f"{p}.q_proj.weight",
            f"{p}.k_proj.weight",
            f"{p}.v_proj.weight",
        ],
        "o_proj_weight": f"{p}.o_proj.weight",
    }


def _slot(position: int) -> int:
    return int(BLOCK_TABLE[0, position // BLOCK_SIZE]) * BLOCK_SIZE + (
        position % BLOCK_SIZE
    )


def _prefill_metadata() -> dict:
    slots = [_slot(i) for i in range(PREFILL_TOKENS)]
    slots += [-1] * (PREFILL_STEP - PREFILL_TOKENS)  # padding slots
    return {
        LAYER_NAME: {
            "max_query_len": PREFILL_STEP,
            "decode_token_threshold": 1,
            "slot_mapping": torch.tensor(slots, dtype=torch.long),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": BLOCK_TABLE,
            "max_blocks_per_seq": BLOCK_TABLE.shape[1],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }


def _decode_metadata(position: int) -> dict:
    return {
        LAYER_NAME: {
            "max_query_len": 1,
            "decode_token_threshold": 1,
            "slot_mapping": torch.tensor([_slot(position)], dtype=torch.long),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": BLOCK_TABLE,
            "max_blocks_per_seq": BLOCK_TABLE.shape[1],
        }
    }


def _hf_attention(layer, x):
    """HF causal attention of layer 0 over all rows of ``x`` [T, H]."""
    from transformers.models.granitemoe import modeling_granitemoe as hf

    total = x.shape[0]
    rotary = hf.GraniteMoeRotaryEmbedding(layer.self_attn.config)
    pos = torch.arange(total)[None]
    mask = torch.triu(
        torch.full((total, total), torch.finfo(x.dtype).min, dtype=x.dtype), 1
    )[None, None]
    with torch.no_grad():
        cos, sin = rotary(x[None], pos)
        out, _ = layer.self_attn(
            x[None], position_embeddings=(cos, sin), attention_mask=mask
        )
    return out[0]


@pytest.mark.parametrize("kv_heads", [8, 2, 1], ids=["kv8", "kv2", "kv1"])
def test_attention_matches_hf(tp1, attention_checkpoints, kv_heads: int):
    """Prefill with padding slots, then decode on the paged cache, against HF."""
    model = src_module("model")
    checkpoint = attention_checkpoints[kv_heads]
    config = _src_config(checkpoint)
    attn = model.GraniteMoeAttention(config, layer_idx=LAYER)
    _load(attn, checkpoint, _attention_mappings())
    assert attn.num_key_value_heads_per_rank == kv_heads
    rotary = model.GraniteMoeRotaryEmbedding(config)

    hf32 = _hf_model(checkpoint, torch.float32).model.layers[LAYER]
    hf16 = _hf_model(checkpoint, torch.bfloat16).model.layers[LAYER]
    d = config.head_dim
    total = PREFILL_TOKENS + DECODE_STEPS

    fp32, bf16, got = [], [], []
    for sample in range(2):
        torch.manual_seed(200 + sample)
        x = torch.randn(total, config.hidden_size)
        ref32 = _hf_attention(hf32, x)
        ref16 = _hf_attention(hf16, x.to(torch.bfloat16))

        cache_shape = (NUM_BLOCKS, kv_heads, BLOCK_SIZE, d)
        attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)

        # Prefill: 40 tokens in a 64-token step. The padding rows have
        # position 0, slot -1 and nonzero hidden states, so that their K/V
        # writes show up in the cache.
        step = torch.randn(PREFILL_STEP, config.hidden_size).to(torch.bfloat16)
        step[:PREFILL_TOKENS] = x[:PREFILL_TOKENS].to(torch.bfloat16)
        positions = torch.zeros(PREFILL_STEP, dtype=torch.long)
        positions[:PREFILL_TOKENS] = torch.arange(PREFILL_TOKENS)
        with torch.no_grad():
            pre = attn(
                step,
                positions,
                rotary(positions, torch.device("cpu"), torch.bfloat16),
                _prefill_metadata(),
            )
        outputs = [pre[:PREFILL_TOKENS]]

        # The padding slots wrote the null block only: the sequence blocks
        # hold the 40 real tokens and nothing after them.
        flat_k = (
            attn.k_cache[BLOCK_TABLE[0].long()].transpose(0, 1).reshape(kv_heads, -1, d)
        )
        assert flat_k[:, :PREFILL_TOKENS].abs().sum(-1).ne(0).all()
        assert flat_k[:, PREFILL_TOKENS:].eq(0).all()
        assert attn.k_cache[0].ne(0).any(), "padding slots must write the null block"
        assert attn.k_cache[BLOCK_TABLE.shape[1] + 1 :].eq(0).all()

        for i in range(DECODE_STEPS):
            position = PREFILL_TOKENS + i
            pos = torch.tensor([position])
            with torch.no_grad():
                out = attn(
                    x[position : position + 1].to(torch.bfloat16),
                    pos,
                    rotary(pos, torch.device("cpu"), torch.bfloat16),
                    _decode_metadata(position),
                )
            outputs.append(out)
            # The decode step wrote its K/V into the sequence slot.
            block = int(BLOCK_TABLE[0, position // BLOCK_SIZE])
            assert attn.k_cache[block, :, position % BLOCK_SIZE].ne(0).any()

        fp32.append(ref32)
        bf16.append(ref16)
        got.append(torch.cat(outputs))
    _three_way(f"attention_kv{kv_heads}", fp32, bf16, got)
