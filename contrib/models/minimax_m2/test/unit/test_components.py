# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests for MiniMax-M2 on CPU against the transformers modules.

The tests write a seeded tiny FP8 checkpoint (``TinyDims``: 2 KV heads with
3 Q heads each, 16 experts with top-8 routing, head_dim 128 with a 64-wide
rotary part), load it with the loaders in ``src/``, and compare each component
with the same module of the transformers ``MiniMaxM2ForCausalLM``. The
transformers model loads a copy that the transformers ``Fp8Dequantize``
operation dequantized, so the reference does not use the loaders in ``src/``.

The TP tests run one thread for each rank, with its own weight shard, and a
thread all-reduce joins the ranks. TP 4 gives 4 padded Q slots on each rank:
ranks 1 and 3 hold only zero heads, and each KV head is on two ranks.

CPU mode runs the torch fallbacks of the NKI kernels, so these tests check the
model code and the checkpoint layout, not the kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m2/test/unit/test_components.py -v
"""

import pytest
import torch
from minimax_m2_test_utils import (
    TinyDims,
    load_hf_reference,
    run_ranks,
    tiny_config_dict,
    write_dequantized_checkpoint,
    write_tiny_checkpoint,
)

from vllm_neuron import envs

from _local_src import src_module

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

config_mod = src_module("config")
attention_mod = src_module("attention")
layers = src_module("layers")
model_mod = src_module("model")
router_mod = src_module("router")

DIMS = TinyDims()
SEED = 11
TP = 4
BLOCK_SIZE = 32
LAYER = 1


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> tuple[str, str]:
    fp8_dir = str(tmp_path_factory.mktemp("tiny_minimax_m2_fp8"))
    write_tiny_checkpoint(fp8_dir, DIMS, SEED)
    ref_dir = str(tmp_path_factory.mktemp("tiny_minimax_m2_ref"))
    write_dequantized_checkpoint(fp8_dir, ref_dir)
    return fp8_dir, ref_dir


@pytest.fixture(scope="module")
def hf_model(checkpoints):
    return load_hf_reference(checkpoints[1], torch.float32)


def _cfg(dtype=torch.float32):
    cfg = tiny_config_dict(DIMS)
    cfg["torch_dtype"] = dtype
    return config_mod.MiniMaxM2Config.from_configs(cfg)


def _load(module, fp8_dir: str, prefix: str, tp: int, rank: int):
    """Load one rank of ``module`` with the loaders and mappings in ``src/``."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    full = model_mod.build_weight_mappings(_cfg(), tp, rank)
    start = prefix + "."
    mappings = {k[len(start) :]: v for k, v in full.items() if k.startswith(start)}
    result = SafetensorsCheckpoint(fp8_dir).load_sharded(
        rank, tp, module, mappings, torch.device("cpu")
    )
    params = dict(module.named_parameters())
    state = {k: v.to(params[k].dtype) for k, v in result.state_dict.items()}
    assert set(state) == set(params), sorted(set(params) - set(state))
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def _hf_cos_sin(hf_model, positions: torch.Tensor):
    dummy = torch.zeros(1, 1, dtype=torch.float32)
    cos, sin = hf_model.model.rotary_emb(dummy, positions.reshape(1, -1))
    return cos[0], sin[0]


def _attn_metadata(layer: int, slots: torch.Tensor, max_query_len: int, blocks: int):
    table = torch.arange(blocks, dtype=torch.int32).unsqueeze(0)
    return {
        f"layers.{layer}.self_attn": {
            "block_table_tensor": table,
            "slot_mapping": slots.to(torch.long),
            "max_query_len": max_query_len,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": blocks,
            "decode_token_threshold": 1,
        }
    }


def test_router_matches_hf(hf_model):
    """The sigmoid router with the selection-only bias matches the HF router."""
    moe = hf_model.model.layers[LAYER].mlp
    gate = moe.gate.weight.detach().float()
    bias = moe.e_score_correction_bias.detach().float()
    torch.manual_seed(0)
    hidden = torch.randn(64, DIMS.hidden_size)
    with torch.no_grad():
        _, top_w, top_idx = moe.gate(hidden, bias)
    expected = torch.zeros(64, DIMS.num_local_experts).scatter(1, top_idx, top_w)
    actual, index = layers.router_select(hidden, gate, bias, DIMS.num_experts_per_tok)
    assert index.dtype == torch.int32
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    # The indices are in the order of descending biased score.
    choice = torch.sigmoid(hidden @ gate.t()) + bias
    picked = choice.gather(1, index.long())
    assert torch.all(picked[:, :-1] >= picked[:, 1:])
    # A bfloat16 input gives the same selection as its float32 copy.
    hidden_bf16 = hidden.to(torch.bfloat16)
    a_bf16, _ = layers.router_select(hidden_bf16, gate, bias, 8)
    a_ref, _ = layers.router_select(hidden_bf16.float(), gate, bias, 8)
    assert torch.equal(a_bf16, a_ref)


def test_router_kernel_predicate():
    """The NKI router runs only on a device, with top 8 and float32 weights."""
    hidden = torch.zeros(4, 256)
    gate = torch.zeros(256, 256)
    bias = torch.zeros(256)
    # CPU mode: no device, so the torch path runs.
    assert not router_mod._can_use_nki_sigmoid_bias_router(hidden, gate, bias, 8)


def test_sharded_q_norm_matches_hf(hf_model):
    """The Q norm split over 4 ranks matches the full-width HF RMSNorm."""
    norm = hf_model.model.layers[LAYER].self_attn.q_norm
    weight = norm.weight.detach().float()
    width = weight.numel()
    torch.manual_seed(1)
    q = torch.randn(16, width)
    with torch.no_grad():
        expected = norm(q)
    chunk = width // TP

    def shard(rank, group):
        cols = slice(rank * chunk, (rank + 1) * chunk)
        return layers.sharded_rms_norm(
            q[:, cols], weight[cols], DIMS.rms_norm_eps, width, group.all_reduce
        )

    actual = torch.cat(run_ranks(shard, TP), dim=-1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_partial_rope_matches_hf(hf_model):
    """The partial RoPE on 64 of 128 channels matches the HF function."""
    from transformers.models.minimax_m2.modeling_minimax_m2 import (
        apply_rotary_pos_emb,
    )

    positions = torch.arange(0, 1536, 3)
    cos_ref, sin_ref = _hf_cos_sin(hf_model, positions)
    assert cos_ref.shape[-1] == DIMS.rotary_dim
    rope = layers.MiniMaxM2RotaryEmbedding(_cfg())
    cos, sin = rope(positions, torch.device("cpu"), torch.float32)
    torch.testing.assert_close(cos, cos_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin, sin_ref, atol=1e-6, rtol=1e-6)

    torch.manual_seed(2)
    q = torch.randn(1, 4, positions.numel(), DIMS.head_dim)
    k = torch.randn(1, 1, positions.numel(), DIMS.head_dim)
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos_ref[None], sin_ref[None])
    q_out = layers.apply_partial_rope(q[0].transpose(0, 1), cos, sin).transpose(0, 1)
    k_out = layers.apply_partial_rope(k[0].transpose(0, 1), cos, sin).transpose(0, 1)
    torch.testing.assert_close(q_out, q_ref[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out, k_ref[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode_path"])
def test_attention_tp4_matches_hf(checkpoints, hf_model, prefill):
    """4 attention ranks with padded Q slots match the HF attention.

    ``prefill`` runs the prefill path (cache write, then flash attention over
    the new tokens). Otherwise ``max_query_len`` is 1, so the module runs its
    torch attention over the paged cache for all tokens, the path that decode
    takes when the NKI decode kernel cannot run.
    """
    tokens = 48
    cfg = _cfg()
    prefix = f"model.layers.{LAYER}.self_attn"
    torch.manual_seed(3)
    hidden = torch.randn(tokens, cfg.hidden_size) * 0.5
    positions = torch.arange(tokens)
    cos, sin = _hf_cos_sin(hf_model, positions)
    blocks = 4
    md = _attn_metadata(LAYER, positions, tokens if prefill else 1, blocks)

    modules = []
    for rank in range(TP):
        attn = attention_mod.MiniMaxM2Attention(cfg, LAYER, TP, rank, None)
        _load(attn, checkpoints[0], prefix, TP, rank)
        shape = (blocks, 1, BLOCK_SIZE, cfg.head_dim)
        attn.k_cache = torch.zeros(shape)
        attn.v_cache = torch.zeros(shape)
        modules.append(attn)

    def run(rank, group):
        attn = modules[rank]
        attn.tp_group = group
        with torch.no_grad():
            return attn(hidden, positions, (cos, sin), md)

    outputs = run_ranks(run, TP)
    ref = hf_model.model.layers[LAYER].self_attn
    mask = torch.full((tokens, tokens), torch.finfo(torch.float32).min)
    mask = torch.triu(mask, diagonal=1)[None, None]
    with torch.no_grad():
        expected, _ = ref(
            hidden[None],
            position_embeddings=(cos[None], sin[None]),
            attention_mask=mask,
        )
    for out in outputs:
        torch.testing.assert_close(out, expected[0], atol=2e-4, rtol=2e-3)
    # Each rank wrote the K and V of its KV head into its cache.
    for rank, attn in enumerate(modules):
        kv = config_mod.rank_kv_head(cfg, TP, rank)
        assert attn.kv_head == kv
        assert attn.k_cache.reshape(-1, cfg.head_dim)[:tokens].abs().sum() > 0


def test_kv_write_maps_padding_slots_to_null_block():
    """A padding slot (-1) goes to the null block 0, not to the last block."""
    cfg = _cfg()
    attn = attention_mod.MiniMaxM2Attention(cfg, 0, TP, 0, None)
    blocks = 3
    attn.k_cache = torch.zeros(blocks, 1, BLOCK_SIZE, cfg.head_dim)
    attn.v_cache = torch.zeros(blocks, 1, BLOCK_SIZE, cfg.head_dim)
    k = torch.ones(3, 1, cfg.head_dim)
    v = torch.full((3, 1, cfg.head_dim), 2.0)
    slots = torch.tensor([BLOCK_SIZE + 1, -1, BLOCK_SIZE + 2])
    attn.write_kv(k, v, {"slot_mapping": slots, "block_size": BLOCK_SIZE})
    assert torch.equal(attn.k_cache[1, 0, 1], torch.ones(cfg.head_dim))
    assert torch.equal(attn.v_cache[1, 0, 2], torch.full((cfg.head_dim,), 2.0))
    # The padding write lands in the null block (block 0, position 0).
    assert torch.equal(attn.k_cache[0, 0, 0], torch.ones(cfg.head_dim))
    assert not attn.k_cache[blocks - 1].any()
    assert not attn.v_cache[blocks - 1].any()


def test_moe_ep4_matches_hf(checkpoints, hf_model):
    """4 expert shards (4 experts each) with the replicated router match the HF MoE."""
    tokens = 32
    cfg = _cfg()
    prefix = f"model.layers.{LAYER}.block_sparse_moe"
    torch.manual_seed(4)
    hidden = torch.randn(tokens, cfg.hidden_size)

    modules = []
    for rank in range(TP):
        moe = layers.MiniMaxM2MoE(cfg, TP, rank, None)
        modules.append(_load(moe, checkpoints[0], prefix, TP, rank))

    def run(rank, group):
        moe = modules[rank]
        moe.tp_group = group
        with torch.no_grad():
            return moe(hidden)

    outputs = run_ranks(run, TP)
    ref = hf_model.model.layers[LAYER].mlp
    with torch.no_grad():
        expected = ref(hidden[None])
    expected = expected[0] if isinstance(expected, tuple) else expected
    expected = expected.reshape(tokens, -1)
    for out in outputs:
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-3)


def test_decode_kernel_predicate():
    """The NKI decode attention needs a device, at most 8 steps and a 256 multiple."""
    q = torch.zeros(1, 1, 128)
    assert not attention_mod._can_use_decode_kernel(q, 1, 2048)
