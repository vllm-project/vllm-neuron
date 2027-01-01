# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of MiniMax-M3 on CPU against the transformers modules.

The tests write a seeded tiny checkpoint in the layout of the pinned
checkpoint (``TinyDims``: 8 Q heads and 2 KV heads with head_dim 128 and a
64-wide rotary part, 16 experts with top-4 routing, an fp32 router), load it
with the loaders in ``src/``, and compare each component with the same module
of the transformers ``MiniMaxM3SparseForConditionalGeneration`` that loads the
same checkpoint. The reference does not use any code of ``src/``.

The TP tests run one thread for each rank, with its own weight shard, and a
fake TP group joins the ranks. TP 8 gives the geometry of TP 64 on the real
model: 1 Q head per rank padded with 1 zero head, 1 KV head per rank (each on
4 ranks), and 2 local experts per rank. TP 2 gives 4 Q heads and 1 KV head
per rank and 8 local experts.

The modules run in fp32 here, so the comparison checks the math and the
layouts and not the BF16 rounding. The TP sum tests at the end run in BF16
and check that the TP collectives add FP32 partials. CPU mode runs the torch
fallbacks of the NKI kernels, so these tests check the model code and the
checkpoint layout, not the kernels.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/minimax_m3/test/unit/test_components.py -v
"""

import threading

import pytest
import torch
from minimax_m3_test_utils import (
    FakeTPGroup,
    TinyDims,
    current_tp_group,
    load_hf_reference,
    read_checkpoint,
    run_ranks,
    tiny_config_dict,
    write_tiny_checkpoint,
)

from vllm_neuron import envs

from _local_src import src_module

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

config_mod = src_module("config")
layers = src_module("layers")
moe_mod = src_module("moe")
model_mod = src_module("model")
mlp_mod = src_module("clamped_swiglu_mlp")

DIMS = TinyDims()
SEED = 7
BLOCK_SIZE = 32
DENSE_LAYER = 0
MOE_LAYER = 1


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    return write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_minimax_m3")), DIMS, SEED
    )


@pytest.fixture(scope="module")
def hf_text(checkpoint):
    model, info = load_hf_reference(checkpoint, torch.float32)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return model.model.language_model


@pytest.fixture
def fake_tp(monkeypatch):
    """Make the model modules read the TP group of the rank of each thread."""
    for module in (layers, moe_mod, model_mod):
        monkeypatch.setattr(module, "get_tp_group", current_tp_group)


def _cfg(dtype=torch.float32):
    cfg = tiny_config_dict(DIMS)
    cfg["torch_dtype"] = dtype
    return config_mod.MiniMaxM3Config.from_configs(cfg)


def _load(module, checkpoint: str, prefix: str, tp: int, rank: int):
    """Load one rank of ``module`` with the loaders and mappings in ``src/``."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    full = model_mod.build_checkpoint_mappings(_cfg(), rank, tp)
    start = prefix + "."
    mappings = {k[len(start) :]: v for k, v in full.items() if k.startswith(start)}
    result = SafetensorsCheckpoint(checkpoint).load_sharded(
        rank, tp, module, mappings, torch.device("cpu")
    )
    params = dict(module.named_parameters())
    state = {k: v.to(params[k].dtype) for k, v in result.state_dict.items()}
    assert set(state) == set(params), sorted(set(params) ^ set(state))
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def _causal_mask(tokens: int) -> torch.Tensor:
    mask = torch.full((tokens, tokens), torch.finfo(torch.float32).min)
    return torch.triu(mask, diagonal=1)[None, None]


def _attn_metadata(layer: int, slots, max_query_len: int, blocks: int, batch=1):
    table = torch.arange(blocks, dtype=torch.int32).unsqueeze(0).repeat(batch, 1)
    return {
        f"layers.{layer}.self_attn": {
            "block_table_tensor": table,
            "slot_mapping": torch.as_tensor(slots, dtype=torch.long),
            "max_query_len": max_query_len,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": blocks,
            "decode_token_threshold": 1,
        }
    }


# -- Norm, RoPE and router ---------------------------------------------------


def test_rms_norm_matches_hf(hf_text):
    """The Gemma-style RMSNorm (scale 1 + weight) matches the HF norm."""
    ref = hf_text.layers[DENSE_LAYER].input_layernorm
    norm = layers.MiniMaxM3RMSNorm(DIMS.hidden_size, 1e-6, torch.float32)
    norm.weight.data = ref.weight.detach().clone()
    torch.manual_seed(0)
    x = torch.randn(9, DIMS.hidden_size) * 3
    with torch.no_grad():
        torch.testing.assert_close(norm(x), ref(x), atol=1e-6, rtol=1e-6)


def test_rope_permutation_keeps_attention_scores(hf_text):
    """Partial RoPE in the permuted layout gives the HF q . k scores.

    The HF model rotates the first 64 of 128 channels of each head. The
    model permutes the Q and K channels so that the rotate-half RoPE of the
    attention ops on all 128 channels rotates the same pairs, and cos = 1,
    sin = 0 on the pass-through channels.
    """
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        apply_rotary_pos_emb,
    )

    positions = torch.arange(0, 2048, 37)
    d = DIMS.head_dim
    cos_ref, sin_ref = hf_text.rotary_emb(torch.zeros(1), positions[None])
    torch.manual_seed(1)
    q = torch.randn(1, 2, positions.numel(), d)
    k = torch.randn(1, 2, positions.numel(), d)
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos_ref, sin_ref)

    perm = layers.rope_channel_permutation(d, DIMS.rotary_dim)
    assert sorted(perm.tolist()) == list(range(d))
    cos, sin = layers.MiniMaxM3RotaryEmbedding(_cfg())(positions, torch.float32)
    q_out = layers.apply_rope(q[0][..., perm], cos, sin)
    k_out = layers.apply_rope(k[0][..., perm], cos, sin)
    torch.testing.assert_close(q_out, q_ref[0][..., perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out, k_ref[0][..., perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        q_out @ k_out.transpose(-1, -2),
        q_ref[0] @ k_ref[0].transpose(-1, -2),
        atol=1e-4,
        rtol=1e-5,
    )


def test_split_fp32_is_exact():
    """The three bf16 parts of the fp32 router weight sum to it exactly."""
    torch.manual_seed(2)
    w = torch.randn(16, 256) * 0.07
    parts = moe_mod.split_fp32(w)
    assert parts.dtype == torch.bfloat16 and parts.shape == (3, 16, 256)
    p = parts.float()
    assert torch.equal((p[0] + p[1]) + p[2], w)


def test_router_matches_hf(checkpoint, hf_text):
    """The router with the fp32 checkpoint weight and the bias matches HF."""
    ref = hf_text.layers[MOE_LAYER].mlp.gate
    router = moe_mod.MiniMaxM3Router(_cfg())
    tensors = read_checkpoint(checkpoint)
    key = f"language_model.model.layers.{MOE_LAYER}.block_sparse_moe."
    router.weight_split.data = moe_mod.split_fp32(tensors[key + "gate.weight"])
    router.e_score_correction_bias.data = tensors[key + "e_score_correction_bias"]
    assert torch.equal(router.full_weight(), ref.weight.detach())

    torch.manual_seed(3)
    # The model gives the router a bf16 activation.
    x = torch.randn(64, DIMS.hidden_size).to(torch.bfloat16)
    with torch.no_grad():
        _, top_w, top_idx = ref(x.float())
        weights, indices = router(x)
    expected = torch.zeros(64, DIMS.num_local_experts).scatter(1, top_idx, top_w)
    assert indices.dtype == torch.int32
    assert torch.equal(weights > 0, expected > 0)
    torch.testing.assert_close(weights, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        router.split_logits(x), x.float() @ ref.weight.detach().T, atol=1e-5, rtol=0
    )


# -- Clamped SwiGLU MLP --------------------------------------------------------


def test_clamped_swiglu_fallback_matches_hf_dense_mlp(checkpoint, hf_text):
    """The torch path of the clamped SwiGLU MLP matches the HF dense MLP.

    The tiny weights are scaled so that some gate and up projections pass the
    clamp limit of 7, so the clamps change the result.
    """
    ref = hf_text.layers[DENSE_LAYER].mlp
    tensors = read_checkpoint(checkpoint)
    p = f"language_model.model.layers.{DENSE_LAYER}.mlp."
    gate = tensors[p + "gate_proj.weight"].float().T
    up = tensors[p + "up_proj.weight"].float().T
    down = tensors[p + "down_proj.weight"].float().T
    torch.manual_seed(4)
    x = torch.randn(40, DIMS.hidden_size)
    assert (x @ gate).abs().max() > 7 and (x @ up).abs().max() > 7
    # fp32 weights: the CPU path keeps the activation in fp32 too.
    out = mlp_mod.clamped_swiglu_mlp(x, gate, up, down, 7.0, 7.0)
    with torch.no_grad():
        torch.testing.assert_close(out, ref(x), atol=1e-4, rtol=1e-4)
    assert not mlp_mod.can_use_clamped_swiglu_mlp_kernel(
        x.bfloat16(), gate.bfloat16(), up.bfloat16(), down.bfloat16()
    )


# -- TP attention --------------------------------------------------------------


@pytest.mark.parametrize("tp", [2, 8])
def test_attention_prefill_then_decode_matches_hf(checkpoint, hf_text, fake_tp, tp):
    """TP attention ranks match HF: an SP prefill, then one decode step.

    The prefill writes the paged KV cache of each rank and runs flash
    attention. The decode step reads the cache through the decode attention
    op. The layer has the sparse indexer in HF, which keeps every key block
    at this context, so the HF attention is dense causal attention.
    """
    cfg = _cfg()
    tokens = 48
    layer = MOE_LAYER
    prefix = f"model.layers.{layer}.self_attn"
    torch.manual_seed(5)
    hidden = torch.randn(tokens + 1, cfg.hidden_size) * 0.5
    positions = torch.arange(tokens + 1)
    cos, sin = layers.MiniMaxM3RotaryEmbedding(cfg)(positions, torch.float32)
    blocks = 4

    def run(rank):
        attn = layers.MiniMaxM3Attention(cfg, layer)
        _load(attn, checkpoint, prefix, tp, rank)
        if tp == 8:
            assert (attn.num_real_heads_per_rank, attn.num_heads_per_rank) == (1, 2)
        shape = (blocks, attn.num_kv_heads_per_rank, BLOCK_SIZE, cfg.head_dim)
        attn.k_cache = torch.zeros(shape)
        attn.v_cache = torch.zeros(shape)
        chunk = tokens // tp
        x = hidden[:tokens][rank * chunk : (rank + 1) * chunk]
        md = _attn_metadata(layer, positions[:tokens], tokens, blocks)
        with torch.no_grad():
            pre = attn(x, positions[:tokens], (cos[:tokens], sin[:tokens]), md, True)
            md = _attn_metadata(layer, positions[tokens:], 1, blocks)
            dec = attn(
                hidden[tokens:],
                positions[tokens:],
                (cos[tokens:], sin[tokens:]),
                md,
                False,
            )
        return pre, dec

    outputs = run_ranks(run, tp)
    prefill = torch.cat([o[0] for o in outputs], dim=0)
    ref = hf_text.layers[layer].self_attn
    assert ref.indexer is not None
    cos_ref, sin_ref = hf_text.rotary_emb(hidden[None], positions[None])
    with torch.no_grad():
        expected, _ = ref(
            hidden[None],
            position_embeddings=(cos_ref, sin_ref),
            attention_mask=_causal_mask(tokens + 1),
            position_ids=positions[None],
        )
    torch.testing.assert_close(prefill, expected[0, :tokens], atol=2e-4, rtol=2e-3)
    for _, dec in outputs:
        torch.testing.assert_close(dec, expected[0, tokens:], atol=2e-4, rtol=2e-3)


def test_kv_write_maps_padding_slots_to_null_block(fake_tp):
    """A padding slot (-1) writes zeros to the null block 0, not to the last block."""
    cfg = _cfg()

    def run(rank):
        attn = layers.MiniMaxM3Attention(cfg, 0)
        blocks = 3
        attn.k_cache = torch.full((blocks, 1, BLOCK_SIZE, cfg.head_dim), 5.0)
        attn.v_cache = torch.full((blocks, 1, BLOCK_SIZE, cfg.head_dim), 5.0)
        k = torch.ones(1, 3, cfg.head_dim)
        v = torch.full((1, 3, cfg.head_dim), 2.0)
        slots = torch.tensor([BLOCK_SIZE + 1, -1, BLOCK_SIZE + 2])
        attn._write_cache(k, v, slots, BLOCK_SIZE)
        return attn

    attn = run_ranks(run, 8)[0]
    assert torch.equal(attn.k_cache[1, 0, 1], torch.ones(cfg.head_dim))
    assert torch.equal(attn.v_cache[1, 0, 2], torch.full((cfg.head_dim,), 2.0))
    # The padding token lands in the null block (block 0, position 0) as zeros.
    assert not attn.k_cache[0, 0, 0].any() and not attn.v_cache[0, 0, 0].any()
    assert torch.all(attn.k_cache[2] == 5.0) and torch.all(attn.v_cache[2] == 5.0)


def test_attention_refuses_context_past_sparse_window(fake_tp):
    """A KV context past the 2048-token sparse window stops the forward."""
    cfg = _cfg()

    def run(rank):
        attn = layers.MiniMaxM3Attention(cfg, 0)
        md = _attn_metadata(0, [0], 1, (cfg.sparse_window // BLOCK_SIZE) + 1)
        with pytest.raises(ValueError, match="sparse attention window 2048"):
            attn(torch.zeros(1, cfg.hidden_size), torch.zeros(1), None, md, False)

    run_ranks(run, 8)


# -- TP feed-forward -----------------------------------------------------------


@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize("layer", [DENSE_LAYER, MOE_LAYER], ids=["dense", "moe"])
def test_feed_forward_matches_hf(checkpoint, hf_text, fake_tp, layer, tp, prefill):
    """The TP dense MLP and the EP MoE block (router, routed and shared experts) match HF.

    Prefill gives each rank its SP chunk of the tokens, runs the blockwise
    MoE op, and reduce-scatters the outputs. Decode gives each rank all
    tokens and all-reduces the outputs.
    """
    cfg = _cfg()
    tokens = 64
    prefix = f"model.layers.{layer}.ffn"
    torch.manual_seed(6)
    # The router rounds its input to bf16 (the activation dtype of the model),
    # so give it bf16 values in fp32.
    hidden = torch.randn(tokens, cfg.hidden_size).bfloat16().float()
    positions = torch.arange(tokens)

    def run(rank):
        ffn = moe_mod.MiniMaxM3FeedForward(cfg, layer)
        _load(ffn, checkpoint, prefix, tp, rank)
        rank_tensor = torch.tensor([rank], dtype=torch.int32)
        chunk = tokens // tp
        x = hidden[rank * chunk : (rank + 1) * chunk] if prefill else hidden
        with torch.no_grad():
            return ffn(x, prefill, rank_tensor, positions)

    outputs = run_ranks(run, tp)
    actual = torch.cat(outputs, dim=0) if prefill else outputs[0]
    with torch.no_grad():
        expected = hf_text.layers[layer].mlp(hidden[None])[0]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)


def test_moe_prefill_ignores_padding_tokens(checkpoint, hf_text, fake_tp):
    """Prefill pad tokens (after the last real position) give no expert output."""
    cfg = _cfg()
    tp, real, tokens = 8, 40, 64
    prefix = f"model.layers.{MOE_LAYER}.ffn"
    torch.manual_seed(8)
    hidden = torch.randn(tokens, cfg.hidden_size).bfloat16().float()
    # The runner pads the positions of the prefill bucket with zeros.
    positions = torch.cat(
        [torch.arange(real), torch.zeros(tokens - real, dtype=torch.long)]
    )

    def run(rank):
        ffn = moe_mod.MiniMaxM3FeedForward(cfg, MOE_LAYER)
        _load(ffn, checkpoint, prefix, tp, rank)
        chunk = tokens // tp
        x = hidden[rank * chunk : (rank + 1) * chunk]
        with torch.no_grad():
            return ffn(x, True, torch.tensor([rank], dtype=torch.int32), positions)

    actual = torch.cat(run_ranks(run, tp), dim=0)
    mlp = hf_text.layers[MOE_LAYER].mlp
    with torch.no_grad():
        expected = mlp(hidden[None, :real])[0]
        shared = mlp.shared_experts(hidden[real:])
    torch.testing.assert_close(actual[:real], expected, atol=1e-4, rtol=1e-3)
    # A pad row keeps only the shared expert output.
    torch.testing.assert_close(actual[real:], shared, atol=1e-4, rtol=1e-3)


# -- TP sums in FP32 -----------------------------------------------------------


@pytest.mark.parametrize("scatter", [False, True], ids=["all_reduce", "scatter"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tp_sum_fp32_rounds_once(fake_tp, scatter, dtype):
    """The TP sum adds the partials of the ranks in FP32 and rounds one time.

    The result equals the FP32 sum of the partials rounded to BF16, for BF16
    and FP32 partials, in the all-reduce and the reduce-scatter layout.
    """
    tp, tokens = 8, 16
    torch.manual_seed(9)
    partials = [torch.randn(tokens, DIMS.hidden_size).to(dtype) for _ in range(tp)]

    def run(rank):
        return layers.tp_sum_fp32(
            current_tp_group(), partials[rank], scatter, torch.bfloat16
        )

    outputs = run_ranks(run, tp)
    total = partials[0].float()
    for p in partials[1:]:
        total = total + p.float()
    expected = total.to(torch.bfloat16)
    for rank, out in enumerate(outputs):
        assert out.dtype == torch.bfloat16
        ref = torch.chunk(expected, tp, dim=0)[rank] if scatter else expected
        assert torch.equal(out, ref)


@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
def test_bf16_blocks_sum_fp32_partials(checkpoint, fake_tp, monkeypatch, prefill):
    """In BF16, every TP sum of the attention and the feed-forward blocks is FP32.

    The attention of a MoE layer, the dense MLP and the MoE block run in BF16
    at TP 8. Each tensor that reaches the TP all-reduce or reduce-scatter is
    FP32, and each block returns BF16. The dense MLP output at TP 8 equals
    its TP 1 output up to the order of the FP32 sum: at most 1 BF16 ulp, on
    fewer than 1% of the elements.
    """
    sums = []
    lock = threading.Lock()
    all_reduce = FakeTPGroup.all_reduce

    def recording_all_reduce(self, x):
        with lock:
            sums.append(x.dtype)
        return all_reduce(self, x)

    monkeypatch.setattr(FakeTPGroup, "all_reduce", recording_all_reduce)
    cfg = _cfg(torch.bfloat16)
    tokens, blocks = 64, 4
    torch.manual_seed(10)
    hidden = torch.randn(tokens, cfg.hidden_size).bfloat16()
    positions = torch.arange(tokens)
    cos, sin = layers.MiniMaxM3RotaryEmbedding(cfg)(positions, torch.bfloat16)

    def run(rank, tp, with_attention=True):
        rank_tensor = torch.tensor([rank], dtype=torch.int32)
        chunk = tokens // tp
        x = hidden[rank * chunk : (rank + 1) * chunk] if prefill else hidden
        outs = {}
        for name, layer in (("dense", DENSE_LAYER), ("moe", MOE_LAYER)):
            ffn = moe_mod.MiniMaxM3FeedForward(cfg, layer)
            _load(ffn, checkpoint, f"model.layers.{layer}.ffn", tp, rank)
            with torch.no_grad():
                outs[name] = ffn(x, prefill, rank_tensor, positions)
        if not with_attention:
            return outs
        attn = layers.MiniMaxM3Attention(cfg, MOE_LAYER)
        _load(attn, checkpoint, f"model.layers.{MOE_LAYER}.self_attn", tp, rank)
        shape = (blocks, attn.num_kv_heads_per_rank, BLOCK_SIZE, cfg.head_dim)
        attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
        if prefill:
            md = _attn_metadata(MOE_LAYER, positions, tokens, blocks)
            args = (x, positions, (cos, sin), md, True)
        else:
            # One decode token at position 0.
            md = _attn_metadata(MOE_LAYER, positions[:1], 1, blocks)
            args = (hidden[:1], positions[:1], (cos[:1], sin[:1]), md, False)
        with torch.no_grad():
            outs["attention"] = attn(*args)
        return outs

    outputs = run_ranks(lambda rank: run(rank, 8), 8)
    assert sums and all(d == torch.float32 for d in sums), sums
    for outs in outputs:
        assert all(o.dtype == torch.bfloat16 for o in outs.values())

    single = run_ranks(lambda rank: run(rank, 1, False), 1)[0]["dense"]
    dense = (
        torch.cat([o["dense"] for o in outputs], dim=0)
        if prefill
        else outputs[0]["dense"]
    )
    differ = dense != single
    assert differ.float().mean() < 0.01, differ.float().mean()
    torch.testing.assert_close(dense.float(), single.float(), atol=1e-6, rtol=2**-7)
