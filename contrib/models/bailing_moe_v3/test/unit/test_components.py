# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""BailingMoeV3 component tests against the torch reference (CPU).

The modules of ``src/model.py`` run in FP32 with the weights of a tiny
random-weight checkpoint, and ``test/bailing_moe_v3_reference.py`` gives the
expected values. The reference shares no code with ``src/``.

1. ``test_chunk_kda_matches_token_recurrence``: the chunked KDA prefill
   against the delta rule one token at a time, for lengths below, at and
   across the 64-token chunk, with random decays and with every decay at the
   lower bound.
2. ``test_chunk_kda_resume_and_decode_step``: a prefill in two parts, and a
   decode step after the prefill, give the state and the outputs of one pass.
3. ``test_kda_layer_matches_reference``: a KDA layer through the paged state
   cache: a cold prefill with padding tokens on a page with stale content,
   then two decode steps with a padding row on the null page.
4. ``test_mla_layer_matches_reference``: an MLA layer through the paged key
   cache that starts out NaN (memory that no request wrote): a prefill with
   padding tokens, then two decode steps with a padding row whose slot is -1.
5. ``test_moe_block_matches_reference``: the router and the experts of a MoE
   layer.
6. ``test_tp2_partial_sums_match_tp1``: for each component, the sum of the
   outputs of the two TP 2 ranks equals the TP 1 output.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/bailing_moe_v3/test/unit/test_components.py -v
"""

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from bailing_moe_v3_reference import BailingMoeV3Reference
from bailing_moe_v3_test_utils import (
    TINY_KDA_LAYERS,
    TINY_MLA_LAYERS,
    attention_metadata,
    load_rank_shard,
    make_tiny_checkpoint,
    patch_tp_group,
    recurrent_metadata,
    tiny_config,
)

KDA_LAYER = TINY_KDA_LAYERS[0]  # layer 0: KDA with the dense MLP
MOE_KDA_LAYER = TINY_KDA_LAYERS[1]  # layer 1: KDA with a MoE block
MLA_LAYER = TINY_MLA_LAYERS[0]  # layer 2: MLA with a MoE block
BLOCK_SIZE = 16
NUM_BLOCKS = 12
NUM_PAGES = 6
PROMPT_LEN = 70  # crosses the 64-token KDA chunk
PADDED_LEN = 80


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_bailing_components")), stable_routing=False
    )


@pytest.fixture(scope="module")
def reference(tiny_checkpoint):
    return BailingMoeV3Reference(tiny_checkpoint, torch.float32)


def _build_fp32_model(checkpoint: str, monkeypatch, world_size: int = 1, rank: int = 0):
    """Build the src model in FP32 for one rank and load its shard of the tiny weights.

    The shard goes through the weight loaders of the model
    (``load_rank_shard``), so the test needs no process group.
    """
    model_module = src_module("model")
    config_cls = src_module("config").BailingMoeV3Config
    patch_tp_group(monkeypatch, model_module, world_size, rank)
    config = config_cls.from_configs(
        tiny_config(torch_dtype="float32"), NeuronConfig(on_device_sampling_config=None)
    )
    model = model_module.BailingMoeV3ForCausalLM(config)
    load_rank_shard(model, checkpoint, rank)
    return model.eval()


@pytest.fixture
def model_tp1(tiny_checkpoint, monkeypatch):
    return _build_fp32_model(tiny_checkpoint, monkeypatch)


def _hidden(t: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(t, tiny_config()["hidden_size"], generator=gen)


# =============================================================================
# 1-2. Chunked KDA
# =============================================================================


def _kda_inputs(t: int, decay: str, h: int = 2, d: int = 32, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    q = rand(t, h, d)
    k = rand(t, h, d)
    q = q / q.norm(dim=-1, keepdim=True) * d**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    v = rand(t, h, d)
    if decay == "lower_bound":
        g = torch.full((t, h, d), -5.0)
    else:
        g = -5.0 * torch.sigmoid(rand(t, h, d) * 2.0)
    beta = torch.sigmoid(rand(t, h))
    state = rand(h, d, d) * 0.1
    return q, k, v, g, beta, state


def _token_recurrence(q, k, v, g, beta, state):
    outs = []
    for s in range(q.shape[0]):
        state = state * torch.exp(g[s])[:, :, None]
        u = beta[s][:, None] * (v[s] - torch.einsum("hkv,hk->hv", state, k[s]))
        state = state + k[s][:, :, None] * u[:, None, :]
        outs.append(torch.einsum("hkv,hk->hv", state, q[s]))
    return torch.stack(outs), state


@pytest.mark.parametrize("decay", ["random", "lower_bound"])
@pytest.mark.parametrize("t", [1, 63, 64, 150])
def test_chunk_kda_matches_token_recurrence(t: int, decay: str):
    chunk_kda = src_module("model").chunk_kda
    q, k, v, g, beta, state = _kda_inputs(t, decay)
    o, s = chunk_kda(q, k, v, g, beta, state)
    o_ref, s_ref = _token_recurrence(q, k, v, g, beta, state)
    assert _rel_err(o, o_ref) < 1e-4
    assert _rel_err(s, s_ref) < 1e-4


def test_chunk_kda_resume_and_decode_step():
    model = src_module("model")
    q, k, v, g, beta, state = _kda_inputs(101, "random", seed=3)
    o_all, s_all = model.chunk_kda(
        q[:100], k[:100], v[:100], g[:100], beta[:100], state
    )
    o1, s1 = model.chunk_kda(q[:37], k[:37], v[:37], g[:37], beta[:37], state)
    o2, s2 = model.chunk_kda(
        q[37:100], k[37:100], v[37:100], g[37:100], beta[37:100], s1
    )
    assert _rel_err(torch.cat([o1, o2]), o_all) < 1e-4
    assert _rel_err(s2, s_all) < 1e-4
    o_step, s_step = model.recurrent_kda_step(
        q[100:], k[100:], v[100:], g[100:], beta[100:], s_all[None]
    )
    o_ref, s_ref = _token_recurrence(q, k, v, g, beta, state)
    assert _rel_err(o_step[0], o_ref[100]) < 1e-4
    assert _rel_err(s_step[0], s_ref) < 1e-4


# =============================================================================
# 3. KDA layer through the paged state cache
# =============================================================================


def _bind_states(kda) -> list[torch.Tensor]:
    from vllm_neuron.functional.recurrent_state import (
        prepare_mamba_state_cache_access,
    )

    views = [
        torch.randn(NUM_PAGES, *shape).to(dtype)
        for shape, dtype in zip(kda.state_shapes, kda.state_dtypes, strict=True)
    ]
    bases, layout = prepare_mamba_state_cache_access(views)
    kda.state_cache_bases = tuple(bases)
    kda.state_cache_layout = layout
    return views


def _padded(x: torch.Tensor, length: int) -> torch.Tensor:
    return torch.cat([x, torch.zeros(length - x.shape[0], x.shape[1])])


def _valid(n_real: int, length: int) -> torch.Tensor:
    return torch.arange(length) < n_real


def test_kda_layer_matches_reference(model_tp1, reference):
    kda = model_tp1.model.layers[KDA_LAYER].attention
    views = _bind_states(kda)
    page = 3
    stale = [view[0].clone() for view in views]
    x = _hidden(PROMPT_LEN + 2, seed=11)

    # Cold prefill on a page with random content, padded to the bucket.
    meta = {kda.layer_name: recurrent_metadata(PADDED_LEN, [page], [True])}
    out = kda(
        _padded(x[:PROMPT_LEN], PADDED_LEN), meta, _valid(PROMPT_LEN, PADDED_LEN), False
    )
    cache: dict = {}
    expected = reference.kda(KDA_LAYER, x[:PROMPT_LEN], cache)
    assert _rel_err(out[:PROMPT_LEN], expected) < 1e-4
    assert _rel_err(views[1][page], cache[("state", KDA_LAYER)]) < 1e-4

    # Two decode steps. Row 1 is a padding row on the null page 0.
    for step in range(2):
        rows = torch.stack([x[PROMPT_LEN + step], torch.zeros_like(x[0])])
        meta = {kda.layer_name: recurrent_metadata(1, [page, 0], [False, False])}
        out = kda(rows, meta, torch.tensor([True, False]), True)
        expected = reference.kda(KDA_LAYER, x[PROMPT_LEN + step][None], cache)
        assert _rel_err(out[:1], expected) < 1e-4
    assert _rel_err(views[1][page], cache[("state", KDA_LAYER)]) < 1e-4
    conv = cache[("conv", KDA_LAYER, "v_conv1d")]
    assert _rel_err(views[0][page][2], conv) < 1e-4
    # The null page is not written.
    assert all(torch.equal(v[0], s) for v, s in zip(views, stale, strict=True))


# =============================================================================
# 4. MLA layer through the paged key cache
# =============================================================================


def test_mla_layer_matches_reference(model_tp1, reference):
    mla = model_tp1.model.layers[MLA_LAYER].attention
    # The rows that the queries do not see hold NaN, as uninitialized memory
    # or the bytes of an earlier request can. They must not reach the output.
    mla.k_cache = torch.full((NUM_BLOCKS, 1, BLOCK_SIZE, mla.cache_width), float("nan"))
    blocks = torch.tensor([3, 5, 7, 9, 11, 2])
    rotary = model_tp1.model.rotary_emb
    x = _hidden(PROMPT_LEN + 2, seed=12)

    def slots(positions: torch.Tensor) -> torch.Tensor:
        return blocks[positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE

    # Prefill: padding tokens have position 0 and the null slot 0.
    positions = torch.zeros(PADDED_LEN, dtype=torch.int32)
    positions[:PROMPT_LEN] = torch.arange(PROMPT_LEN)
    slot_mapping = torch.zeros(PADDED_LEN, dtype=torch.int64)
    slot_mapping[:PROMPT_LEN] = slots(torch.arange(PROMPT_LEN))
    meta = attention_metadata(PADDED_LEN, slot_mapping, blocks[None], BLOCK_SIZE)
    cos, sin = rotary(positions, torch.float32)
    out = mla(
        _padded(x[:PROMPT_LEN], PADDED_LEN),
        positions,
        cos,
        sin,
        meta,
        _valid(PROMPT_LEN, PADDED_LEN),
        False,
    )
    cache: dict = {}
    expected = reference.mla(MLA_LAYER, x[:PROMPT_LEN], cache, 0)
    assert _rel_err(out[:PROMPT_LEN], expected) < 1e-4

    # Two decode steps. Row 1 is a padding row with slot -1 and block -1.
    # Block 11, the last block of the pool, belongs to the request: a -1 slot
    # that is not sent to the null block lands in its last row.
    for step in range(2):
        pos = PROMPT_LEN + step
        positions = torch.tensor([pos, 0], dtype=torch.int32)
        slot_mapping = torch.tensor([int(slots(torch.tensor(pos))), -1])
        table = torch.stack([blocks, torch.full_like(blocks, -1)])
        meta = attention_metadata(1, slot_mapping, table, BLOCK_SIZE)
        cos, sin = rotary(positions, torch.float32)
        rows = torch.stack([x[pos], torch.zeros_like(x[0])])
        out = mla(rows, positions, cos, sin, meta, slot_mapping >= BLOCK_SIZE, True)
        expected = reference.mla(MLA_LAYER, x[pos][None], cache, pos)
        assert torch.isfinite(out).all()
        assert _rel_err(out[:1], expected) < 1e-4
    # The padding row wrote only the null block: the unwritten rows of the
    # request's blocks and the blocks of no request keep their NaN.
    written = slots(torch.arange(PROMPT_LEN + 2))
    flat = mla.k_cache[:, 0].reshape(NUM_BLOCKS * BLOCK_SIZE, -1)
    untouched = torch.ones(NUM_BLOCKS * BLOCK_SIZE, dtype=torch.bool)
    untouched[written] = False
    untouched[:BLOCK_SIZE] = False  # the null block
    assert flat[untouched].isnan().all()
    assert torch.isfinite(flat[written]).all()


# =============================================================================
# 5. MoE block
# =============================================================================


def test_moe_block_matches_reference(model_tp1, reference):
    moe = model_tp1.model.layers[MOE_KDA_LAYER].mlp
    x = _hidden(50, seed=13)
    idx, weight = moe.gate(x)
    ref_idx, ref_weight = reference.route(MOE_KDA_LAYER, x)
    order, ref_order = idx.sort(dim=-1), ref_idx.sort(dim=-1)
    assert torch.equal(order.values, ref_order.values)
    assert (
        _rel_err(
            weight.gather(1, order.indices), ref_weight.gather(1, ref_order.indices)
        )
        < 1e-5
    )
    assert _rel_err(moe(x), reference.moe(MOE_KDA_LAYER, x)) < 1e-4


# =============================================================================
# 6. TP 2 shards
# =============================================================================


def _component_outputs(model, kind: str, x: torch.Tensor) -> torch.Tensor:
    """Run one component of one rank on ``x`` and return its partial output."""
    if kind == "mlp":
        return model.model.layers[KDA_LAYER].mlp(x)
    if kind == "moe":
        return model.model.layers[MOE_KDA_LAYER].mlp(x)
    if kind == "kda":
        kda = model.model.layers[KDA_LAYER].attention
        torch.manual_seed(0)
        _bind_states(kda)
        meta = {kda.layer_name: recurrent_metadata(x.shape[0], [1], [True])}
        return kda(x, meta, torch.ones(x.shape[0], dtype=torch.bool), False)
    mla = model.model.layers[MLA_LAYER].attention
    mla.k_cache = torch.zeros(NUM_BLOCKS, 1, BLOCK_SIZE, mla.cache_width)
    t = x.shape[0]
    positions = torch.arange(t, dtype=torch.int32)
    slot_mapping = BLOCK_SIZE + torch.arange(t)
    meta = attention_metadata(t, slot_mapping, torch.tensor([[1, 2, 3, 4]]), BLOCK_SIZE)
    cos, sin = model.model.rotary_emb(positions, torch.float32)
    return mla(x, positions, cos, sin, meta, torch.ones(t, dtype=torch.bool), False)


@pytest.mark.parametrize("kind", ["mlp", "moe", "kda", "mla"])
def test_tp2_partial_sums_match_tp1(tiny_checkpoint, monkeypatch, kind: str):
    x = _hidden(40, seed=14)
    full = _component_outputs(_build_fp32_model(tiny_checkpoint, monkeypatch), kind, x)
    parts = [
        _component_outputs(
            _build_fp32_model(tiny_checkpoint, monkeypatch, 2, rank), kind, x
        )
        for rank in range(2)
    ]
    assert _rel_err(parts[0] + parts[1], full) < 1e-4
