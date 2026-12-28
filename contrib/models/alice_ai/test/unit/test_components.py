# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""AliceAI component tests against the torch reference (CPU, float32).

The modules run in float32 here, so each check compares the math, the TP
sharding and the cache handling without bfloat16 rounding. The reference is
``test/alice_ai_reference.py``, a transcription of the HF model.

1. ``test_short_conv_matches_conv1d``: the depthwise causal conv with a
   carried history, and the history update at the last real token.
2. ``test_kda_chunked_matches_recurrence``: the chunked KDA prefill equals
   the token recurrence, also across chunk ends and with pad tokens.
3. ``test_attention_matches_reference``: the gated full attention at TP 1 and
   TP 2 (one query head and a copy of the KV head on each rank) over the paged
   KV cache: a one-step prefill, a prefill split over two steps and decode steps of
   two requests next to a pad row. A pad slot (-1) writes the null block only.
4. ``test_kda_matches_reference``: the KDA mixer at TP 1 and TP 2 over the
   recurrent state pages, in the same three cases.
5. ``test_moe_matches_reference``: the MoE partials of TP 1 and TP 2 ranks,
   summed and combined.
6. ``test_full_model_matches_reference``: the full tiny model at TP 1 through
   ``forward``: a prefill split over two steps, then decode steps.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/alice_ai/test/unit/test_components.py -v
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.utils.weight_loader import get_weight_loader

from _local_src import src_module
from alice_ai_reference import AliceAIReference
from alice_ai_test_utils import TINY_CONFIG, tiny_state_dict

# float32 on both sides: max |ours - reference| / max |reference|.
RTOL = 1e-4
BLOCK_SIZE = 4
NUM_BLOCKS = 16
NUM_PAGES = 4
TOKENS = 11


class _MockSlice:
    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def __getitem__(self, index):
        return self._tensor[index]

    def get_shape(self):
        return list(self._tensor.shape)


class _FakeTPGroup:
    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
        ReduceOp=SimpleNamespace(SUM=None),
    )
    monkeypatch.setattr(cpl, "dist", fake_dist)
    monkeypatch.setattr(embedding, "dist", fake_dist)


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.fixture(scope="module")
def weights() -> dict[str, torch.Tensor]:
    return {k: v.float() for k, v in tiny_state_dict(TINY_CONFIG).items()}


@pytest.fixture(scope="module")
def reference(weights) -> AliceAIReference:
    return AliceAIReference(TINY_CONFIG, weights, torch.float32)


@pytest.fixture(scope="module")
def config32():
    config = src_module("config").AliceAIConfig.from_configs(dict(TINY_CONFIG))
    return dataclasses.replace(config, torch_dtype=torch.float32)


def _load(module: torch.nn.Module, prefix: str, config, weights, rank: int):
    """Load the rank shard of each parameter of ``module`` (named under ``prefix``)."""
    mappings = src_module("model").build_checkpoint_mappings(config)
    if prefix:
        mappings = {
            k[len(prefix) + 1 :]: v
            for k, v in mappings.items()
            if k.startswith(prefix + ".")
        }
    state = {}
    for name, param in module.named_parameters():
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        state[name] = get_weight_loader(param).load(
            [_MockSlice(weights[k]) for k in keys], rank
        )
    missing, unexpected = module.load_state_dict(state, strict=True, assign=True)
    assert not missing and not unexpected
    return module.eval()


def _rank_modules(monkeypatch, build, prefix, config, weights, tp_size):
    modules = []
    for rank in range(tp_size):
        _patch_tp_group(monkeypatch, tp_size, rank)
        modules.append(_load(build(), prefix, config, weights, rank))
    return modules


def _hidden(tokens: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, TINY_CONFIG["hidden_size"], generator=gen)


def _rope(positions: torch.Tensor):
    model = src_module("model")
    cfg = TINY_CONFIG
    rotary_dim = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
    cos, sin = model.rope_cos_sin(
        positions, rotary_dim, cfg["rope_theta"], torch.float32
    )
    return cos.unsqueeze(1), sin.unsqueeze(1)


def _ref_rope(length: int):
    return _rope(torch.arange(length))


# =============================================================================
# Step layouts. Request A owns blocks 1-4 and state page 1, request B owns
# blocks 5-8 and state page 2. Block 0 and page 0 are the null entries.
# =============================================================================

_BLOCKS = {"A": [1, 2, 3, 4], "B": [5, 6, 7, 8]}
_PAGES = {"A": 1, "B": 2}


def _slot(request: str, position: int) -> int:
    return _BLOCKS[request][position // BLOCK_SIZE] * BLOCK_SIZE + (
        position % BLOCK_SIZE
    )


def _prefill_step(request: str, start: int, count: int, bucket: int) -> dict:
    """One prefill row: ``count`` real tokens from ``start``, padded to ``bucket``."""
    pad = bucket - count
    positions = list(range(start, start + count)) + [0] * pad
    slots = [_slot(request, p) for p in range(start, start + count)] + [-1] * pad
    return {
        "positions": torch.tensor(positions, dtype=torch.int32),
        "valid": torch.tensor([[True] * count + [False] * pad]),
        "attn": {
            "slot_mapping": torch.tensor(slots, dtype=torch.int64),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.tensor([_BLOCKS[request]], dtype=torch.int32),
        },
        "kda": {
            "recurrent_state_read_page_ids": torch.tensor(
                [[_PAGES[request]]], dtype=torch.int32
            ),
            "recurrent_state_write_page_ids": torch.tensor(
                [[_PAGES[request]]], dtype=torch.int32
            ),
            "recurrent_state_cold": torch.tensor([start == 0]),
        },
        "rows": 1,
    }


def _decode_step(positions: dict[str, int]) -> dict:
    """One decode row for each request in ``positions``, then one pad row."""
    rows = list(positions)
    return {
        "positions": torch.tensor(
            [positions[r] for r in rows] + [0], dtype=torch.int32
        ),
        "valid": torch.tensor([[True]] * len(rows) + [[False]]),
        "attn": {
            "slot_mapping": torch.tensor(
                [_slot(r, positions[r]) for r in rows] + [-1], dtype=torch.int64
            ),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.tensor(
                [_BLOCKS[r] for r in rows] + [[0, 0, 0, 0]], dtype=torch.int32
            ),
        },
        "kda": {
            "recurrent_state_read_page_ids": torch.tensor(
                [[_PAGES[r]] for r in rows] + [[0]], dtype=torch.int32
            ),
            "recurrent_state_write_page_ids": torch.tensor(
                [[_PAGES[r]] for r in rows] + [[0]], dtype=torch.int32
            ),
            "recurrent_state_cold": torch.tensor([False] * len(rows) + [True]),
        },
        "rows": len(rows) + 1,
    }


def _bind_attention(module) -> None:
    shape = (NUM_BLOCKS, module.num_kv_heads, BLOCK_SIZE, module.head_dim)
    module.k_cache = torch.zeros(shape)
    module.v_cache = torch.zeros(shape)


def _bind_kda(module) -> None:
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_neuron.functional.recurrent_state import (
        prepare_mamba_state_cache_access,
    )
    from vllm_neuron.model.kv_cache import carve_mamba_state_views

    spec = MambaSpec(
        block_size=1, shapes=module.state_shapes, dtypes=module.state_dtypes
    )
    raw = torch.zeros(NUM_PAGES * spec.page_size_bytes, dtype=torch.int8)
    bases, layout = prepare_mamba_state_cache_access(carve_mamba_state_views(raw, spec))
    module.state_cache_bases = tuple(bases)
    module.state_cache_layout = layout


# =============================================================================
# 1-2. Conv and chunked KDA
# =============================================================================


def test_short_conv_matches_conv1d():
    model = src_module("model")
    gen = torch.Generator().manual_seed(0)
    rows, seq, channels, kernel = 2, 9, 6, 4
    x = torch.randn(rows, seq, channels, generator=gen)
    history = torch.randn(rows, kernel - 1, channels, generator=gen)
    weight = torch.randn(channels, kernel, generator=gen)
    num_valid = torch.tensor([9, 5])

    out, new_history = model.short_conv(x, history, weight, num_valid)

    full = torch.cat([history, x], dim=1).transpose(1, 2)
    expected = F.silu(F.conv1d(full, weight.unsqueeze(1), groups=channels))
    torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-5, atol=1e-5)
    # The history holds the last K - 1 inputs up to the last real token.
    torch.testing.assert_close(new_history[0], x[0, -3:])
    torch.testing.assert_close(new_history[1], x[1, 2:5])


@pytest.mark.parametrize("seq, chunk", [(11, 4), (8, 4), (3, 64), (70, 64)])
def test_kda_chunked_matches_recurrence(seq: int, chunk: int):
    model = src_module("model")
    gen = torch.Generator().manual_seed(seq)
    heads, kdim, vdim = 2, 16, 8
    q = F.normalize(torch.randn(heads, seq, kdim, generator=gen), dim=-1) * kdim**-0.5
    k = F.normalize(torch.randn(heads, seq, kdim, generator=gen), dim=-1)
    v = torch.randn(heads, seq, vdim, generator=gen)
    g = -torch.rand(heads, seq, kdim, generator=gen) * 2.0
    beta = torch.rand(heads, seq, generator=gen)
    # The last two tokens are pads: no decay and no write.
    g[:, -2:] = 0.0
    beta[:, -2:] = 0.0
    state0 = torch.randn(heads, kdim, vdim, generator=gen)

    out, state = model.kda_chunked(q, k, v, g, beta, state0, chunk_size=chunk)

    expected = []
    ref_state = state0.unsqueeze(0)
    for t in range(seq):
        o, ref_state = model.kda_step(
            q[None, :, t],
            k[None, :, t],
            v[None, :, t],
            g[None, :, t],
            beta[None, :, t],
            ref_state,
        )
        expected.append(o[0])
    expected = torch.stack(expected, dim=1)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state, ref_state[0], rtol=1e-4, atol=1e-5)


# =============================================================================
# 3-4. Mixers over the caches
# =============================================================================


def _run(modules, step, x, kind: str) -> torch.Tensor:
    """Run each rank module on one step and sum the fp32 partials."""
    total = None
    for module in modules:
        if kind == "attention":
            cos, sin = _rope(step["positions"])
            out = module(
                x,
                step["positions"],
                cos,
                sin,
                {module.layer_name: step["attn"]},
                step["rows"],
            )
        else:
            out = module(
                x, step["valid"], {module.layer_name: step["kda"]}, step["rows"]
            )
        total = out if total is None else total + out
    return total


def _mixer_cases(monkeypatch, reference, config32, weights, tp_size, kind):
    """Check the three step layouts of one mixer against the reference."""
    model = src_module("model")
    layer = 3 if kind == "attention" else 1
    if kind == "attention":
        prefix = f"model.layers.{layer}.self_attn"
        build = partial_build = lambda: model.AliceAIAttention(config32, layer)  # noqa: E731
        bind = _bind_attention
    else:
        prefix = f"model.layers.{layer}.linear_attn"
        build = partial_build = lambda: model.AliceAIKDA(config32, layer)  # noqa: E731
        bind = _bind_kda
    del partial_build

    xa, xb = _hidden(TOKENS, 1), _hidden(TOKENS, 2)
    with torch.no_grad():
        if kind == "attention":
            cos, sin = _ref_rope(TOKENS)
            ref_a = reference.attention(
                prefix, xa[None], cos[:, 0][None], sin[:, 0][None]
            )[0]
            ref_b = reference.attention(
                prefix, xb[None], cos[:, 0][None], sin[:, 0][None]
            )[0]
        else:
            ref_a = reference.kda(prefix, xa[None])[0]
            ref_b = reference.kda(prefix, xb[None])[0]

    def fresh():
        modules = _rank_modules(monkeypatch, build, prefix, config32, weights, tp_size)
        for module in modules:
            bind(module)
        return modules

    def pad(x, bucket):
        return F.pad(x, (0, 0, 0, bucket - x.shape[0]))

    with torch.no_grad():
        # One-step prefill: 11 tokens in a 64-token bucket (one whole KDA chunk).
        modules = fresh()
        out = _run(modules, _prefill_step("A", 0, TOKENS, 64), pad(xa, 64), kind)
        assert _rel_err(out[:TOKENS], ref_a) < RTOL

        # A prefill split over two steps (7 + 4 tokens), each in an 8-token bucket.
        modules = fresh()
        out1 = _run(modules, _prefill_step("A", 0, 7, 8), pad(xa[:7], 8), kind)
        out2 = _run(modules, _prefill_step("A", 7, 4, 8), pad(xa[7:], 8), kind)
        assert _rel_err(out1[:7], ref_a[:7]) < RTOL
        assert _rel_err(out2[:4], ref_a[7:]) < RTOL

        # Decode: prefill 8 tokens of A and B, then decode both next to a
        # pad row (slot -1, null pages).
        modules = fresh()
        _run(modules, _prefill_step("A", 0, 8, 8), xa[:8], kind)
        _run(modules, _prefill_step("B", 0, 8, 8), xb[:8], kind)
        for t in range(8, TOKENS):
            step = _decode_step({"A": t, "B": t})
            x = torch.stack([xa[t], xb[t], torch.zeros_like(xa[t])])
            out = _run(modules, step, x, kind)
            assert _rel_err(out[0], ref_a[t]) < RTOL, t
            assert _rel_err(out[1], ref_b[t]) < RTOL, t
        if kind == "attention":
            # The pad slots wrote block 0 only. The last block is untouched.
            for module in modules:
                assert not module.k_cache[-1].any()
                assert not module.v_cache[-1].any()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_attention_matches_reference(
    monkeypatch, reference, config32, weights, tp_size
):
    _mixer_cases(monkeypatch, reference, config32, weights, tp_size, "attention")


@pytest.mark.parametrize("tp_size", [1, 2])
def test_kda_matches_reference(monkeypatch, reference, config32, weights, tp_size):
    _mixer_cases(monkeypatch, reference, config32, weights, tp_size, "kda")


# =============================================================================
# 5. MoE
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2])
def test_moe_matches_reference(monkeypatch, reference, config32, weights, tp_size):
    model = src_module("model")
    prefix = "model.layers.2.mlp"
    modules = _rank_modules(
        monkeypatch,
        lambda: model.AliceAIMoE(config32),
        prefix,
        config32,
        weights,
        tp_size,
    )
    x = _hidden(9, 3)
    with torch.no_grad():
        parts = sum(
            module(x, torch.tensor(rank)) for rank, module in enumerate(modules)
        )
        out = modules[0].combine(parts, x)
        expected = reference.moe(prefix, x[None])[0]
    assert _rel_err(out, expected) < RTOL


# =============================================================================
# 6. Full model
# =============================================================================


def test_full_model_matches_reference(monkeypatch, reference, config32, weights):
    """TP 1: a prefill split over two steps and three decode steps through forward."""
    model_module = src_module("model")
    _patch_tp_group(monkeypatch, 1, 0)
    model = _load(model_module.AliceAIForCausalLM(config32), "", config32, weights, 0)
    for layer in model.model.layers:
        if layer.layer_type == "full_attention":
            _bind_attention(layer.self_attn)
        else:
            _bind_kda(layer.linear_attn)

    gen = torch.Generator().manual_seed(4)
    ids = torch.randint(3, TINY_CONFIG["vocab_size"], (1, 12), generator=gen)
    with torch.no_grad():
        expected = reference(ids)[0]

    def metadata(step):
        md = {}
        for layer in model.model.layers:
            name = layer.mixer.layer_name
            md[name] = (
                step["attn"] if layer.layer_type == "full_attention" else step["kda"]
            )
        return md

    def run(step, tokens, sampling_positions):
        return model(
            input_ids=tokens,
            positions=step["positions"],
            attn_metadata=metadata(step),
            sampling_positions=sampling_positions,
        )

    with torch.no_grad():
        # Prefill tokens 0-5 and 6-8 in two steps, each in an 8-token bucket.
        step = _prefill_step("A", 0, 6, 8)
        out = run(step, F.pad(ids[0, :6], (0, 2)), torch.arange(6))
        assert _rel_err(out, expected[:6]) < RTOL
        step = _prefill_step("A", 6, 3, 8)
        out = run(step, F.pad(ids[0, 6:9], (0, 5)), torch.arange(3))
        assert _rel_err(out, expected[6:9]) < RTOL
        # Decode tokens 9-11 next to a pad row.
        for t in range(9, 12):
            step = _decode_step({"A": t})
            tokens = torch.tensor([ids[0, t].item(), 0])
            out = run(step, tokens, torch.arange(2))
            assert _rel_err(out[0], expected[t]) < RTOL, t
