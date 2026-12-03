# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU component tests of GLM-4.5 MoE against the transformers modules.

These tests need no Neuron device and no GLM-4.5-Air weights. Each test builds
the transformers module and the Neuron module from the same random weights on
the tiny configuration ``TINY`` of ``test/glm4_moe_test_utils.py``. The Neuron
weight loaders shard the weights for each TP rank. A torch computation runs
each rank, and the sum over the ranks must be equal to the transformers output.
The tests cover the padded Q heads, the partial-RoPE channel permutation, the
QKV bias, the padded dense MLP, the router, the MoE block with the shared
expert, the paged attention with unwritten cache slots and padding slots (-1),
the FP32 TP sums and the load-time weight check.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm4_moe/test/unit/test_components.py -v
"""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F


def _load_local_src():
    """Load this folder's ``test/_local_src.py`` by file location."""
    name = "contrib_glm4_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("glm4_moe_test_utils")
glm_model = _local_src.src_module("model")
Glm4MoeConfig = _local_src.src_module("config").Glm4MoeConfig

TINY = utils.TINY
FakeSafeSlice = utils.FakeSafeSlice
load_weights_from_slices = utils.load_weights_from_slices


@pytest.fixture(autouse=True)
def set_random_seed():
    torch.manual_seed(42)


# =============================================================================
# Helpers
# =============================================================================


def _hf_modeling():
    from transformers.models.glm4_moe import modeling_glm4_moe

    return modeling_glm4_moe


def _neuron_config() -> Glm4MoeConfig:
    fields = {k: v for k, v in TINY.items() if k in Glm4MoeConfig.__dataclass_fields__}
    return Glm4MoeConfig(**fields, torch_dtype=torch.float32)


@contextmanager
def _tp(world_size: int, rank: int):
    group = SimpleNamespace(
        world_size=world_size, rank_in_group=rank, device_group=None
    )
    with patch.object(glm_model, "get_tp_group", return_value=group):
        yield


def _rank_tensor(rank: int) -> torch.Tensor:
    """Return the int32 [1] TP rank tensor that the runner passes to forward."""
    return torch.tensor([rank], dtype=torch.int32)


def _fake_model_for_mappings(config: Glm4MoeConfig, world_size: int):
    """Return the minimum object that get_weight_mappings reads."""
    layers = []
    for i in range(config.num_hidden_layers):
        is_moe = i >= config.first_k_dense_replace
        mlp = SimpleNamespace(num_local_experts=config.n_routed_experts // world_size)
        layers.append(SimpleNamespace(is_moe=is_moe, mlp=mlp))
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def _module_mappings(config, world_size, rank, module_prefix) -> dict:
    """Return the mappings of one module, without the module prefix in the keys."""
    fake = _fake_model_for_mappings(config, world_size)
    full = glm_model.Glm4MoeForCausalLM.get_weight_mappings(fake, rank)
    return {
        name[len(module_prefix) :]: keys
        for name, keys in full.items()
        if name.startswith(module_prefix)
    }


def _load_module(module, slice_map, mappings, rank):
    state = load_weights_from_slices(module, slice_map, mappings, rank)
    module.load_state_dict(state, strict=True, assign=True)
    return module


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _causal_mask(T: int) -> torch.Tensor:
    mask = torch.full((T, T), float("-inf")).triu(1)
    return mask[None, None]


def _attention_rank_output(attn, x, positions, rope) -> torch.Tensor:
    """Run the prefill math of one rank in torch. Return the partial O-proj output."""
    T = x.shape[0]
    D = attn.head_dim
    hpr = attn.num_attention_heads_per_rank
    qkv = x @ attn.qkv_proj_weight + attn.qkv_proj_bias
    q, k, v = torch.split(qkv, [attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q = q.view(T, hpr, D)
    k = k.view(T, 1, D)
    v = v.view(T, 1, D)
    cos, sin = rope(positions, device=x.device, dtype=x.dtype)
    cos, sin = cos[:, None, :], sin[:, None, :]
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    scores = torch.einsum("thd,shd->hts", q, k.expand(T, hpr, D)) * attn.scaling
    scores = scores + _causal_mask(T)[0]
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hts,shd->thd", probs, v.expand(T, hpr, D)).reshape(T, hpr * D)
    return out @ attn.o_proj_weight


def _hf_dense_routing(hf_moe, x: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Return the transformers routing weights as a dense [T, E] tensor.

    ``gate(x)`` gives the router logits, and ``route_tokens_to_experts`` gives
    the expert indices and their weights. Identify each output by its dtype and
    its shape.
    """
    T = x.shape[0]
    out = hf_moe.gate(x)
    if hasattr(hf_moe, "route_tokens_to_experts") and torch.is_tensor(out):
        out = hf_moe.route_tokens_to_experts(out)
    assert isinstance(out, (tuple, list)), f"Unknown router output: {type(out)}"
    int_outs = [t for t in out if torch.is_tensor(t) and not t.is_floating_point()]
    float_outs = [t for t in out if torch.is_tensor(t) and t.is_floating_point()]
    assert len(int_outs) == 1, f"The router gives {len(int_outs)} index tensors."
    idx = int_outs[0].reshape(T, -1).long()
    k = idx.shape[-1]
    topk = [t for t in float_outs if t.numel() == T * k]
    assert len(topk) == 1, "The router gives no unique [T, k] weight tensor."
    dense = torch.zeros(T, num_experts, dtype=torch.float32)
    return dense.scatter(1, idx, topk[0].reshape(T, k).float())


def _attention_slices(hf_attn) -> dict:
    return {
        f"model.layers.0.self_attn.{k}": FakeSafeSlice(v.detach())
        for k, v in hf_attn.state_dict().items()
    }


# =============================================================================
# Layout helpers
# =============================================================================


class TestLayoutHelpers:
    @pytest.mark.parametrize("world_size", [8, 16, 32])
    def test_padded_heads_cover_every_real_head_once(self, world_size):
        """At each supported TP of GLM-4.5-Air, each real Q head is on one rank.

        Each rank holds the padded heads of one KV group or of part of one
        group, with that group's KV head.
        """
        seen = []
        per_rank = 128 // world_size
        for rank in range(world_size):
            heads, kv_head = glm_model.padded_q_heads_for_rank(rank, world_size, 96, 8)
            assert len(heads) == per_rank
            assert kv_head == rank * per_rank // 16
            for h in heads:
                if h >= 0:
                    assert h // 12 == kv_head
                    seen.append(h)
        assert sorted(seen) == list(range(96))

    def test_padded_heads_at_device_tp(self):
        """TP 32: 4 slots per rank, and every fourth rank holds pad heads only."""
        layout = [
            glm_model.padded_q_heads_for_rank(r, utils.DEVICE_TP, 96, 8)
            for r in range(utils.DEVICE_TP)
        ]
        assert layout[0] == ([0, 1, 2, 3], 0)
        assert layout[2] == ([8, 9, 10, 11], 0)
        assert layout[3] == ([-1, -1, -1, -1], 0)
        assert layout[31] == ([-1, -1, -1, -1], 7)
        pad_only = [r for r, (heads, _) in enumerate(layout) if max(heads) < 0]
        assert pad_only == list(range(3, 32, 4))

    def test_rope_permutation_matches_hf_partial_rope(self):
        """The permuted full-head RoPE is equal to the HF partial RoPE."""
        head_dim, rotary_dim, theta = 128, 64, 1_000_000.0
        T = 7
        x = torch.randn(T, 3, head_dim)
        positions = torch.tensor([0, 1, 5, 100, 1000, 2047, 70000])

        # HF partial RoPE on the original layout.
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
        )
        freqs = positions[:, None].float() * inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]
        x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        hf = torch.cat([x_rot * cos + _rotate_half(x_rot) * sin, x_pass], dim=-1)

        # Permuted layout with the zero-padded frequencies.
        perm = glm_model.rope_channel_permutation(head_dim, rotary_dim)
        cfg = Glm4MoeConfig(
            head_dim=head_dim, partial_rotary_factor=0.5, rope_theta=theta
        )
        cos_p, sin_p = glm_model.Glm4MoeRotaryEmbedding(cfg)(
            positions, device=x.device, dtype=x.dtype
        )
        xp = x[..., perm]
        ours = xp * cos_p[:, None] + _rotate_half(xp) * sin_p[:, None]

        torch.testing.assert_close(ours, hf[..., perm], rtol=1e-5, atol=1e-5)

    def test_rope_tables_match_transformers(self):
        """The rotary tables give the transformers partial RoPE (tiny config)."""
        hf = _hf_modeling()
        hf_cfg = utils.tiny_hf_config()
        hf_rope = hf.Glm4MoeRotaryEmbedding(config=hf_cfg)
        positions = torch.arange(0, 1024, 37)
        x = torch.randn(1, positions.numel(), TINY["hidden_size"])
        cos_hf, sin_hf = hf_rope(x, positions[None])
        rotary_half = TINY["head_dim"] // 4
        cos, sin = glm_model.Glm4MoeRotaryEmbedding(_neuron_config())(
            positions, device=x.device, dtype=torch.float32
        )
        # The first rotary_dim / 2 frequencies of each half are the HF ones,
        # and the pass-through channels have a zero frequency.
        half = TINY["head_dim"] // 2
        for start in (0, half):
            torch.testing.assert_close(
                cos[:, start : start + rotary_half], cos_hf[0, :, :rotary_half]
            )
            torch.testing.assert_close(
                sin[:, start : start + rotary_half], sin_hf[0, :, :rotary_half]
            )
            assert (cos[:, start + rotary_half : start + half] == 1).all()
            assert not sin[:, start + rotary_half : start + half].any()

    def test_rope_permutation_is_on_cpu_in_meta_context(self):
        """The runner builds the model on meta. The permutation must stay on the CPU."""
        with torch.device("meta"):
            perm = glm_model.rope_channel_permutation(8, 4)
        assert perm.device.type == "cpu"
        assert perm.tolist() == [0, 1, 4, 5, 2, 3, 6, 7]

    @pytest.mark.parametrize("scatter", [True, False])
    def test_tp_sum_reduces_in_fp32(self, scatter):
        """The TP collectives get FP32 partials, and the caller gets the input dtype."""
        world_size = utils.DEVICE_TP
        partials = [
            torch.randn(world_size, 64).to(torch.bfloat16) for _ in range(world_size)
        ]
        seen = []

        def reduce_scatter(t, dim=0):
            seen.append(t.dtype)
            total = torch.stack(partials).to(t.dtype).sum(0)
            return total.chunk(world_size, dim=dim)[0]

        def all_reduce(t):
            seen.append(t.dtype)
            return torch.stack(partials).to(t.dtype).sum(0)

        group = SimpleNamespace(reduce_scatter=reduce_scatter, all_reduce=all_reduce)
        out = glm_model._tp_sum(group, partials[0], scatter=scatter)

        assert seen == [torch.float32]
        assert out.dtype == torch.bfloat16
        exact = torch.stack(partials).double().sum(0)
        if scatter:
            exact = exact.chunk(world_size, dim=0)[0]
        # The FP32 sum has one BF16 rounding only, so the error is at most one
        # BF16 ULP.
        torch.testing.assert_close(out.double(), exact, rtol=2**-7, atol=1e-4)

    @pytest.mark.parametrize("rank", [0, 1, 3, 7])
    def test_attention_built_on_meta_loads_same_weights_as_cpu(self, rank):
        """An attention module built on meta, as the runner does, loads exact weights.

        At TP 8 ranks 3 and 7 hold pad Q heads only, but they load a real K
        head. Ranks 0 and 1 hold real Q heads.
        """
        world_size = 8
        hf = _hf_modeling()
        hf_attn = hf.Glm4MoeAttention(utils.tiny_hf_config(), layer_idx=0).eval()
        utils.randomize(hf_attn)
        slice_map = _attention_slices(hf_attn)
        cfg = _neuron_config()
        mappings = _module_mappings(cfg, world_size, rank, "model.layers.0.self_attn.")
        with _tp(world_size, rank):
            cpu_attn = glm_model.Glm4MoeAttention(cfg, layer_idx=0)
            with torch.device("meta"):
                meta_attn = glm_model.Glm4MoeAttention(cfg, layer_idx=0)
        assert all(p.is_meta for p in meta_attn.parameters())

        expected = load_weights_from_slices(cpu_attn, slice_map, mappings, rank)
        loaded = load_weights_from_slices(meta_attn, slice_map, mappings, rank)
        glm_model.validate_loaded_weights(meta_attn, loaded, rank)
        assert loaded.keys() == expected.keys()
        for name, tensor in loaded.items():
            assert torch.equal(tensor, expected[name]), name
        heads, _ = glm_model.padded_q_heads_for_rank(rank, world_size, 24, 2)
        q = loaded["qkv_proj_weight"][:, : cpu_attn.q_size]
        assert q.any() == (max(heads) >= 0)


# =============================================================================
# Component parity against transformers on the tiny configuration
# =============================================================================


class TestComponentParity:
    @pytest.mark.parametrize("world_size", [2, 8, 32])
    def test_attention_matches_hf(self, world_size):
        """Padded and permuted TP attention is equal to HF Glm4MoeAttention."""
        hf = _hf_modeling()
        hf_cfg = utils.tiny_hf_config()
        hf_attn = hf.Glm4MoeAttention(hf_cfg, layer_idx=0).eval()
        utils.randomize(hf_attn)
        hf_rope = hf.Glm4MoeRotaryEmbedding(config=hf_cfg)

        T = 12
        x = torch.randn(T, TINY["hidden_size"])
        positions = torch.arange(T) + 300
        cos, sin = hf_rope(x[None], positions[None])
        # The HF reference uses the partial RoPE.
        assert cos.shape[-1] == TINY["head_dim"] // 2
        with torch.no_grad():
            expected = hf_attn(
                hidden_states=x[None],
                position_embeddings=(cos, sin),
                attention_mask=_causal_mask(T),
            )[0][0]

        cfg = _neuron_config()
        slice_map = _attention_slices(hf_attn)
        rope = glm_model.Glm4MoeRotaryEmbedding(cfg)
        total = torch.zeros_like(expected)
        for rank in range(world_size):
            with _tp(world_size, rank):
                attn = glm_model.Glm4MoeAttention(cfg, layer_idx=0)
                mappings = _module_mappings(
                    cfg, world_size, rank, "model.layers.0.self_attn."
                )
                _load_module(attn, slice_map, mappings, rank)
            with torch.no_grad():
                total += _attention_rank_output(attn, x, positions, rope)

        torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-5)

    def test_paged_attention_ignores_unwritten_cache_slots(self):
        """The paged attention reads only the prior slots. NaN in a slot is safe."""
        Hq, D, S_ctx = 3, 8, 12
        scale = D**-0.5

        def dense(q, k, v):
            # q [Hq, S, D], k and v [L, D]. The last S keys are the active tokens.
            S, L = q.shape[1], k.shape[0]
            scores = torch.einsum("hsd,ld->hsl", q, k) * scale
            q_pos = torch.arange(S)[:, None] + (L - S)
            allowed = torch.arange(L)[None] <= q_pos
            scores = scores.masked_fill(~allowed, float("-inf"))
            return torch.einsum("hsl,ld->hsd", torch.softmax(scores, -1), v)

        # Prefill chunk: one sequence, 7 prior tokens, 5 active tokens.
        # Decode: two sequences with 1 active token each, and 0 and 9 prior tokens.
        for priors, S in (([7], 5), ([0, 9], 1)):
            B = len(priors)
            q = torch.randn(B, Hq, S, D)
            k_new, v_new = torch.randn(B, S, D), torch.randn(B, S, D)
            k_ctx = torch.full((B, S_ctx, D), float("nan"))
            v_ctx = torch.full((B, S_ctx, D), float("nan"))
            k_prior = [torch.randn(p, D) for p in priors]
            v_prior = [torch.randn(p, D) for p in priors]
            for b, p in enumerate(priors):
                k_ctx[b, :p] = k_prior[b]
                v_ctx[b, :p] = v_prior[b]
            out = glm_model.glm4_moe_paged_attention(
                q, k_new, v_new, k_ctx, v_ctx, torch.tensor(priors), scale
            )
            assert torch.isfinite(out).all()
            for b in range(B):
                k_all = torch.cat([k_prior[b], k_new[b]])
                v_all = torch.cat([v_prior[b], v_new[b]])
                torch.testing.assert_close(
                    out[b], dense(q[b], k_all, v_all), rtol=1e-5, atol=1e-5
                )

    @pytest.mark.parametrize("world_size", [2, 8])
    def test_attention_module_prefill_and_decode_match_hf(self, world_size):
        """The module paths with a paged cache are equal to HF Glm4MoeAttention.

        The test runs two prefill chunks (the segmented route, which reads the
        first chunk from the cache) and one decode step. The second chunk has 3
        padding tokens with slot -1, which ``paged_slot_indices`` sends to the
        null block 0. Every cache slot starts as NaN, and the unused
        block-table entries point to the null block.
        """
        hf = _hf_modeling()
        hf_cfg = utils.tiny_hf_config()
        hf_attn = hf.Glm4MoeAttention(hf_cfg, layer_idx=0).eval()
        utils.randomize(hf_attn)
        hf_rope = hf.Glm4MoeRotaryEmbedding(config=hf_cfg)

        N = 13  # 7 + 5 prefill tokens, then 1 decode token.
        chunks = [(0, 7, 0), (7, 12, 3)]  # (start, end, pad tokens)
        x = torch.randn(N, TINY["hidden_size"])
        positions = torch.arange(N)
        cos, sin = hf_rope(x[None], positions[None])
        with torch.no_grad():
            expected = hf_attn(
                hidden_states=x[None],
                position_embeddings=(cos, sin),
                attention_mask=_causal_mask(N),
            )[0][0]

        block_size, num_blocks, D = 4, 8, TINY["head_dim"]
        block_table = torch.tensor([[3, 5, 6, 2, 0, 0]], dtype=torch.int32)

        def slots(pos: torch.Tensor) -> torch.Tensor:
            return block_table[0, pos // block_size].long() * block_size + (
                pos % block_size
            )

        def meta(slot_mapping, max_query_len, cached_seq_len):
            return {
                "layers.0.self_attn": {
                    "slot_mapping": slot_mapping,
                    "block_size": block_size,
                    "block_table_tensor": block_table,
                    "max_blocks_per_seq": block_table.shape[1],
                    "max_query_len": max_query_len,
                    "decode_token_threshold": 1,
                    "cached_seq_len": torch.tensor([[cached_seq_len]]),
                    "kv_segment_size": 512,
                }
            }

        cfg = _neuron_config()
        rope = glm_model.Glm4MoeRotaryEmbedding(cfg)
        slice_map = _attention_slices(hf_attn)
        # The fake TP group returns the partial output of the rank. The test
        # sums the partial outputs of all ranks.
        group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=0,
            device_group=None,
            reduce_scatter=lambda t, dim=0: t,
            all_reduce=lambda t: t,
        )
        prefill_total = torch.zeros(12, TINY["hidden_size"])
        decode_total = torch.zeros(1, TINY["hidden_size"])
        for rank in range(world_size):
            group.rank_in_group = rank
            with patch.object(glm_model, "get_tp_group", return_value=group):
                attn = glm_model.Glm4MoeAttention(cfg, layer_idx=0)
                mappings = _module_mappings(
                    cfg, world_size, rank, "model.layers.0.self_attn."
                )
                _load_module(attn, slice_map, mappings, rank)
            attn.k_cache = torch.full((num_blocks, 1, block_size, D), float("nan"))
            attn.v_cache = torch.full((num_blocks, 1, block_size, D), float("nan"))
            with torch.no_grad():
                for start, end, pad in chunks:
                    pos = torch.cat([positions[start:end], torch.zeros(pad).long()])
                    slot_mapping = torch.cat(
                        [slots(positions[start:end]), torch.full((pad,), -1)]
                    )
                    hidden = torch.cat([x[start:end], torch.randn(pad, x.shape[1])])
                    out = attn.forward_prefill(
                        hidden,
                        pos,
                        rope(pos, device=x.device, dtype=x.dtype),
                        meta(slot_mapping, end - start + pad, start),
                    )
                    assert torch.isfinite(out[: end - start]).all()
                    prefill_total[start:end] += out[: end - start]
                # The padding slots went to the null block, and no real block
                # was overwritten: blocks 1, 4 and 7 are never in the table.
                for unused in (1, 4, 7):
                    assert torch.isnan(attn.k_cache[unused]).all()
                pos = positions[12:13]
                out = attn.forward_decode(
                    x[12:13],
                    pos,
                    rope(pos, device=x.device, dtype=x.dtype),
                    meta(slots(pos), 1, 0),
                )
                decode_total += out

        torch.testing.assert_close(prefill_total, expected[:12], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(decode_total, expected[12:], rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("world_size", [4, 8])
    def test_dense_mlp_matches_hf(self, world_size):
        """The padded TP dense MLP of layer 0 is equal to HF Glm4MoeMLP."""
        hf = _hf_modeling()
        hf_mlp = hf.Glm4MoeMLP(utils.tiny_hf_config()).eval()
        utils.randomize(hf_mlp)
        x = torch.randn(9, TINY["hidden_size"])
        with torch.no_grad():
            expected = hf_mlp(x)

        cfg = _neuron_config()
        slice_map = {
            f"model.layers.0.mlp.{k}": FakeSafeSlice(v.detach())
            for k, v in hf_mlp.state_dict().items()
        }
        total = torch.zeros_like(expected)
        for rank in range(world_size):
            with _tp(world_size, rank):
                mlp = glm_model.Glm4MoeMLP(cfg)
                mappings = _module_mappings(
                    cfg, world_size, rank, "model.layers.0.mlp."
                )
                _load_module(mlp, slice_map, mappings, rank)
            assert mlp.intermediate_size_per_rank % 128 == 0
            with torch.no_grad():
                h = F.silu(x @ mlp.gate_proj_weight) * (x @ mlp.up_proj_weight)
                total += h @ mlp.down_proj_weight

        torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-5)

    def test_router_matches_hf(self):
        """glm4_moe_route gives the HF selection and the HF weights."""
        hf = _hf_modeling()
        hf_moe = hf.Glm4MoeMoE(utils.tiny_hf_config()).eval()
        utils.randomize(hf_moe)
        x = torch.randn(32, TINY["hidden_size"])
        with torch.no_grad():
            expected = _hf_dense_routing(hf_moe, x, TINY["n_routed_experts"])
            ours = glm_model.glm4_moe_route(
                x,
                hf_moe.gate.weight,
                hf_moe.gate.e_score_correction_bias,
                TINY["num_experts_per_tok"],
                TINY["norm_topk_prob"],
                TINY["routed_scaling_factor"],
            )
        assert torch.equal(ours != 0, expected != 0)
        torch.testing.assert_close(ours, expected, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("world_size", [8, 16])
    def test_moe_block_matches_hf(self, world_size):
        """The sum of the TP-rank MoE partials is equal to HF Glm4MoeMoE."""
        hf = _hf_modeling()
        hf_moe = hf.Glm4MoeMoE(utils.tiny_hf_config()).eval()
        utils.randomize(hf_moe)
        T = 24
        x = torch.randn(T, TINY["hidden_size"])
        with torch.no_grad():
            expected = hf_moe(x[None])[0]

        cfg = _neuron_config()
        ckpt = utils.hf_moe_checkpoint_state(
            {k: v.detach() for k, v in hf_moe.state_dict().items()},
            TINY["n_routed_experts"],
            TINY["hidden_size"],
            TINY["moe_intermediate_size"],
        )
        slice_map = {
            f"model.layers.1.mlp.{k}": FakeSafeSlice(v) for k, v in ckpt.items()
        }
        total = torch.zeros_like(expected)
        for rank in range(world_size):
            with _tp(world_size, rank):
                moe = glm_model.Glm4MoeMoE(cfg)
                mappings = _module_mappings(
                    cfg, world_size, rank, "model.layers.1.mlp."
                )
                _load_module(moe, slice_map, mappings, rank)
            assert moe.gate_weight.dtype == torch.float32
            assert moe.num_local_experts == TINY["n_routed_experts"] // world_size
            with torch.no_grad():
                total += moe.local_partial(x, rank=_rank_tensor(rank))

        torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("world_size", [8, 16])
    def test_moe_block_uses_rank_tensor_only(self, world_size):
        """One module that is built at rank 0 gives each rank's partial from the rank tensor.

        The native route traces one graph for all ranks. Only the weights and
        the rank tensor change between ranks. Thus the module must not keep a
        Python rank in its forward.
        """
        hf = _hf_modeling()
        hf_moe = hf.Glm4MoeMoE(utils.tiny_hf_config()).eval()
        utils.randomize(hf_moe)
        T = 24
        x = torch.randn(T, TINY["hidden_size"])
        with torch.no_grad():
            expected = hf_moe(x[None])[0]

        cfg = _neuron_config()
        ckpt = utils.hf_moe_checkpoint_state(
            {k: v.detach() for k, v in hf_moe.state_dict().items()},
            TINY["n_routed_experts"],
            TINY["hidden_size"],
            TINY["moe_intermediate_size"],
        )
        slice_map = {
            f"model.layers.1.mlp.{k}": FakeSafeSlice(v) for k, v in ckpt.items()
        }
        total = torch.zeros_like(expected)
        for rank in range(world_size):
            # Build every module at rank 0. Load the weights of the real rank.
            with _tp(world_size, 0):
                moe = glm_model.Glm4MoeMoE(cfg)
            mappings = _module_mappings(cfg, world_size, rank, "model.layers.1.mlp.")
            _load_module(moe, slice_map, mappings, rank)
            with torch.no_grad():
                total += moe.local_partial(x, rank=_rank_tensor(rank))

        torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-5)

    def test_router_selects_exactly_top_k_on_ties(self):
        """A tie selects exactly top_k experts, and the lowest index wins."""
        H, E, k = 4, 8, 2
        # A zero router weight gives the same score for every expert.
        weight = torch.zeros(E, H)
        bias = torch.zeros(E)
        bias[5] = 1.0
        w = glm_model.glm4_moe_route(torch.randn(3, H), weight, bias, k, True, 2.5)
        assert ((w != 0).sum(dim=-1) == k).all()
        assert (w[:, 5] != 0).all() and (w[:, 0] != 0).all()
        torch.testing.assert_close(w.sum(dim=-1), torch.full((3,), 2.5))

    def test_router_full_tie_selects_lowest_indices_and_stays_finite(self):
        """A full tie selects experts 0..top_k-1. Large inputs give finite weights."""
        H, E, k = 4, 16, 8
        w = glm_model.glm4_moe_route(
            torch.randn(3, H), torch.zeros(E, H), torch.zeros(E), k, True, 1.0
        )
        assert torch.equal(w[:, :k] != 0, torch.ones(3, k, dtype=torch.bool))
        assert not w[:, k:].any()

        # Saturated sigmoid scores (0 and 1) must not give NaN or inf.
        x = torch.randn(5, H) * 1e4
        weight = torch.randn(E, H)
        bias = torch.randn(E) * 1e-2
        w = glm_model.glm4_moe_route(x, weight, bias, k, True, 1.0)
        assert torch.isfinite(w).all()
        assert ((w != 0).sum(dim=-1) <= k).all()
        assert torch.isfinite(w.to(torch.bfloat16).float()).all()

    def test_validate_loaded_weights_finds_each_defect(self):
        """The load-time check accepts good weights and names each defect."""
        module = torch.nn.Sequential(
            torch.nn.Linear(4, 3, bias=True), torch.nn.Linear(3, 2, bias=False)
        ).to(torch.bfloat16)
        good = {n: torch.randn_like(p) for n, p in module.named_parameters()}
        glm_model.validate_loaded_weights(module, good, 0)

        bad = dict(good)
        nan_weight = good["0.weight"].clone()
        nan_weight[1, 2] = float("nan")
        bad["0.weight"] = nan_weight
        bad["0.bias"] = good["0.bias"].float()
        del bad["1.weight"]
        with pytest.raises(RuntimeError) as err:
            glm_model.validate_loaded_weights(module, bad, 7)
        message = str(err.value)
        assert "TP rank 7 loaded 3 incorrect weights" in message
        assert "0.weight: 1 of 12 values are not finite" in message
        assert "0.bias: loaded (3,) torch.float32" in message
        assert "1.weight: no loaded value" in message
