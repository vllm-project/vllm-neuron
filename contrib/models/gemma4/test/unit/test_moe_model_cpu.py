# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 mixture-of-experts layers (gemma-4-26B-A4B layout) on the real ``model.py``.

Runs ``Gemma4ForCausalLM`` from ``src/model.py`` at TP=1 in vLLM Neuron CPU mode (``VLLM_NEURON_CPU_MODE=1``: the MoE
experts take the torch GeGLU path, the attention its torch path), with the weights loaded by ``load_weights`` from a
safetensors file in the Hub layout (``experts.gate_up_proj [E, 2I, H]`` fused, ``router.*``, the three extra norms) and
the KV cache from ``get_kv_spec`` / ``bind_kv_cache``. The reference is Hugging Face ``Gemma4ForCausalLM`` in float32
with the same random weights.

Tiny config: 4 layers ``S F S F``, 8 experts top-2, expert width 32, dense MLP 96 alongside, K = V on the global layers
(``attention_k_eq_v``, 2 global KV heads as in 26B-A4B), window 8, block 4. Checked:

- prefill logits of every position, a chunked prefill (segmented attention), one decode step on a window-trimmed paged
  table with poisoned unwritten slots;
- the router (affinities and top-k) and one MoE decoder layer against transformers' own modules;
- negative controls, each moving the logits far outside the tolerance: ``per_expert_scale`` ignored, the router fed the
  pre-FFN-normed input instead of the raw residual, the expert branch without ``post_feedforward_layernorm_2``, one
  post-FFN norm over the sum instead of the per-branch norms, and SiLU experts instead of GELU-tanh;
- the expert weights per rank (gate / up split of the fused tensor, I-sharding, H / I padding) for TP 4.

Needs vLLM + vLLM Neuron (the package conftest registers the model); skipped otherwise.
"""

import os
import socket

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("vllm_neuron")
safetensors_torch = pytest.importorskip("safetensors.torch")

if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
    pytest.skip("needs VLLM_NEURON_CPU_MODE=1", allow_module_level=True)

S, F = "sliding_attention", "full_attention"
LAYER_TYPES = [S, F, S, F]
WINDOW, BLOCK, SEQ, VOCAB = 8, 4, 30, 96
E, TOP_K, MOE_I = 8, 2, 32
TINY = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=len(LAYER_TYPES),
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=32,
    global_head_dim=64,
    num_global_key_value_heads=2,
    attention_k_eq_v=True,
    sliding_window=WINDOW,
    layer_types=LAYER_TYPES,
    hidden_size_per_layer_input=0,
    num_kv_shared_layers=0,
    enable_moe_block=True,
    num_experts=E,
    top_k_experts=TOP_K,
    moe_intermediate_size=MOE_I,
    final_logit_softcapping=30.0,
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
    rope_parameters={
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 100.0, "rope_type": "default"},
    },
)
PREFIX = "model.language_model."


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module", autouse=True)
def tp1():
    """vLLM TP group of size 1 (gloo) inside a default vLLM config (the cache dtype is read at load)."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    ctx = set_current_vllm_config(VllmConfig())
    ctx.__enter__()
    if not ps.model_parallel_is_initialized():
        ps.init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{_free_port()}",
            backend="gloo",
        )
        ps.initialize_model_parallel(1)
    # The blockwise MoE mapping reads each group's rank as a tensor (the runner stamps it at startup).
    from vllm_neuron.parallel.neuron_parallel_state import stamp_spmd_rank_tensors

    stamp_spmd_rank_tensors("cpu")
    yield
    ctx.__exit__(None, None, None)


# ---------------------------------------------------------------------------------------------------------------
# Reference and checkpoint
# ---------------------------------------------------------------------------------------------------------------


def _hf_model(overrides=None, seed=0):
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(**{**TINY, **(overrides or {})})
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    hf = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("norm.weight") or name.endswith("router.scale"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            elif name.endswith("per_expert_scale"):
                p.copy_(0.5 + torch.rand_like(p))
            elif name.endswith("router.proj.weight"):
                p.normal_(
                    0.0, 1.0
                )  # spread routing: near-ties at the top-k boundary are unlikely
            else:
                p.normal_(0.0, 0.15)
        for layer in hf.model.layers:
            layer.layer_scalar.copy_(0.5 + torch.rand(1))
    return hf


def _write_checkpoint(hf, path):
    """Hub layout (``model.language_model.`` prefix, fused ``experts.gate_up_proj``, no ``v_proj`` on K = V layers)."""
    sd = {}
    for k, v in hf.state_dict().items():
        if k.startswith("lm_head."):
            continue
        assert k.startswith("model."), k
        sd[PREFIX + k[len("model.") :]] = v.detach().clone().contiguous()
    assert any(k.endswith("experts.gate_up_proj") for k in sd)
    os.makedirs(path, exist_ok=True)
    safetensors_torch.save_file(sd, os.path.join(path, "model.safetensors"))
    return path


def _raw_config(overrides=None):
    return {
        "model_type": "gemma4_text",
        "torch_dtype": "float32",
        **TINY,
        **(overrides or {}),
    }


def _our_model(ckpt, overrides=None):
    from gemma4_neuron.model import Gemma4ForCausalLM

    model = Gemma4ForCausalLM.from_configs(_raw_config(overrides), None)
    model.load_weights(ckpt, torch.device("cpu"), None)
    return model.eval()


# ---------------------------------------------------------------------------------------------------------------
# Runner emulation: KV cache from get_kv_spec, attention metadata per spec layer
# ---------------------------------------------------------------------------------------------------------------

N_BLOCKS = 24
POISON = 50.0


def _bind_cache(model):
    caches = {}
    for spec in model.get_kv_spec().layers:
        planes = torch.full(
            (2, N_BLOCKS, spec.num_kv_heads, BLOCK, spec.head_size),
            POISON,
            dtype=spec.dtype,
        )
        caches[spec.name] = [planes[0], planes[1]]
    model.bind_kv_cache(caches)
    return caches


def _table(n_tokens):
    n = -(-n_tokens // BLOCK)
    return torch.arange(1, n + 1, dtype=torch.int32)


def _meta(model, positions, n_ctx, decode):
    tokens = positions.shape[0]
    table = _table(n_ctx)
    slots = (table[positions // BLOCK].long() * BLOCK + positions % BLOCK).to(
        torch.int64
    )
    out = {}
    for spec in model.get_kv_spec().layers:
        m = dict(
            max_query_len=1 if decode else tokens,
            decode_token_threshold=1,
            slot_mapping=slots,
            block_size=BLOCK,
            cached_seq_len=torch.tensor([[int(positions[0])]], dtype=torch.int32),
            kv_segment_size=0 if decode or int(positions[0]) == 0 else 64,
        )
        if decode and spec.sliding_window_size is not None:
            frame = spec.sliding_window_size // BLOCK + 1
            pos = int(positions[-1])
            start = max(0, pos // BLOCK - frame + 1)
            t = torch.full((frame,), -1, dtype=torch.int32)
            seg = table[start : start + frame]
            t[: seg.shape[0]] = seg
            m["block_table_tensor"] = t[None]
            m["swa_kv_pos_offset"] = torch.tensor([start * BLOCK], dtype=torch.int32)
        else:
            width = -(-n_ctx // BLOCK) + 1
            t = torch.full((width,), -1, dtype=torch.int32)
            t[: table.shape[0]] = table
            m["block_table_tensor"] = t[None]
        m["max_blocks_per_seq"] = m["block_table_tensor"].shape[1]
        out[spec.name] = m
    return out


def _step(model, ids, positions, n_ctx, decode):
    meta = _meta(model, positions, n_ctx, decode)
    return model(
        ids,
        positions,
        attn_metadata=meta,
        sampling_positions=torch.arange(ids.shape[0]),
    ).float()


def _prefill(model, ids):
    _bind_cache(model)
    pos = torch.arange(ids.shape[0], dtype=torch.int32)
    return _step(model, ids, pos, ids.shape[0], decode=False)


def _chunked(model, ids, split):
    _bind_cache(model)
    n = ids.shape[0]
    _step(model, ids[:split], torch.arange(split, dtype=torch.int32), n, decode=False)
    pos = torch.arange(split, n, dtype=torch.int32)
    return _step(model, ids[split:], pos, n, decode=False)


def _decode(model, ids):
    _bind_cache(model)
    n = ids.shape[0]
    _step(model, ids[:-1], torch.arange(n - 1, dtype=torch.int32), n, decode=False)
    pos = torch.tensor([n - 1], dtype=torch.int32)
    return _step(model, ids[-1:], pos, n, decode=True)[0]


# ---------------------------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    hf = _hf_model()
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(input_ids=ids[None]).logits[0].float()
    ckpt = _write_checkpoint(hf, str(tmp_path_factory.mktemp("moe")))
    return dict(hf=hf, ids=ids, ref=ref, ckpt=ckpt)


TOL = dict(rtol=1e-4, atol=1e-4)


def _mismatch(got, ref):
    return (got - ref).abs().max().item()


def test_hf_reference_is_moe(case):
    hf = case["hf"]
    for layer in hf.model.layers:
        assert layer.enable_moe_block
        assert layer.experts.gate_up_proj.shape == (E, 2 * MOE_I, TINY["hidden_size"])
    glob = hf.model.layers[1].self_attn
    assert glob.v_proj is None  # K = V on the global layers
    assert case["ref"].std() > 0.5


def test_prefill_logits_match_hf(case):
    got = _prefill(_our_model(case["ckpt"]), case["ids"])
    torch.testing.assert_close(got, case["ref"], **TOL)


def test_chunked_prefill_matches_hf(case):
    got = _chunked(_our_model(case["ckpt"]), case["ids"], 16)
    torch.testing.assert_close(got, case["ref"][16:], **TOL)


def test_decode_step_matches_hf(case):
    assert SEQ - 1 > WINDOW + BLOCK  # the sliding frame is trimmed (offset > 0)
    got = _decode(_our_model(case["ckpt"]), case["ids"])
    torch.testing.assert_close(got, case["ref"][-1], **TOL)


def test_router_matches_hf(case):
    """Affinities (dense [T, E], zero off the top-k) and the selected experts equal transformers' router."""
    hf_layer = case["hf"].model.layers[2]
    model = _our_model(case["ckpt"])
    moe = model.model.layers[2].moe
    x = torch.randn(
        SEQ, TINY["hidden_size"], generator=torch.Generator().manual_seed(3)
    )
    with torch.no_grad():
        _, w_hf, idx_hf = hf_layer.router(x)
    aff, idx = moe.route(x)
    dense_hf = torch.zeros(SEQ, E).scatter(1, idx_hf, w_hf)
    torch.testing.assert_close(aff, dense_hf, rtol=1e-5, atol=1e-6)
    assert torch.equal(idx.sort(-1).values.long(), idx_hf.sort(-1).values)
    assert ((aff != 0).sum(-1) == TOP_K).all()
    # per_expert_scale is applied after the renormalization: the row sums are not 1.
    assert (aff.sum(-1) - 1).abs().max() > 1e-2


def test_expert_weights_layout_tp4():
    """Fused checkpoint gate_up [E, 2I, H] / down [E, H, I] -> per-rank [E, H_p, 2, I_p] / [E, I_p, H_p] at the
    26B-A4B TP4 sizes (H 2816 -> 3072, I 704 -> 176 per rank): the 4 ranks' slices rebuild the checkpoint exactly and
    the padding is zero."""
    from gemma4_neuron.moe import _down_loader, _gate_up_loader
    from gemma4_neuron.torch_ops import moe_padded_sizes

    e, h, inter, tp = 4, 2816, 704, 4
    h_p, i_p = moe_padded_sizes(h, inter // tp, 512)
    assert (h_p, i_p) == (3072, 176)
    g = torch.Generator().manual_seed(0)
    gate_up = torch.randn(e, 2 * inter, h, generator=g)
    down = torch.randn(e, h, inter, generator=g)
    gu_l, dn_l = _gate_up_loader(inter, tp, h_p, i_p), _down_loader(inter, tp, h_p, i_p)
    gu = [gu_l.load([gate_up], r) for r in range(tp)]
    dn = [dn_l.load([down], r) for r in range(tp)]
    assert gu[0].shape == (e, h_p, 2, i_p) and dn[0].shape == (e, i_p, h_p)
    gate = torch.cat([t[:, :h, 0, :] for t in gu], dim=-1).transpose(1, 2)
    up = torch.cat([t[:, :h, 1, :] for t in gu], dim=-1).transpose(1, 2)
    assert torch.equal(torch.cat([gate, up], dim=1), gate_up)
    assert torch.equal(
        torch.cat([t[:, :, :h] for t in dn], dim=1).transpose(1, 2), down
    )
    assert all(t[:, h:].abs().sum() == 0 for t in gu)
    assert all(t[:, :, h:].abs().sum() == 0 for t in dn)
    # TP 8: I per rank 88 is padded to 128 (kernel minimum); the padded columns are zero.
    h_p8, i_p8 = moe_padded_sizes(h, inter // 8, 512)
    assert i_p8 == 128
    t8 = _gate_up_loader(inter, 8, h_p8, i_p8).load([gate_up], 3)
    assert t8[..., 88:].abs().sum() == 0


def test_moe_layer_matches_hf(case):
    """One MoE decoder layer's MLP part (dense + experts + the three extra norms) on a random residual."""
    hf_layer = case["hf"].model.layers[0]
    layer = _our_model(case["ckpt"]).model.layers[0]
    x = torch.randn(
        SEQ, TINY["hidden_size"], generator=torch.Generator().manual_seed(5)
    )
    with torch.no_grad():
        m = hf_layer.mlp(hf_layer.pre_feedforward_layernorm(x))
        h1 = hf_layer.post_feedforward_layernorm_1(m)
        _, w, idx = hf_layer.router(x)
        h2 = hf_layer.post_feedforward_layernorm_2(
            hf_layer.experts(hf_layer.pre_feedforward_layernorm_2(x), idx, w)
        )
        want = x + hf_layer.post_feedforward_layernorm(h1 + h2)
        got = x + layer.post_feedforward_layernorm(
            layer._dense_and_experts(x, is_prefill=True)
        )
    torch.testing.assert_close(got, want, **TOL)


def test_prefill_padding_mask():
    """Runner layout: real positions strictly increase, then bucket padding repeats the last real position."""
    from gemma4_neuron.torch_ops import prefill_padding_mask

    pos = torch.tensor([7, 8, 9, 10, 10, 10, 10, 10], dtype=torch.int32)
    assert prefill_padding_mask(pos).tolist() == [True] * 4 + [False] * 4
    assert prefill_padding_mask(torch.arange(5)).all()  # no padding
    assert prefill_padding_mask(torch.tensor([0, 0, 0])).tolist() == [
        True,
        False,
        False,
    ]


def test_bucket_padding_rows_take_no_expert(case, monkeypatch):
    """Task 048 regression. A 20-token prompt in a padded prefill bucket (token 0 at the last real position, as
    neuron_model_runner pads): on the moe_cte path the padding rows must reach the kernel with zero affinities, so they
    take no expert block. Routed like real rows they filled hundreds of blocks next to the real tokens' blocks, and on
    trn2 the real rows' expert output then changed from run to run (greedy " A A A ..." on prompt 0). The real rows'
    logits must not move. The kernel is stood in for by the torch experts (CPU)."""
    import gemma4_neuron.moe as moe_mod

    seen = []

    def fake_cte(self, x, affinities):
        seen.append(affinities.detach().clone())
        return moe_mod.geglu_experts_torch(
            x, self.gate_up_proj_weight, self.down_proj_weight, affinities
        )

    monkeypatch.setattr(moe_mod.Gemma4MoE, "prefill_path", lambda self, x: "cte")
    monkeypatch.setattr(moe_mod.Gemma4MoE, "_experts_cte", fake_cte)
    ids, n_real, n_pad = case["ids"], 20, 12
    model = _our_model(case["ckpt"])
    _bind_cache(model)
    padded = torch.cat([ids[:n_real], torch.zeros(n_pad, dtype=ids.dtype)])
    pos = torch.cat(
        [
            torch.arange(n_real, dtype=torch.int32),
            torch.full((n_pad,), n_real - 1, dtype=torch.int32),
        ]
    )
    meta = _meta(model, pos, n_real, decode=False)
    for m in meta.values():
        m["slot_mapping"] = torch.cat(
            [m["slot_mapping"][:n_real], torch.full((n_pad,), -1, dtype=torch.int64)]
        )
    got = model(
        padded, pos, attn_metadata=meta, sampling_positions=torch.arange(n_real)
    ).float()
    assert len(seen) == len(LAYER_TYPES)
    for aff in seen:
        assert ((aff[:n_real] != 0).sum(-1) == TOP_K).all()
        assert (aff[n_real:] == 0).all()
    torch.testing.assert_close(got, case["ref"][:n_real], **TOL)


# ---------------------------------------------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------------------------------------------


def _assert_far(model, case):
    ids, ref = case["ids"], case["ref"]
    pre = _mismatch(_prefill(model, ids), ref)
    dec = _mismatch(_decode(model, ids), ref[-1])
    assert pre > 1e-2 and dec > 1e-2, (pre, dec)
    return pre, dec


def test_negative_no_per_expert_scale(case):
    model = _our_model(case["ckpt"])
    with torch.no_grad():
        for layer in model.model.layers:
            layer.moe.per_expert_scale.fill_(1.0)
    _assert_far(model, case)


def test_negative_router_on_normed_input(case, monkeypatch):
    """The router must read the raw residual, not pre_feedforward_layernorm(residual)."""
    import gemma4_neuron.moe as moe_mod

    real = moe_mod.Gemma4MoE.forward

    def normed(self, residual, expert_input, is_prefill, positions=None):
        return real(self, expert_input, expert_input, is_prefill, positions)

    monkeypatch.setattr(moe_mod.Gemma4MoE, "forward", normed)
    _assert_far(_our_model(case["ckpt"]), case)


def test_negative_no_post_ffn_2(case):
    model = _our_model(case["ckpt"])
    for layer in model.model.layers:
        layer.post_feedforward_layernorm_2 = torch.nn.Identity()
    _assert_far(model, case)


def test_negative_single_post_ffn_norm(case, monkeypatch):
    """post_ffn_1(dense + experts) (one norm over the sum) instead of post_ffn_1(dense) + post_ffn_2(experts)."""
    import gemma4_neuron.model as model_mod

    def wrong(self, residual, is_prefill, positions=None):
        dense = self.mlp(
            residual,
            is_prefill=is_prefill,
            norm_weight=self.pre_feedforward_layernorm.weight,
            norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
            collectives=False,
        )
        experts = self.moe(
            residual, self.pre_feedforward_layernorm_2(residual), is_prefill
        )
        return self.post_feedforward_layernorm_1(dense + experts)

    monkeypatch.setattr(model_mod.Gemma4DecoderLayer, "_dense_and_experts", wrong)
    _assert_far(_our_model(case["ckpt"]), case)


def test_negative_silu_experts(case, monkeypatch):
    import gemma4_neuron.torch_ops as ops

    monkeypatch.setattr(
        ops, "expert_activation", lambda g: torch.nn.functional.silu(g.float())
    )
    _assert_far(_our_model(case["ckpt"]), case)


def test_negative_experts_off(case):
    """Dense MLP only (the 31B wiring on an MoE checkpoint): far off."""
    model = _our_model(case["ckpt"])
    with torch.no_grad():
        for layer in model.model.layers:
            layer.moe.down_proj_weight.zero_()
    _assert_far(model, case)


# ---------------------------------------------------------------------------------------------------------------
# NKI MoE kernels inside the model (simulator only)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
@pytest.mark.parametrize("lnc", [1, 2])
def test_moe_kernels_in_model(case, monkeypatch, lnc):
    """bf16 model: prefill experts through the vendored GELU-tanh moe_cte (LNC 2; LNC 1 takes torch) and decode
    experts through NF.moe_tkg (selective at 1 token), in the simulator. Same answer as the torch expert path of the
    same model within bf16 noise, and close to HF fp32. H 64 is padded to 512 and I 32 to 128 for the kernels."""
    import gemma4_neuron.moe as moe_mod

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", str(lnc))
    calls = []
    for name in ("_experts_cte", "_experts_tkg"):
        real = getattr(moe_mod.Gemma4MoE, name)

        def spy(self, *a, _real=real, _name=name, **kw):
            calls.append((_name, a[0].shape[0]))
            return _real(self, *a, **kw)

        monkeypatch.setattr(moe_mod.Gemma4MoE, name, spy)
    bf16 = {"torch_dtype": "bfloat16"}
    ids, ref = case["ids"], case["ref"]

    def run(prefill, decode):
        monkeypatch.setattr(moe_mod, "MOE_PREFILL", prefill)
        monkeypatch.setattr(moe_mod, "MOE_DECODE", decode)
        model = _our_model(case["ckpt"], bf16)
        assert model.model.layers[0].moe.gate_up_proj_weight.shape == (E, 512, 2, 128)
        return _prefill(model, ids[:-1]), _decode(model, ids)

    torch_pre, torch_dec = run("torch", "torch")
    assert not calls
    pre, dec = run("auto", "auto")
    kinds = {k for k, _ in calls}
    assert "_experts_tkg" in kinds
    assert ("_experts_cte" in kinds) == (lnc == 2)
    assert torch.isfinite(pre).all() and torch.isfinite(dec).all()
    # bf16 through 4 layers: the kernels round differently from torch (logit std ~1.3). Bound them by the torch bf16
    # path's own distance from HF fp32. The prefill kernel sums the experts in float32 (GEMMA4_MOE_CTE_ACC), so it can be
    # closer to HF fp32 than the torch bf16 path is; kernel and torch then differ by up to both errors.
    for got, base, want in ((pre, torch_pre, ref[:-1]), (dec, torch_dec, ref[-1])):
        bf16_err = _mismatch(base, want)
        assert _mismatch(got, base) < 2 * max(bf16_err, 0.1), (
            _mismatch(got, base),
            bf16_err,
        )
        assert _mismatch(got, want) < 1.5 * bf16_err + 0.1


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
def test_moe_prefill_all_expert_tkg_fallback(case, monkeypatch):
    """GEMMA4_MOE_PREFILL=tkg: every expert on every prefill token through NF.moe_tkg (all-expert mode tiles any T)."""
    import gemma4_neuron.moe as moe_mod

    calls = []
    real = moe_mod.Gemma4MoE._experts_tkg

    def spy(self, x, aff, idx, use_all):
        calls.append((x.shape[0], use_all))
        return real(self, x, aff, idx, use_all)

    monkeypatch.setattr(moe_mod.Gemma4MoE, "_experts_tkg", spy)
    monkeypatch.setattr(moe_mod, "MOE_PREFILL", "torch")
    bf16 = {"torch_dtype": "bfloat16"}
    ids, ref = case["ids"], case["ref"]
    base = _prefill(_our_model(case["ckpt"], bf16), ids)
    monkeypatch.setattr(moe_mod, "MOE_PREFILL", "tkg")
    got = _prefill(_our_model(case["ckpt"], bf16), ids)
    assert calls and all(use_all and t == SEQ for t, use_all in calls)
    bf16_err = _mismatch(base, ref)
    assert _mismatch(got, base) < max(bf16_err, 0.1)


def test_packed_prefill_padding_and_segments(case, monkeypatch):
    """Packed prefill on the MoE model: two prompts and padding in one step. Each prompt gets its own HF logits, and on
    the moe_cte path exactly the rows after packed_real_tokens get zero affinities (positions restart per prompt, so
    the repeated-position mask cannot find the padding there)."""
    import gemma4_neuron.moe as moe_mod

    seen = []

    def fake_cte(self, x, affinities):
        seen.append(affinities.detach().clone())
        return moe_mod.geglu_experts_torch(
            x, self.gate_up_proj_weight, self.down_proj_weight, affinities
        )

    monkeypatch.setattr(moe_mod.Gemma4MoE, "prefill_path", lambda self, x: "cte")
    monkeypatch.setattr(moe_mod.Gemma4MoE, "_experts_cte", fake_cte)
    hf, ids = case["hf"], case["ids"]
    a, b, n_pad = ids[:17], ids[17:], 7
    with torch.no_grad():
        ref_b = hf(input_ids=b[None]).logits[0].float()
    model = _our_model(case["ckpt"])
    _bind_cache(model)
    lens = [a.shape[0], b.shape[0]]
    real = sum(lens)
    nb_a = -(-lens[0] // BLOCK)
    qa, qb = torch.arange(lens[0]), torch.arange(lens[1])
    slots = torch.cat(
        [
            (1 + qa // BLOCK) * BLOCK + qa % BLOCK,
            (1 + nb_a + qb // BLOCK) * BLOCK + qb % BLOCK,
            torch.zeros(n_pad, dtype=torch.int64),
        ]
    ).to(torch.int64)
    tok = torch.cat([a, b, torch.zeros(n_pad, dtype=ids.dtype)])
    pos = torch.cat([qa, qb, torch.zeros(n_pad, dtype=torch.int64)]).to(torch.int32)
    lo, hi = segment_bounds(lens, real + n_pad)
    meta = {
        spec.name: dict(
            max_query_len=max(lens),
            decode_token_threshold=1,
            slot_mapping=slots,
            block_size=BLOCK,
            cached_seq_len=torch.zeros((1, 1), dtype=torch.int32),
            kv_segment_size=0,
            block_table_tensor=torch.full((1, 2), -1, dtype=torch.int32),
            max_blocks_per_seq=2,
            packed_bound_min=torch.from_numpy(lo),
            packed_bound_max=torch.from_numpy(hi),
            packed_real_tokens=torch.tensor([real], dtype=torch.int64),
        )
        for spec in model.get_kv_spec().layers
    }
    got = model(
        tok, pos, attn_metadata=meta, sampling_positions=torch.arange(real)
    ).float()
    assert len(seen) == len(LAYER_TYPES)
    for aff in seen:
        assert ((aff[:real] != 0).sum(-1) == TOP_K).all()
        assert (aff[real:] == 0).all()
    torch.testing.assert_close(got[: lens[0]], case["ref"][: lens[0]], **TOL)
    torch.testing.assert_close(got[lens[0] :], ref_b, **TOL)


def segment_bounds(lens, total):
    """Per-token [start, end) of its prompt as the packed runner builds them; the tail after sum(lens) is padding."""
    import numpy as np

    sizes = np.asarray(
        list(lens) + ([total - sum(lens)] if total > sum(lens) else []), dtype=np.int64
    )
    ends = np.cumsum(sizes)
    return np.repeat(ends - sizes, sizes).astype(np.int32), np.repeat(
        ends, sizes
    ).astype(np.int32)
