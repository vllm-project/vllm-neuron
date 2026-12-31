# SPDX-License-Identifier: Apache-2.0
"""Module tests of Kimi-K3: each component against its reference, in FP32 on CPU.

* KDA math: ``kda_chunk_scan`` / ``kda_recurrent_step`` against fla's own torch
  reference ``naive_recurrent_kda`` (needs fla-core).
* KDA layer with the paged state snapshots, against HF ``KimiDeltaAttention``
  over the whole sequence: one prefill, prefills split at positions that are
  not chunk or block aligned (each chunk reads the snapshot of its predecessor
  token), and decode steps.
* MLA layer (paged latent cache, output gate) against HF ``KimiMLAAttention``.
* Latent MoE (router, MXFP4-free experts, latent norm, shared experts) against
  HF ``KimiSparseMoeBlock``; AttnRes against HF ``_apply_attn_res``.
* DSA indexer selection against ``reference_index_selection`` (upstream SGLang
  semantics) and the dense equivalence when the context fits in the top-k.
* Head padding (TP degrees that do not divide the heads, such as 96 heads at
  TP 128): KDA, MLA and MLA with the DSA indexer, loaded through their own
  weight loaders, against the unpadded TP; every padded head's ``o_proj`` input
  is exactly 0.

The HF modules come from ``$KIMI_K3_HF_DIR`` (see ``kimi_test_utils``). Run::

    VLLM_NEURON_CPU_MODE=1 KIMI_K3_HF_DIR=/path/to/Kimi-K3 \\
        pytest contrib/models/kimi_k3/test/module -v
"""

import pytest
import torch

from vllm_neuron import envs

import kimi_test_utils as U
from _local_src import src_module

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

BS = U.BLOCK_SIZE
NUM_BLOCKS = 16
TABLE = [5, 2, 9, 11, 3, 7, 4, 8]  # physical blocks of the request (block 0: null)


@pytest.fixture(scope="module", autouse=True)
def _dist():
    U.init_single_rank()
    U.set_mock_vllm_config()
    yield
    U.reset_process_state()


def _config(k31=False, **overrides):
    text = U.tiny_text_config(k31=k31, mxfp4=False, **overrides)
    cfg = src_module("config").KimiK3Config.from_configs(U.vllm_hf_config(text))
    cfg.torch_dtype = torch.float32
    return text, cfg


def _copy_from(ours: torch.nn.Module, theirs_state: dict) -> None:
    for name, p in ours.named_parameters():
        src = theirs_state[name]
        p.data = src.detach().clone().float().reshape(p.shape)


def _meta(names, positions, slots, table_rows, max_query_len):
    meta = {
        "block_table_tensor": torch.tensor(table_rows, dtype=torch.int32),
        "slot_mapping": torch.tensor(slots, dtype=torch.int64),
        "max_query_len": max_query_len,
        "block_size": BS,
        "max_blocks_per_seq": len(table_rows[0]),
        "decode_token_threshold": 1,
    }
    return {n: meta for n in names}, torch.tensor(positions, dtype=torch.int64)


def _slot(p):
    return TABLE[p // BS] * BS + p % BS


def _run_steps(module, names, x, steps):
    """Run ``module`` over ``x`` ``[T, H]`` in runner-shaped steps; return ``[T, H]``.

    ``steps``: list of ``("prefill", start, end, bucket)`` or ``("decode", p)``.
    """
    out = torch.zeros_like(x)
    for step in steps:
        if step[0] == "prefill":
            _, s, e, bucket = step
            pad = bucket - (e - s)
            xs = torch.cat([x[s:e], torch.zeros(pad, x.shape[1])])
            meta, pos = _meta(
                names, list(range(s, e)) + [e - 1] * pad,
                [_slot(p) for p in range(s, e)] + [-1] * pad, [TABLE], bucket,
            )
            out[s:e] = module(xs, pos, meta)[: e - s]
        else:
            p = step[1]
            meta, pos = _meta(names, [p, 0], [_slot(p), -1], [TABLE, [0] * len(TABLE)], 1)
            out[p] = module(torch.stack([x[p], torch.zeros(x.shape[1])]), pos, meta)[0]
    return out


# =============================================================================
# KDA
# =============================================================================


def test_kda_chunk_scan_matches_fla_naive():
    from fla.ops.kda.naive import naive_recurrent_kda

    kda = src_module("kda")
    gen = torch.Generator().manual_seed(0)
    n, h, d = 64, 3, 32
    q = kda.l2norm(torch.randn(n, h, d, generator=gen)) * d**-0.5
    k = kda.l2norm(torch.randn(n, h, d, generator=gen))
    v = torch.randn(n, h, d, generator=gen)
    g = -5.0 * torch.sigmoid(torch.randn(n, h, d, generator=gen))
    beta = torch.sigmoid(torch.randn(n, h, generator=gen))
    s0 = torch.randn(h, d, d, generator=gen) * 0.1
    ref_o, ref_s = naive_recurrent_kda(
        q[None], k[None], v[None], g[None], beta[None], scale=1.0,
        initial_state=s0[None], output_final_state=True,
    )
    o, states = kda.kda_chunk_scan(q, k, v, g, beta, s0, 16)
    torch.testing.assert_close(o, ref_o[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(states[-1], ref_s[0], rtol=1e-4, atol=1e-4)
    # The per-token step gives the same outputs and state.
    state, outs = s0[None], []
    for t in range(n):
        ot, state = kda.kda_recurrent_step(q[t : t + 1], k[t : t + 1], v[t : t + 1], g[t : t + 1], beta[t : t + 1], state)
        outs.append(ot[0])
    torch.testing.assert_close(torch.stack(outs), ref_o[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state[0], ref_s[0], rtol=1e-4, atol=1e-4)


KDA_STEPS = {
    "one-prefill": [("prefill", 0, 70, 128)],
    # Starts at 23 (mid chunk, mid block) and 50 (mid chunk): snapshot reads of 22 and 49.
    "split-prefill": [("prefill", 0, 23, 32), ("prefill", 23, 50, 32), ("prefill", 50, 70, 32)],
    "prefill-decode": [("prefill", 0, 61, 64)] + [("decode", p) for p in range(61, 70)],
    # Prefix-cache style: a prefill that starts on a block boundary.
    "block-aligned": [("prefill", 0, 64, 64), ("prefill", 64, 70, 16)],
}


@pytest.mark.parametrize("steps", list(KDA_STEPS), ids=list(KDA_STEPS))
def test_kda_layer_vs_hf(steps):
    _, modeling = U.load_hf_modules()
    text, cfg = _config()
    layer = 1  # a KDA layer
    hf_cfg = U.hf_text_config(text)
    torch.manual_seed(0)
    ref = modeling.KimiDeltaAttention(hf_cfg, layer).float().eval()
    state = U.random_hf_state(text)
    prefix = f"model.layers.{layer}.self_attn."
    ref.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})

    ours = src_module("kda").KimiDeltaAttention(cfg, layer, *_tp())
    _copy_from(ours, {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    head = ours.cache_head_size(BS)
    ours.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, head, dtype=torch.bfloat16)

    x = torch.randn(70, cfg.hidden_size, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        want = ref(x[None])[0]
        got = _run_steps(ours, [ours.layer_name], x, KDA_STEPS[steps])
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)


def _tp():
    from vllm.distributed.parallel_state import get_tp_group

    g = get_tp_group()
    return g, g.world_size, g.rank_in_group


# =============================================================================
# MLA, MoE, AttnRes
# =============================================================================


@pytest.mark.parametrize("steps", ["one-prefill", "split-prefill", "prefill-decode"])
def test_mla_layer_vs_hf(steps):
    _, modeling = U.load_hf_modules()
    text, cfg = _config()
    layer = 3  # an MLA layer
    hf_cfg = U.hf_text_config(text)
    ref = modeling.KimiMLAAttention(hf_cfg, layer).float().eval()
    state = U.random_hf_state(text)
    prefix = f"model.layers.{layer}.self_attn."
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    ref.load_state_dict(sub)
    ours = src_module("mla").KimiMLAAttention(cfg, layer, *_tp())
    _copy_from(ours, sub)
    ours.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, cfg.mla_cache_dim)

    t = 70
    x = torch.randn(t, cfg.hidden_size, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        want = ref(x[None], attention_mask=U._causal_mask(input_embeds=x[None]))[0]
        got = _run_steps(ours, [ours.layer_name], x, KDA_STEPS[steps])
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)


def test_moe_block_vs_hf():
    _, modeling = U.load_hf_modules()
    text, cfg = _config()
    layer = 2
    hf_cfg = U.hf_text_config(text)
    ref = modeling.KimiSparseMoeBlock(hf_cfg).float().eval()
    state = U.random_hf_state(text)
    prefix = f"model.layers.{layer}.block_sparse_moe."
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    ref.load_state_dict(sub)
    ours = src_module("moe").KimiSparseMoeBlock(cfg, layer, *_tp())
    e = cfg.num_experts
    fused = dict(sub)
    fused["experts_w13"] = torch.stack(
        [torch.cat([sub[f"experts.{i}.w1.weight"], sub[f"experts.{i}.w3.weight"]]) for i in range(e)]
    )
    fused["experts_w2"] = torch.stack([sub[f"experts.{i}.w2.weight"] for i in range(e)])
    _copy_from(ours, fused)
    x = torch.randn(40, cfg.hidden_size, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        want = ref(x[None])[0]
        got = ours(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_attn_res_vs_hf():
    _, modeling = U.load_hf_modules()
    layers = src_module("layers")
    gen = torch.Generator().manual_seed(6)
    h = 64
    norm = layers.KimiRMSNorm(h, 1e-5, torch.float32)
    norm.weight.data = 1 + 0.1 * torch.randn(h, generator=gen)
    proj = layers.Weight((1, h), torch.float32)
    proj.weight.data = torch.randn(1, h, generator=gen)
    blocks = [torch.randn(10, h, generator=gen) for _ in range(3)]
    prefix = torch.randn(10, h, generator=gen)
    hf_norm = modeling.KimiRMSNorm(h, eps=1e-5)
    hf_norm.weight.data = norm.weight.data.clone()
    hf_proj = torch.nn.Linear(h, 1, bias=False)
    hf_proj.weight.data = proj.weight.data.clone()
    want = modeling._apply_attn_res(prefix, torch.stack(blocks, 1), hf_proj, hf_norm)
    torch.testing.assert_close(layers.apply_attn_res(prefix, blocks, proj, norm), want)


# =============================================================================
# DSA indexer
# =============================================================================


@pytest.mark.parametrize("topk", [16, 256])
def test_indexer_selection_vs_reference(topk):
    """Selected keys equal the reference except at numerical near-ties; dense when S <= topk."""
    text, cfg = _config(k31=True)
    cfg.index_topk = topk
    layer = 3
    state = U.add_indexer_weights(text, U.random_hf_state(text))
    prefix = f"model.layers.{layer}.self_attn."
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    ours = src_module("mla").KimiMLAAttention(cfg, layer, *_tp())
    _copy_from(ours, sub)
    ours.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, cfg.mla_cache_dim)
    ours.indexer.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, cfg.index_head_dim)

    t = 70
    x = torch.randn(t, cfg.hidden_size, generator=torch.Generator().manual_seed(7))
    meta, pos = _meta([ours.layer_name], list(range(t)), [_slot(p) for p in range(t)], [TABLE], t)
    m = meta[ours.layer_name]
    with torch.no_grad():
        q_lora = ours.q_a_layernorm(ours.q_a_proj(x))
        s = len(TABLE) * BS
        allowed = (torch.arange(s)[None, None] <= pos.view(1, t, 1))
        sel = ours._index_mask(x, q_lora, m, m["block_table_tensor"][:1], allowed, 1, t)[0] & allowed[0]
        w = {
            "n_heads": cfg.index_n_heads, "head_dim": cfg.index_head_dim,
            "wq_b": sub["indexer.wq_b.weight"], "wk": sub["indexer.wk.weight"],
            "k_norm_w": sub["indexer.k_norm.weight"], "k_norm_b": sub["indexer.k_norm.bias"],
            "weights_proj": sub["indexer.weights_proj.weight"],
        }
        ref, logits = U.reference_index_selection(
            x, q_lora, w, topk, cfg.rms_norm_eps, return_logits=True
        )
    got = sel[:, :t]
    assert not sel[:, t:].any(), "selected a key beyond the context"
    if s <= topk:
        assert torch.equal(got, torch.tril(torch.ones(t, t, dtype=torch.bool)))
    # A difference is allowed only between keys whose reference scores tie with the
    # k-th score to fp32 rounding (the two sides sum the per-head terms in another order).
    for row in torch.nonzero((got != ref).any(-1)).flatten().tolist():
        kth = torch.topk(logits[row, : row + 1], min(topk, row + 1)).values[-1]
        keys = torch.nonzero(got[row] != ref[row]).flatten()
        gap = (logits[row, keys] - kth).abs().max()
        assert gap <= 1e-5 * logits[row, : row + 1].abs().max(), (row, keys.tolist(), float(gap))


# =============================================================================
# Head padding: TP degrees that do not divide the attention heads
# =============================================================================


class _PartialSum:
    """TP group stand-in: ``all_reduce`` is the identity, so a rank returns its partial sum."""

    def all_reduce(self, x):
        return x


def _padding_config(kind, nh):
    k31 = kind == "mla-dsa"
    base = U.tiny_text_config(k31=k31, mxfp4=False)
    lac = dict(base["linear_attn_config"], num_heads=nh)
    overrides = {"num_attention_heads": nh, "num_key_value_heads": nh, "linear_attn_config": lac}
    text, cfg = _config(k31=k31, **overrides)
    if k31:
        cfg.index_topk = 16  # the DSA top-k runs for every context longer than 16
    return text, cfg


def _rank_modules(kind, cfg, layer, world, path):
    """The layer of every rank of TP ``world``, loaded with its own weight loaders."""
    from safetensors import safe_open

    from vllm_neuron.utils.weight_loader import get_weight_loader

    cls = src_module("kda").KimiDeltaAttention if kind == "kda" else src_module("mla").KimiMLAAttention
    mods = []
    with safe_open(path, framework="pt") as f:
        for r in range(world):
            m = cls(cfg, layer, _PartialSum(), world, r)
            for name, p in m.named_parameters():
                p.data = get_weight_loader(p).load([f.get_slice(name)], r).to(p.dtype).reshape(p.shape)
            if kind == "kda":
                m.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, m.cache_head_size(BS), dtype=torch.bfloat16)
            else:
                m.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, cfg.mla_cache_dim)
                if m.indexer is not None:
                    m.indexer.k_cache = torch.zeros(NUM_BLOCKS, 1, BS, cfg.index_head_dim)
            mods.append(m)
    return mods


def _run_tp(mods, x, steps):
    """Sum of the rank outputs (rank order) and each rank's ``o_proj`` inputs."""
    total, o_in = None, []
    for m in mods:
        seen = []
        hook = m.o_proj.register_forward_pre_hook(lambda _m, args, seen=seen: seen.append(args[0].clone()))
        with torch.no_grad():
            out = _run_steps(m, [m.layer_name], x, KDA_STEPS[steps])
        hook.remove()
        total = out if total is None else total + out
        o_in.append(torch.cat(seen))
    return total, o_in


# kind -> layer index; case -> (heads, unpadded TP, padded TP).
PAD_LAYERS = {"kda": 1, "mla": 3, "mla-dsa": 3}
PAD_CASES = {
    # The TP 128 shape of the release (96 heads: ranks 96..127 hold only zero heads):
    # 4 heads at TP 3 = 2 heads per rank, rank 2 all zero; equal bit for bit to TP 2.
    "whole-rank": (4, 2, 3),
    # A rank with real and zero heads: 8 heads at TP 3 = 3 heads per rank, rank 2
    # holds heads 6, 7 and one zero head.
    "mixed-rank": (8, 1, 3),
}


@pytest.mark.parametrize("steps", ["split-prefill", "prefill-decode"])
@pytest.mark.parametrize("case", list(PAD_CASES))
@pytest.mark.parametrize("kind", list(PAD_LAYERS))
def test_padded_heads_equal_unpadded(kind, case, steps, tmp_path):
    """Zero-padded heads: ``o_proj`` input of every padded head is exactly 0, and the
    summed output equals the unpadded TP (bit for bit when the padding fills whole ranks)."""
    from safetensors.torch import save_file

    nh, tp_ref, tp_pad = PAD_CASES[case]
    text, cfg = _padding_config(kind, nh)
    layer = PAD_LAYERS[kind]
    state = U.random_hf_state(text)
    if kind == "mla-dsa":
        state = U.add_indexer_weights(text, state)
    prefix = f"model.layers.{layer}.self_attn."
    sub = {k[len(prefix):]: v.float().contiguous() for k, v in state.items() if k.startswith(prefix)}
    path = str(tmp_path / "layer.safetensors")
    save_file(sub, path)

    x = torch.randn(70, cfg.hidden_size, generator=torch.Generator().manual_seed(5))
    ref_mods = _rank_modules(kind, cfg, layer, tp_ref, path)
    pad_mods = _rank_modules(kind, cfg, layer, tp_pad, path)
    h = pad_mods[0].num_heads
    assert h * tp_pad > nh, "the case must pad"
    want, _ = _run_tp(ref_mods, x, steps)
    got, o_in = _run_tp(pad_mods, x, steps)

    head_width = cfg.kda_head_dim if kind == "kda" else cfg.v_head_dim
    padded_heads = 0
    for r, inp in enumerate(o_in):
        real = min(max(nh - r * h, 0), h)
        padded_heads += h - real
        zeros = inp[:, real * head_width :]
        assert torch.count_nonzero(zeros) == 0, f"rank {r}: a padded head feeds o_proj"
        if real:
            assert torch.count_nonzero(inp[:, : real * head_width]) > 0, f"rank {r}: real heads are 0"
    assert padded_heads == h * tp_pad - nh
    if case == "whole-rank":
        assert torch.equal(got, want), "padded TP differs from unpadded TP"
    else:
        # Different head groups per rank: the o_proj sums run in another order.
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
