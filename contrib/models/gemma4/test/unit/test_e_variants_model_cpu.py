# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 E2B / E4B features (KV sharing, per-layer input embeddings, double-width MLP) on the real ``model.py``.

Runs ``Gemma4ForCausalLM`` from ``src/model.py`` at TP=1 in vLLM Neuron CPU mode (``VLLM_NEURON_CPU_MODE=1``: the
NKI kernels take their torch paths), with the weights loaded by ``load_weights`` from a safetensors checkpoint
written in the Hub layout, and the KV cache allocated from ``get_kv_spec`` and bound by ``bind_kv_cache``. The
reference is Hugging Face ``Gemma4ForCausalLM`` in float32 with the same random weights.

Tiny config: 10 layers ``S F S F S S | F S S F``, the last 4 KV-shared (sliding layers read layer 5, full layers
read layer 3: the source is the last layer of the same type before the first shared layer, not the layer just before
it), window 8, block 4, PLE dim 16. Checked:

- prefill logits of every position;
- a chunked prefill (second chunk through the segmented attention path, reading the cache);
- one decode step over the paged cache, sliding layers on the runner's window-trimmed table (``swa_kv_pos_offset``),
  unwritten slots poisoned;
- the same for an E2B-style config (double-width MLP on the shared layers);
- negative controls: no KV sharing, a wrong (earlier, same-type) source layer, PLE off. Each moves the logits far
  outside the tolerance;
- ``GEMMA4_NUM_LAYERS`` truncation keeps PLE (sliced packed tensors) and matches a truncated HF model;
- the KV spec lists only the non-shared layers, and a shared layer binds its source's flat tensor.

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
LAYER_TYPES = [S, F, S, F, S, S, F, S, S, F]
WINDOW, BLOCK, SEQ, VOCAB, PLE = 8, 4, 30, 96, 16
TINY = dict(
    vocab_size=VOCAB,
    vocab_size_per_layer_input=VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=len(LAYER_TYPES),
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    global_head_dim=64,
    num_global_key_value_heads=None,
    attention_k_eq_v=False,
    sliding_window=WINDOW,
    layer_types=LAYER_TYPES,
    hidden_size_per_layer_input=PLE,
    num_kv_shared_layers=4,
    use_double_wide_mlp=False,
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
SOURCES = {S: 5, F: 3}  # transformers store_full_length_kv for TINY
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
    hf = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.15)
        for layer in hf.model.layers:
            layer.layer_scalar.copy_(0.5 + torch.rand(1))
    return hf


def _write_checkpoint(hf, path, extra_shared_kv=True):
    """Hub layout (``model.language_model.`` prefix). The Hub E2B / E4B checkpoints still ship k_proj / v_proj /
    k_norm on the KV-shared layers (transformers ignores them); random ones are added so the loader must skip them."""
    sd = {}
    for k, v in hf.state_dict().items():
        if k.startswith("lm_head."):
            continue
        assert k.startswith("model."), k
        sd[PREFIX + k[len("model.") :]] = v.detach().clone().contiguous()
    if extra_shared_kv:
        g = torch.Generator().manual_seed(7)
        for i, layer in enumerate(hf.model.layers):
            a = layer.self_attn
            if not a.is_kv_shared_layer:
                continue
            kv = hf.config.num_key_value_heads * a.head_dim
            p = f"{PREFIX}layers.{i}.self_attn."
            sd[p + "k_proj.weight"] = torch.randn(
                kv, hf.config.hidden_size, generator=g
            )
            sd[p + "v_proj.weight"] = torch.randn(
                kv, hf.config.hidden_size, generator=g
            )
            sd[p + "k_norm.weight"] = torch.randn(a.head_dim, generator=g)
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
    """Block i of the sequence -> pool block i + 1 (block 0 left as the null block)."""
    n = -(-n_tokens // BLOCK)
    return torch.arange(1, n + 1, dtype=torch.int32)


def _meta(model, positions, n_ctx, decode):
    """One dict per KV-spec layer, as the V1 runner builds it (sliding layers: trimmed table on decode)."""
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
    """Prefill ids[:-1], then decode the last token; returns its logits."""
    _bind_cache(model)
    n = ids.shape[0]
    _step(model, ids[:-1], torch.arange(n - 1, dtype=torch.int32), n, decode=False)
    pos = torch.tensor([n - 1], dtype=torch.int32)
    return _step(model, ids[-1:], pos, n, decode=True)[0]


# ---------------------------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------------------------

VARIANTS = {
    "e4b-like": {},
    "e2b-like": {"use_double_wide_mlp": True, "num_key_value_heads": 1},
}


@pytest.fixture(scope="module", params=list(VARIANTS))
def case(request, tmp_path_factory):
    overrides = VARIANTS[request.param]
    hf = _hf_model(overrides)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(input_ids=ids[None]).logits[0].float()
    ckpt = _write_checkpoint(hf, str(tmp_path_factory.mktemp(request.param)))
    return dict(
        name=request.param, hf=hf, ids=ids, ref=ref, ckpt=ckpt, overrides=overrides
    )


TOL = dict(rtol=1e-4, atol=1e-4)


def test_hf_reference_geometry(case):
    """The tiny config exercises what it should, per transformers' own layers."""
    hf = case["hf"]
    attn = [layer.self_attn for layer in hf.model.layers]
    assert [a.is_kv_shared_layer for a in attn] == [False] * 6 + [True] * 4
    assert [i for i, a in enumerate(attn) if a.store_full_length_kv] == sorted(
        SOURCES.values()
    )
    widths = {layer.mlp.intermediate_size for layer in hf.model.layers[6:]}
    assert widths == ({192} if case["overrides"].get("use_double_wide_mlp") else {96})

    from gemma4_neuron.config import Gemma4Config

    cfg = Gemma4Config.from_configs(_raw_config(case["overrides"]))
    for i, a in enumerate(attn):
        g = cfg.layer_geometry(i)
        assert g.kv_shared == a.is_kv_shared_layer
        assert g.kv_source_layer == (SOURCES[g.layer_type] if g.kv_shared else i)
        assert cfg.stores_shared_kv(i) == a.store_full_length_kv
        assert g.head_dim == a.head_dim
        assert g.num_kv_heads == hf.config.num_attention_heads // a.num_key_value_groups
        assert g.intermediate_size == hf.model.layers[i].mlp.intermediate_size


def test_prefill_logits_match_hf(case):
    got = _prefill(_our_model(case["ckpt"], case["overrides"]), case["ids"])
    torch.testing.assert_close(got, case["ref"], **TOL)
    assert case["ref"].std() > 0.5


def test_chunked_prefill_matches_hf(case):
    """Second chunk through the segmented path: shared layers read the source cache written in the same step."""
    got = _chunked(_our_model(case["ckpt"], case["overrides"]), case["ids"], 16)
    torch.testing.assert_close(got, case["ref"][16:], **TOL)


def test_decode_step_matches_hf(case):
    assert SEQ - 1 > WINDOW + BLOCK  # the sliding frame is trimmed (offset > 0)
    got = _decode(_our_model(case["ckpt"], case["overrides"]), case["ids"])
    torch.testing.assert_close(got, case["ref"][-1], **TOL)


def test_kv_spec_and_binding(case):
    model = _our_model(case["ckpt"], case["overrides"])
    names = [s.name for s in model.get_kv_spec().layers]
    assert names == [f"layers.{i}.self_attn" for i in range(6)]
    caches = _bind_cache(model)
    assert set(caches) == set(names)
    layers = model.model.layers
    for i in range(6, 10):
        a = layers[i].self_attn
        src = layers[SOURCES[a.layer_type]].self_attn
        assert a.kv_shared and a.kv_flat is src.kv_flat and a.kv_dims == src.kv_dims
        assert (
            not hasattr(a, "qkv_proj_weight") and a.k_norm is None and a.v_norm is None
        )
    # Distinct buffers for the non-shared layers.
    assert len({id(layers[i].self_attn.kv_flat) for i in range(6)}) == 6


# ---------------------------------------------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------------------------------------------


def _wrong_source(self, layer_idx):
    """The previous same-type layer before the real source (sliding 4, full 1)."""
    if not self.is_kv_shared_layer(layer_idx):
        return layer_idx
    t = self.layer_types[layer_idx]
    found = [
        j for j in range(self.first_kv_shared_layer_idx) if self.layer_types[j] == t
    ]
    return found[-2]


def _mismatch(got, ref):
    return (got - ref).abs().max().item()


def test_negative_no_kv_sharing(case, tmp_path):
    """Ignoring num_kv_shared_layers (every layer projects its own K/V from the shipped k_proj) must not match."""
    model = _our_model(case["ckpt"], {**case["overrides"], "num_kv_shared_layers": 0})
    assert len(model.get_kv_spec().layers) == 10
    ids, ref = case["ids"], case["ref"]
    assert _mismatch(_prefill(model, ids), ref) > 1e-2
    assert _mismatch(_decode(model, ids), ref[-1]) > 1e-2


def test_negative_wrong_source(case, monkeypatch):
    from gemma4_neuron.config import Gemma4Config

    monkeypatch.setattr(Gemma4Config, "kv_source_layer", _wrong_source)
    model = _our_model(case["ckpt"], case["overrides"])
    assert model.model.layers[7].self_attn.kv_source_layer == 4
    assert model.model.layers[6].self_attn.kv_source_layer == 1
    ids, ref = case["ids"], case["ref"]
    assert _mismatch(_prefill(model, ids), ref) > 1e-2
    assert _mismatch(_decode(model, ids), ref[-1]) > 1e-2


def test_negative_ple_off(case):
    model = _our_model(case["ckpt"], case["overrides"])
    model.model.embed_tokens_per_layer = (
        None  # _compute_per_layer_input -> None: layers skip PLE
    )
    ids, ref = case["ids"], case["ref"]
    assert _mismatch(_prefill(model, ids), ref) > 1e-2
    assert _mismatch(_decode(model, ids), ref[-1]) > 1e-2


def test_negative_ple_token_table_off(case):
    """Only the context projection, no token-identity rows: still wrong."""
    model = _our_model(case["ckpt"], case["overrides"])
    with torch.no_grad():
        model.model.embed_tokens_per_layer.weight.zero_()
    assert _mismatch(_prefill(model, case["ids"]), case["ref"]) > 1e-2


# ---------------------------------------------------------------------------------------------------------------
# GEMMA4_NUM_LAYERS truncation keeps PLE
# ---------------------------------------------------------------------------------------------------------------


def test_layer_override_keeps_ple(case, monkeypatch):
    """4 layers (before the first shared layer; transformers wants a full-attention last layer): PLE sliced from
    the packed tensors == a 4-layer HF model."""
    n = 4
    hf = case["hf"]
    small = _hf_model(
        {
            **case["overrides"],
            "num_hidden_layers": n,
            "layer_types": LAYER_TYPES[:n],
            "num_kv_shared_layers": 0,
        }
    )
    big_sd = hf.state_dict()
    with torch.no_grad():
        for k, p in small.state_dict().items():
            src = big_sd[k]
            if src.shape != p.shape:  # packed PLE tensors: first n * PLE slices
                src = (
                    src[:, : p.shape[1]]
                    if "embed_tokens_per_layer" in k
                    else src[: p.shape[0]]
                )
            p.copy_(src)
    ids = case["ids"]
    with torch.no_grad():
        ref = small(input_ids=ids[None]).logits[0].float()

    monkeypatch.setenv("GEMMA4_NUM_LAYERS", str(n))
    model = _our_model(case["ckpt"], case["overrides"])
    assert model.config.checkpoint_num_hidden_layers == 10
    assert model.model.embed_tokens_per_layer.weight.shape[1] == n * PLE
    assert not any(layer.self_attn.kv_shared for layer in model.model.layers)
    torch.testing.assert_close(_prefill(model, ids), ref, **TOL)


# ---------------------------------------------------------------------------------------------------------------
# NKI decode kernels on the KV-shared layers (simulator only)
# ---------------------------------------------------------------------------------------------------------------

KERNEL_GEOMETRY = dict(
    head_dim=256, global_head_dim=512, hidden_size=128, num_attention_heads=2
)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
@pytest.mark.parametrize("d512", [False, True], ids=["d256", "d256+d512"])
def test_decode_kernels_on_shared_layers(tmp_path, monkeypatch, d512):
    """head_dim 256 / 512 in bf16: the sliding layers (and with GEMMA4_D512_DECODE the global layers), shared ones
    included, decode through the NKI kernel in the simulator, reading the source's cache after the source's write
    token. Same answer as the PyTorch decode path of the same model, and close to HF fp32."""
    import gemma4_neuron.model as model_mod

    calls = []
    real = model_mod.Gemma4Attention._swa_decode_kernel

    def spy(self, *a, **kw):
        calls.append((self.layer_idx, self.kv_shared))
        return real(self, *a, **kw)

    monkeypatch.setattr(model_mod.Gemma4Attention, "_swa_decode_kernel", spy)
    hf = _hf_model(KERNEL_GEOMETRY)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(input_ids=ids[None]).logits[0].float()
    ckpt = _write_checkpoint(hf, str(tmp_path))
    bf16 = {**KERNEL_GEOMETRY, "torch_dtype": "bfloat16"}

    # Decode kernels only: the prefill stays on PyTorch in both runs, so the two decode steps read the same cache.
    monkeypatch.setattr(model_mod, "_PREFILL_KERNEL", "0")

    def run(kernels):
        monkeypatch.setattr(model_mod, "_D256_DECODE", kernels)
        monkeypatch.setattr(model_mod, "_D512_DECODE", kernels and d512)
        return _decode(_our_model(ckpt, bf16), ids)

    torch_path = run(False)
    assert not calls
    got = run(True)
    sliding = [i for i, t in enumerate(LAYER_TYPES) if t == S]
    full = [i for i, t in enumerate(LAYER_TYPES) if t == F]
    assert sorted(i for i, _ in calls) == sorted(sliding + (full if d512 else []))
    assert any(shared for _, shared in calls)
    torch.testing.assert_close(got, torch_path, rtol=0, atol=0.1)
    hf_err = (torch_path - ref[-1]).abs().max().item()
    assert (got - ref[-1]).abs().max().item() < max(2 * hf_err, 0.2)


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
@pytest.mark.parametrize("mode", ["prefill", "chunked"])
def test_prefill_kernel_in_model(tmp_path, monkeypatch, mode):
    """head_dim 256 / 512 in bf16: prefill attention through nkilib attention_cte (GEMMA4_PREFILL_KERNEL) in the
    simulator, KV-shared layers included; the second chunk of a chunked prefill reads its prior from the paged cache
    (sliding layers: trailing window). Same answer as the PyTorch prefill of the same model, and close to HF fp32."""
    import gemma4_neuron.model as model_mod

    calls = []
    real = model_mod.Gemma4Attention._prefill_kernel

    def spy(self, *a, **kw):
        calls.append((self.layer_idx, self.kv_shared, bool(a[6])))
        return real(self, *a, **kw)

    monkeypatch.setattr(model_mod.Gemma4Attention, "_prefill_kernel", spy)
    hf = _hf_model(KERNEL_GEOMETRY)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(input_ids=ids[None]).logits[0].float()
    ckpt = _write_checkpoint(hf, str(tmp_path))
    bf16 = {**KERNEL_GEOMETRY, "torch_dtype": "bfloat16"}

    def run(kernel):
        monkeypatch.setattr(model_mod, "_PREFILL_KERNEL", "1" if kernel else "0")
        model = _our_model(ckpt, bf16)
        if mode == "prefill":
            return _prefill(model, ids)
        return _chunked(model, ids, 16)

    torch_path = run(False)
    assert not calls
    got = run(True)
    assert sorted({i for i, _, _ in calls}) == list(range(len(LAYER_TYPES)))
    assert any(shared for _, shared, _ in calls)
    if mode == "chunked":
        assert any(seg for _, _, seg in calls)
    ref = ref if mode == "prefill" else ref[16:]
    # bf16 through 10 random layers drifts several nats from HF fp32 on either path (the PyTorch prefill included),
    # so the kernel path is held to the PyTorch path's own distance from HF fp32, max and mean.
    t_err, k_err = (torch_path - ref).abs(), (got - ref).abs()
    assert k_err.max().item() < 1.25 * t_err.max().item() + 0.25
    assert k_err.mean().item() < 1.25 * t_err.mean().item() + 0.05
    assert (got.argmax(-1) == ref.argmax(-1)).float().mean() >= (
        torch_path.argmax(-1) == ref.argmax(-1)
    ).float().mean() - 0.1


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
def test_prefill_fused_qkv_matches_torch_projection(tmp_path, monkeypatch):
    """GEMMA4_PREFILL_QKV: NF.qkv_proj (matmul + pre-RoPE QK RMSNorm + RoPE fused; V-norm in torch; partial RoPE on the
    full-attention layers through cos 1 / sin 0) gives each layer's Q, K, V within 2 bf16 ulps of the torch
    projection of the same layer, on the prefill chunk and on a segmented second chunk (positions offset)."""
    import gemma4_neuron.model as model_mod

    seen = []
    real = model_mod.Gemma4Attention._project_qkv_fused

    def spy(self, h, pos):
        got = real(self, h, pos)
        self.use_fused_qkv = False
        want = self._project_qkv(h, pos, prefill=True)
        self.use_fused_qkv = True
        for a, b in zip(got, want):
            assert a.shape == b.shape
            err = (a.float() - b.float()).abs().max().item()
            assert err <= 2 * 2.0**-7 * max(b.float().abs().max().item(), 1.0), err
        seen.append((self.layer_idx, int(pos[0])))
        return got

    monkeypatch.setattr(model_mod.Gemma4Attention, "_project_qkv_fused", spy)
    monkeypatch.setattr(model_mod, "_PREFILL_KERNEL", "0")
    monkeypatch.setattr(model_mod, "_PREFILL_QKV", "1")
    cfg = {**KERNEL_GEOMETRY, "num_kv_shared_layers": 0}
    hf = _hf_model(cfg)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    ckpt = _write_checkpoint(hf, str(tmp_path))
    model = _our_model(ckpt, {**cfg, "torch_dtype": "bfloat16"})
    _chunked(model, ids, 16)
    assert sorted({i for i, _ in seen}) == list(range(len(LAYER_TYPES)))
    assert {p for _, p in seen} == {0, 16}


@pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1"
)
def test_prefill_oproj_kernel_in_model(tmp_path, monkeypatch):
    """GEMMA4_PREFILL_OPROJ: NF.o_proj on prefill (simulator) gives the torch matmul's logits, prefill and a segmented
    second chunk."""
    import gemma4_neuron.model as model_mod
    import vllm_neuron.functional as NF

    calls = []
    real = NF.o_proj

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(model_mod.NF, "o_proj", spy)
    monkeypatch.setattr(model_mod, "_PREFILL_KERNEL", "0")
    cfg = {**KERNEL_GEOMETRY, "num_kv_shared_layers": 0}
    hf = _hf_model(cfg)
    ids = torch.randint(0, VOCAB, (SEQ,), generator=torch.Generator().manual_seed(1))
    ckpt = _write_checkpoint(hf, str(tmp_path))

    def run(on):
        monkeypatch.setattr(model_mod, "_PREFILL_OPROJ", on)
        model = _our_model(ckpt, {**cfg, "torch_dtype": "bfloat16"})
        return _prefill(model, ids), _chunked(model, ids, 16)

    base = run(False)
    assert not calls
    got = run(True)
    assert calls
    for g, b in zip(got, base):
        assert (g - b).abs().max().item() < 0.75
        assert (g.argmax(-1) == b.argmax(-1)).float().mean() >= 0.9


# ---------------------------------------------------------------------------------------------------------------
# Packed prefill (VLLM_NEURON_MAX_PREFILLS_PER_BATCH > 1 on plugins that support it)
# ---------------------------------------------------------------------------------------------------------------


def _packed_step(model, prompts, n_pad):
    """Several whole prompts in one prefill step, as the packed runner lays them out: back to back, each with its own
    positions (from 0) and blocks, all padding at the end (position 0, slot 0 = the null block), per-token segment
    bounds and the real-token count in the metadata. Returns the logits of every real token."""

    _bind_cache(model)
    ids, pos, slots, lens = [], [], [], []
    next_block = 1
    for p in prompts:
        n = p.shape[0]
        nb = -(-n // BLOCK)
        table = torch.arange(next_block, next_block + nb, dtype=torch.int32)
        next_block += nb
        q = torch.arange(n, dtype=torch.int32)
        ids.append(p)
        pos.append(q)
        slots.append((table[q // BLOCK].long() * BLOCK + q % BLOCK).to(torch.int64))
        lens.append(n)
    real = sum(lens)
    ids.append(torch.zeros(n_pad, dtype=prompts[0].dtype))
    pos.append(torch.zeros(n_pad, dtype=torch.int32))
    slots.append(torch.zeros(n_pad, dtype=torch.int64))
    ids, pos, slots = torch.cat(ids), torch.cat(pos), torch.cat(slots)
    total = ids.shape[0]
    lo, hi = segment_bounds(lens, total)
    meta = {}
    for spec in model.get_kv_spec().layers:
        meta[spec.name] = dict(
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
    return model(
        ids, pos, attn_metadata=meta, sampling_positions=torch.arange(real)
    ).float()


def test_packed_prefill_matches_each_prompt_alone(case):
    """Two prompts and padding in one packed prefill step give each prompt's own HF logits: the segment bounds keep the
    attention (full and sliding layers, and the KV-shared layers that read this step's source K/V) inside each prompt.
    Negative control: without the bounds the second prompt attends the first and moves far off."""
    from gemma4_neuron.factory import Gemma4ForConditionalGeneration

    assert Gemma4ForConditionalGeneration.supports_packed_prefill
    hf, ids = case["hf"], case["ids"]
    a, b = ids[:19], ids[19:]
    with torch.no_grad():
        ref_b = hf(input_ids=b[None]).logits[0].float()
    model = _our_model(case["ckpt"], case["overrides"])
    got = _packed_step(model, [a, b], n_pad=5)
    torch.testing.assert_close(got[:19], case["ref"][:19], **TOL)
    torch.testing.assert_close(got[19:], ref_b, **TOL)

    import gemma4_neuron.model as model_mod

    orig = model_mod.prefill_attention_torch

    def no_bounds(*args, bound_min=None, bound_max=None):
        return orig(*args)

    model_mod.prefill_attention_torch = no_bounds
    try:
        bad = _packed_step(model, [a, b], n_pad=5)
    finally:
        model_mod.prefill_attention_torch = orig
    assert _mismatch(bad[19:], ref_b) > 100 * TOL["atol"]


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
