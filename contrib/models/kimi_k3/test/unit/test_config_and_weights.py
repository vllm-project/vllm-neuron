# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of Kimi-K3: factory, KV spec, checkpoint names, MXFP4 loaders.

* The factory builds the indexer exactly on the MLA layers of a Kimi-K3.1
  config and none for Kimi-K3, and rejects unsupported configs.
* The KV spec: key-only caches for MLA rows, DSA indexer keys and KDA state
  snapshots (one block holds one fp32 snapshot).
* The checkpoint mapping of the release configs (93 layers, 896 experts) names
  exactly the language-model tensors of the release ``model.safetensors.index.json``
  of moonshotai/Kimi-K3 and moonshotai/Kimi-K3.1-Pro (count and SHA-256 of the
  sorted names, recorded below; set ``KIMI_K3_HF_DIR`` / ``KIMI_K31_HF_DIR`` to
  also diff against the index files themselves).
* The MXFP4 dequant equals compressed-tensors' own unpack x E8M0 scale, and the
  EP/TP expert loaders return the right experts and intermediate shards.

Run::

    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/kimi_k3/test/unit/test_config_and_weights.py -v
"""

import hashlib
import json
import os

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.model.neuron_config import NeuronConfig

import kimi_test_utils as U
from _local_src import src_module, src_package

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

# Language-model tensor names of the release index files (vision_tower / mm_projector excluded).
RELEASE_NAMES = {
    False: (497052, "71fe037402a8d2e6c52b7497eebdff79a1ead1369066ede726678b7c9c941850"),
    True: (497172, "0f8684b6e20cc0e3abd72692d6389d12604e5c2e5ba200ed5d126ddb7bd72d7a"),
}


@pytest.fixture(scope="module", autouse=True)
def _dist():
    U.init_single_rank()
    U.set_mock_vllm_config()
    yield
    U.reset_process_state()


def _build(text, **mock):
    U.set_mock_vllm_config(**mock)
    with torch.device("meta"):
        return src_package().KimiK3ForConditionalGeneration.from_configs(
            U.vllm_hf_config(text), NeuronConfig(on_device_sampling_config=None)
        )


# =============================================================================
# Factory and KV spec
# =============================================================================


@pytest.mark.parametrize("k31", [False, True], ids=["k3", "k31"])
def test_factory_layers_and_kv_spec(k31):
    model = _build(U.tiny_text_config(k31=k31))
    layers = model.model.layers
    # 1-based kda_layers [1, 2, 3, 5] of 6 layers -> 0-based KDA 0, 1, 2, 4.
    assert [layer.is_kda for layer in layers] == [True, True, True, False, True, False]
    mla = [i for i, layer in enumerate(layers) if not layer.is_kda]
    assert mla == [3, 5]
    with_indexer = [i for i in mla if layers[i].self_attn.indexer is not None]
    assert with_indexer == (mla if k31 else [])
    assert [layer.is_moe for layer in layers] == [False] + [True] * 5

    spec = {s.name: s for s in model.get_kv_spec().layers}
    assert all(s.key_only and s.num_kv_heads == 1 for s in spec.values())
    for i in mla:
        assert spec[f"layers.{i}.self_attn"].head_size == 32 + 16  # kv_lora + rope
        if k31:
            assert spec[f"layers.{i}.self_attn.indexer"].head_size == 32
    assert ("layers.3.self_attn.indexer" in spec) == k31
    attn = layers[1].self_attn
    head = spec["layers.1.self_attn"].head_size
    # One block of the bf16 cache holds the fp32 recurrent + conv state.
    assert head % 2 == 0 and U.BLOCK_SIZE * head >= 2 * attn.state_numel
    assert attn.state_numel == 4 * 32 * 32 + 3 * 4 * 32 * 3


@pytest.mark.parametrize(
    "change, mock, message",
    [
        ({"num_nextn_predict_layers": 1}, {}, "multi-token-prediction"),
        ({"tie_word_embeddings": True}, {}, "tied embeddings"),
        ({"hidden_act": "silu"}, {}, "situ"),
        ({"mla_use_nope": False}, {}, "NoPE"),
        ({"dsa_config": dict(U.RELEASE_DSA_CONFIG, dsa_layers=[4], index_num_heads=32)}, {}, "dsa_layers"),
        ({"dsa_config": dict(U.RELEASE_DSA_CONFIG, dsa_layers=[4, 6], index_topk_freq=2)}, {}, "index_topk_freq"),
    ],
)
def test_factory_rejects(change, mock, message):
    text = U.tiny_text_config()
    text.update(change)
    with pytest.raises(ValueError, match=message):
        _build(text, **mock)


def _padded_override(text: dict, declared: int, real: int):
    """The top-level config after vLLM applies ``--hf-overrides`` with a padded head count.

    Applies ``{"text_config": {...}}`` through ``ModelConfig._apply_dict_overrides``, as
    ``ModelConfig.__post_init__`` does for a dict-valued override."""
    from vllm.config import ModelConfig

    hf_config = U.vllm_hf_config(text)
    overrides = {"text_config": {"num_attention_heads": declared, "unpadded_num_attention_heads": real}}
    ModelConfig._apply_dict_overrides(object.__new__(ModelConfig), hf_config, overrides)
    return hf_config


def test_padded_head_count_override(monkeypatch):
    """``--hf-overrides '{"text_config": {"num_attention_heads": 128, "unpadded_num_attention_heads": 96}}'``:
    vLLM's TP check sees 128, the model config the real 96, and the factory accepts 128 at TP 128."""
    from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

    config_mod = src_module("config")
    hf_config = _padded_override(U.release_text_config(), 128, 96)
    # vLLM reads the head count of this model from hf_text_config (verify_with_parallel_config).
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config.text_config)
    assert convertor.get_total_num_attention_heads() == 128
    assert convertor.get_total_num_attention_heads() % 128 == 0
    # MLA: the head size and KV head count vLLM derives do not depend on the head count.
    assert convertor.get_head_size() == 512 + 64
    cfg = config_mod.KimiK3Config.from_configs(hf_config)
    assert cfg.num_attention_heads == 96 and cfg.kda_num_heads == 96
    assert cfg.raw["declared_num_attention_heads"] == 128
    assert config_mod.padded_num_heads(96, 128) == 128 and config_mod.padded_num_heads(96, 32) == 96
    # Without the override nothing changes.
    plain = config_mod.KimiK3Config.from_configs(U.vllm_hf_config(U.release_text_config()))
    assert plain.num_attention_heads == 96 and plain.raw["unpadded_num_attention_heads"] is None

    factory = src_module("factory")
    monkeypatch.setattr(src_module("layers"), "tp_info", lambda: (None, 128, 0))
    factory._validate_head_count(cfg)  # 128 == ceil(96 / 128) * 128
    bad = config_mod.KimiK3Config.from_configs(_padded_override(U.release_text_config(), 192, 96))
    with pytest.raises(ValueError, match="padded head count 128"):
        factory._validate_head_count(bad)


@pytest.mark.parametrize("declared, ok", [(4, True), (8, False), (2, False)])
def test_factory_padded_head_count_at_tp1(declared, ok):
    """At TP 1 the padded count of 4 heads is 4: the factory rejects any other declared count."""
    text = U.tiny_text_config()
    hf_config = _padded_override(text, declared, 4)
    U.set_mock_vllm_config()
    with torch.device("meta"):
        build = lambda: src_package().KimiK3ForConditionalGeneration.from_configs(
            hf_config, NeuronConfig(on_device_sampling_config=None)
        )
        if ok:
            assert build().model.layers[0].self_attn.num_heads == 4
        else:
            with pytest.raises(ValueError, match="padded head count 4"):
                build()


def test_factory_rejects_fp8_kv_and_block_size():
    import vllm.config as vc

    U.set_mock_vllm_config()
    vc.get_current_vllm_config().cache_config.cache_dtype = "fp8"
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        with torch.device("meta"):
            src_package().KimiK3ForConditionalGeneration.from_configs(
                U.vllm_hf_config(U.tiny_text_config()), None
            )
    with pytest.raises(ValueError, match="block_size"):
        _build(U.tiny_text_config(), block_size=24)


def test_factory_rejects_mx_kernel_below_lnc2(monkeypatch):
    """The MXFP4 MoE kernel path needs NEURON_LOGICAL_NC_CONFIG=2 (vLLM-Neuron defaults to 1)."""
    monkeypatch.setenv("NKI_SIMULATOR", "1")  # can_run_kernel: the kernel path is selected in CPU mode
    text = U.tiny_text_config(routed_expert_hidden_size=512, moe_intermediate_size=512)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    with pytest.raises(ValueError, match="NEURON_LOGICAL_NC_CONFIG=2"):
        _build(text)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    assert all(layer.block_sparse_moe.mx_kernel for layer in _build(text).model.layers if layer.is_moe)


# =============================================================================
# Release checkpoint names
# =============================================================================


@pytest.mark.parametrize("k31", [False, True], ids=["k3", "k31"])
def test_release_checkpoint_names(k31):
    model = _build(U.release_text_config(k31=k31), block_size=128)
    keys = set()
    for value in model.get_weight_mappings().values():
        keys.update([value] if isinstance(value, str) else value)
    names = sorted(keys)
    count, digest = RELEASE_NAMES[k31]
    index_dir = os.environ.get(U.HF_K31_DIR_ENV if k31 else U.HF_DIR_ENV)
    index = index_dir and os.path.join(index_dir, "model.safetensors.index.json")
    if index and os.path.isfile(index):
        with open(index) as f:
            release = {k for k in json.load(f)["weight_map"] if k.startswith("language_model.")}
        assert not keys - release, sorted(keys - release)[:10]
        assert not release - keys, sorted(release - keys)[:10]
    assert len(names) == count
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == digest


class _ShapeSlice:
    """A PySafeSlice stand-in with a real header's shape and dtype; reads give zeros."""

    _DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}

    def __init__(self, shape, dtype):
        self.shape, self.dtype = list(shape), self._DT[dtype]

    def get_shape(self):
        return list(self.shape)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        out = [len(range(*k.indices(n))) for k, n in zip(key, self.shape)]
        return torch.zeros(out + self.shape[len(key):], dtype=self.dtype)


# A_log is stored as [head_dim] = [128] for 96 KDA heads; the loader keeps the first
# 96 (per TP shard), as upstream SGLang does (models/kimi_k3.py, _a_log_weight_loader).
_STORED_LONGER = {"A_log": (128,)}


@pytest.mark.parametrize("k31", [False, True], ids=["k3", "k31"])
def test_release_header_shapes_and_dtypes(k31):
    """Every loader transform accepts the release tensors and yields the parameter.

    ``KIMI_K3_HEADERS``: a directory with ``Kimi-K3.json.gz`` / ``Kimi-K3.1-Pro.json.gz``,
    the header dump (name -> [dtype, shape, file]) of every release shard.
    """
    import gzip

    from vllm_neuron.utils.weight_loader import get_weight_loader

    headers_dir = os.environ.get("KIMI_K3_HEADERS")
    path = headers_dir and os.path.join(headers_dir, "Kimi-K3.1-Pro.json.gz" if k31 else "Kimi-K3.json.gz")
    if not path or not os.path.isfile(path):
        pytest.skip("Set KIMI_K3_HEADERS to the release safetensors header dumps.")
    with open(path, "rb") as f:
        header = json.loads(gzip.decompress(f.read()))
    model = _build(U.release_text_config(k31=k31), block_size=128)
    params = dict(model.named_parameters())
    lossy = []
    for name, keys in model.get_weight_mappings().items():
        keys = [keys] if isinstance(keys, str) else keys
        param = params[name]
        if ".experts_w" in name:
            # One expert through the same transform (all 896 would be the whole layer);
            # the names of every expert are checked above.
            wl = src_module("weight_loaders")
            kind = name.rsplit("_", 1)[-1]  # packed | scale
            n = len(keys)
            one = [keys[0]] + ([keys[n // 2]] if "_w13_" in name else [])
            slices = [_ShapeSlice(header[k][1], header[k][0]) for k in one]
            if "_w13_" in name:  # [E, 2 I, Hm / d]
                loader = wl.expert_w13_loader([0], 1, param.shape[1] // 2, 0, 0, kind)
            else:  # [E, Hm, I / d]
                d = 2 if kind == "packed" else 32
                loader = wl.expert_w2_loader([0], 1, param.shape[2] * d, 0, 0, kind)
            out = loader.load(slices, 0)
            assert tuple(out.shape) == (1, *param.shape[1:]) and out.dtype == param.dtype, (name, out.shape)
            continue
        slices = []
        for key in keys:
            dt, shape, _ = header[key]
            leaf = key.rsplit(".", 1)[-1]
            if leaf in _STORED_LONGER:
                assert tuple(shape) == _STORED_LONGER[leaf], (key, shape)
            elif get_weight_loader(param).transform is None:
                assert tuple(shape) == tuple(param.shape), (key, shape, tuple(param.shape))
            slices.append(_ShapeSlice(shape, dt))
            if dt == "F32" and param.dtype != torch.float32:
                lossy.append((key, dt, param.dtype))
        out = get_weight_loader(param).load(slices, 0)
        assert tuple(out.shape) == tuple(param.shape), (name, tuple(out.shape), tuple(param.shape))
    assert not lossy, f"F32 checkpoint tensors loaded into lower precision: {lossy[:5]}"


@pytest.mark.parametrize("k31", [False, True], ids=["k3", "k31"])
def test_release_headers_padded_tp128(k31):
    """At TP 128 the 96 MLA and KDA heads pad to 128 (one head per rank): the loaders of
    a real rank (0, 95) and of a zero-head rank (96, 127) accept the release tensors and
    yield the parameter shapes (the zero values are covered by the module test
    ``test_padded_heads_equal_unpadded``)."""
    import gzip

    from vllm_neuron.utils.weight_loader import get_weight_loader

    headers_dir = os.environ.get("KIMI_K3_HEADERS")
    path = headers_dir and os.path.join(headers_dir, "Kimi-K3.1-Pro.json.gz" if k31 else "Kimi-K3.json.gz")
    if not path or not os.path.isfile(path):
        pytest.skip("Set KIMI_K3_HEADERS to the release safetensors header dumps.")
    with open(path, "rb") as f:
        header = json.loads(gzip.decompress(f.read()))
    text = U.release_text_config(k31=k31)
    U.set_mock_vllm_config(block_size=128)
    cfg = src_module("config").KimiK3Config.from_configs(U.vllm_hf_config(text))
    layers = {"kda": (0, src_module("kda").KimiDeltaAttention), "mla": (3, src_module("mla").KimiMLAAttention)}
    for kind, (layer, cls) in layers.items():
        for rank in (0, 95, 96, 127):
            with torch.device("meta"):
                module = cls(cfg, layer, None, 128, rank)
            assert module.num_heads == 1
            for name, param in module.named_parameters():
                if name.startswith("indexer."):
                    continue  # replicated, covered by test_release_header_shapes_and_dtypes
                dt, shape, _ = header[f"language_model.model.layers.{layer}.self_attn.{name}"]
                out = get_weight_loader(param).load([_ShapeSlice(shape, dt)], rank)
                assert tuple(out.shape) == tuple(param.shape), (kind, rank, name, out.shape)


# =============================================================================
# MXFP4
# =============================================================================


class _Slice:
    """A tensor with the PySafeSlice interface used by the loaders."""

    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, key):
        return self.t[key]


def test_mxfp4_dequant_matches_compressed_tensors():
    wl = src_module("weight_loaders")
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(64, 256, generator=gen) * torch.logspace(-3, 2, 64)[:, None]
    packed, scale = U.mxfp4_quantize(w)
    want = U.mxfp4_dequant_reference(packed, scale)
    got = wl.dequant_mxfp4(packed, scale, torch.float32)
    assert torch.equal(got, want)
    assert torch.equal(wl.dequant_mxfp4(packed, scale).float(), want)  # exact in bf16
    assert (got - w).abs().max() <= w.abs().amax(-1, keepdim=True).max()  # sanity: same scale


@pytest.mark.parametrize("ep_rank, ep, tp_rank, tp", [(0, 1, 1, 2), (1, 2, 0, 1), (1, 2, 1, 2)])
def test_expert_loaders_select_experts_and_shards(ep_rank, ep, tp_rank, tp):
    wl = src_module("weight_loaders")
    gen = torch.Generator().manual_seed(1)
    e, inter, hm = 4, 64, 96
    full = {
        proj: [torch.randn(*shape, generator=gen) for _ in range(e)]
        for proj, shape in (("w1", (inter, hm)), ("w3", (inter, hm)), ("w2", (hm, inter)))
    }
    q = {p: [U.mxfp4_quantize(t) for t in ts] for p, ts in full.items()}
    deq = {p: [U.mxfp4_dequant_reference(*pq) for pq in ts] for p, ts in q.items()}

    def slices(proj, k):
        return [_Slice(q[proj][x][k]) for x in range(e)]

    e_local = e // ep
    local = list(range(ep_rank * e_local, (ep_rank + 1) * e_local))
    i_l = inter // tp
    rows = slice(tp_rank * i_l, (tp_rank + 1) * i_l)
    part = {}
    for kind, k in (("packed", 0), ("scale", 1)):
        part["w13", kind] = wl.expert_w13_loader(local, e, i_l, tp_rank, hm, kind).load(
            slices("w1", k) + slices("w3", k), 0)
        part["w2", kind] = wl.expert_w2_loader(local, e, i_l, tp_rank, hm, kind).load(slices("w2", k), 0)
    w13 = _interleave(*wl.e2m1_planes(part["w13", "packed"], part["w13", "scale"], torch.float32))
    w2 = _interleave(*wl.e2m1_planes(part["w2", "packed"], part["w2", "scale"], torch.float32))
    want13 = torch.stack([torch.cat([deq["w1"][x][rows], deq["w3"][x][rows]]) for x in local])
    want2 = torch.stack([deq["w2"][x][:, rows] for x in local])
    assert torch.equal(w13, want13)
    assert torch.equal(w2, want2)


def _interleave(even, odd):
    return torch.stack([even, odd], dim=-1).flatten(-2)


def test_mxfp4_graph_dequant_matches_host_dequant():
    """The in-graph dequant planes equal the host dequant bit for bit, every code and scale."""
    wl = src_module("weight_loaders")
    packed = torch.arange(256, dtype=torch.uint8).repeat(4, 16)  # every byte (two codes)
    scale = torch.tensor([[100, 127], [112, 122], [127, 140], [90, 150]], dtype=torch.uint8).repeat_interleave(64, 1)
    packed = packed[:, : scale.shape[1] * 16]
    for dtype in (torch.float32, torch.bfloat16):
        assert torch.equal(_interleave(*wl.e2m1_planes(packed, scale, dtype)), wl.dequant_mxfp4(packed, scale, dtype))
