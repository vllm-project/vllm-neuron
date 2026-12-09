# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config mapping, factory checks and weight mapping of the BLIP-2
contrib model. CPU only.

These tests check:

1. The plugin entry point registers the factory of ``src/`` lazily under the
   checkpoint architecture, and vLLM sees a multimodal text generation model
   with vLLM's BLIP-2 processor. The tests and the READMEs pin one revision.
2. ``Blip2Config.from_configs`` maps the pinned ``config.json`` (as a raw
   dict and through the transformers ``Blip2Config``) to the OPT-2.7B, ViT-g
   and Q-Former geometry, and the config rejects other variants.
3. The factory rejects the Neuron settings that the model does not
   implement, and the engine settings under which a prefill would miss cached
   context.
4. The kernel routing of ``src/kernel_routing.py``.
5. At TP 16 (the tested setup) the head split and the parameter shapes of one
   rank, and the weight mappings read exactly the tensors of the transformers
   model (the checkpoint layout).
6. The weight loaders put the checkpoint tensors back together over the 16
   ranks.
7. ``embed_multimodal`` splits the images of one step into encoder runs of the
   largest bucket and writes the pad images to the scratch block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/blip2/test/unit -v
"""

import copy
import importlib.util
import pathlib
import re
import sys
import tomllib
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_blip2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("blip2_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
PACKAGE = "blip2_neuron"
TP = 16


class _FakeGroup:
    """Give the group size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_groups(monkeypatch, world_size: int, rank: int = 0) -> None:
    """Make the text TP group and the encoder TP group fakes of ``world_size``."""
    import vllm_neuron.parallel.neuron_parallel_state as nps

    group = _FakeGroup(world_size, rank)
    monkeypatch.setattr(_local_src.load("model"), "get_tp_group", lambda: group)
    monkeypatch.setattr(
        _local_src.load("vision_encoder"), "get_neuron_encoder_tp_group", lambda: group
    )
    monkeypatch.setattr(nps, "get_neuron_encoder_dp_group", lambda: None)


def _hf_config(**overrides):
    """The transformers ``Blip2Config`` of the pinned config.json, with overrides."""
    from transformers import Blip2Config

    fields = copy.deepcopy(_reference.PINNED_CONFIG)
    for key in ("text_config", "vision_config", "qformer_config"):
        fields[key].update(overrides.pop(key, {}))
    fields.update(overrides)
    return Blip2Config(**fields)


def _encoder_config(**fields):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    values = {
        "tp_size": TP,
        "num_encoder_input_buckets": [32],
        "encoder_attention_block_size": 32,
    }
    values.update(fields)
    return EncoderNeuronConfig(**values)


def _validate(hf_config=None, text=None, encoder="default"):
    if encoder == "default":
        encoder = _encoder_config()
    _factory.Blip2ForConditionalGeneration._validate_config(
        hf_config if hf_config is not None else _hf_config(), text, encoder
    )


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after the test."""
    from vllm import ModelRegistry

    arch = _reference.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved


# =============================================================================
# 1. Registration and the pinned revision
# =============================================================================


def test_entry_point_in_pyproject():
    """The folder installs one uniquely named general-plugin entry point."""
    with open(FOLDER / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {PACKAGE: f"{PACKAGE}.plugin:register"}
    # vLLM keys plugins by name. vllm-neuron's own entry point is "neuron".
    assert PACKAGE != "neuron"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {PACKAGE: "src"}
    assert pyproject["tool"]["setuptools"]["packages"] == [PACKAGE]
    assert pyproject["project"]["dependencies"] == []
    assert pyproject["project"]["requires-python"] == ">=3.11"


def test_register_is_lazy_and_idempotent(restore_registry):
    """register() names the factory by string, and a second call changes nothing."""
    from vllm import ModelRegistry

    plugin = _local_src.load("plugin")
    arch = restore_registry
    assert _reference.PINNED_CONFIG["architectures"] == [plugin.ARCHITECTURE]
    assert plugin.ARCHITECTURE == arch

    plugin.register()
    plugin.register()
    entry = ModelRegistry.models[arch]
    assert type(entry).__name__ == "_LazyRegisteredModel"
    assert entry.module_name == f"{PACKAGE}.factory"
    assert plugin.FACTORY == f"{entry.module_name}:{entry.class_name}"
    factory_module = _local_src.load("factory")
    assert getattr(_local_src.load(), entry.class_name) is getattr(
        factory_module, entry.class_name
    )


def test_factory_is_multimodal_generation_model(restore_registry):
    """vLLM sees a multimodal text generation model with vLLM's BLIP-2 processor."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.blip2 import (
        Blip2DummyInputsBuilder,
        Blip2MultiModalProcessor,
        Blip2ProcessingInfo,
    )
    from vllm.model_executor.models.interfaces import supports_multimodal
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
    )

    factory = _local_src.load().Blip2ForConditionalGeneration
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)
    assert supports_multimodal(factory)
    # The processor puts the image tokens first; there is no text placeholder,
    # as in vLLM's own class.
    assert factory.get_placeholder_str("image", 0) is None
    with pytest.raises(ValueError):
        factory.get_placeholder_str("video", 0)

    processor_factory = factory._processor_factory
    assert processor_factory.processor is Blip2MultiModalProcessor
    assert processor_factory.info is Blip2ProcessingInfo
    assert processor_factory.dummy_inputs is Blip2DummyInputsBuilder

    arch = restore_registry
    ModelRegistry.register_model(arch, factory)
    assert ModelRegistry.models[arch].load_model_cls() is factory
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.is_text_generation_model
    assert info.supports_multimodal


def test_checkpoint_is_pinned_revision():
    """The tests and the READMEs pin one 40-character revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_model = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_model
    readme = (FOLDER / "README.md").read_text()
    assert set(re.findall(r"\b[0-9a-f]{40}\b", readme)) == {revision}
    card = (FOLDER / "src" / "README.md").read_text()
    assert set(re.findall(r"\b[0-9a-f]{40}\b", card)) <= {revision}


# =============================================================================
# 2. Config mapping
# =============================================================================


def test_config_maps_the_pinned_checkpoint():
    """The raw dict and the transformers config map to the same geometry."""
    from_dict = _config.Blip2Config.from_configs(_reference.PINNED_CONFIG)
    from_hf = _config.Blip2Config.from_configs(_hf_config())
    assert from_dict == from_hf

    t, v, q = from_dict.text_config, from_dict.vision_config, from_dict.qformer_config
    assert (t.vocab_size, t.hidden_size, t.num_hidden_layers, t.ffn_dim) == (
        50304,
        2560,
        32,
        10240,
    )
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (32, 32, 80)
    assert (t.max_position_embeddings, t.position_offset) == (2048, 2)
    assert t.activation_function == "relu" and t.do_layer_norm_before
    assert t.tie_word_embeddings and t.eos_token_id == 50118
    assert t.torch_dtype == torch.bfloat16
    assert (v.hidden_size, v.num_hidden_layers, v.num_attention_heads) == (1408, 39, 16)
    assert (v.head_dim, v.num_positions, v.patch_dim) == (88, 257, 588)
    assert v.layer_norm_eps == 1e-6 and v.intermediate_size == 6144
    assert (q.hidden_size, q.num_hidden_layers, q.num_attention_heads) == (768, 12, 12)
    assert q.encoder_hidden_size == 1408 and q.cross_attention_frequency == 2
    assert [i for i in range(12) if q.has_cross_attention(i)] == [0, 2, 4, 6, 8, 10]
    assert q.torch_dtype == torch.bfloat16
    assert (from_dict.num_query_tokens, from_dict.image_token_index) == (32, 50265)


def test_config_reads_a_checkpoint_directory(tmp_path):
    import json

    (tmp_path / "config.json").write_text(json.dumps(_reference.PINNED_CONFIG))
    assert _config.Blip2Config.from_configs(
        str(tmp_path)
    ) == _config.Blip2Config.from_configs(_reference.PINNED_CONFIG)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"text_config": {"activation_function": "gelu"}}, "activation_function"),
        ({"text_config": {"word_embed_proj_dim": 512}}, "project_in"),
        ({"text_config": {"do_layer_norm_before": False}}, "pre-LayerNorm"),
        ({"text_config": {"enable_bias": False}}, "enable_bias"),
        ({"text_config": {"num_attention_heads": 30}}, "not divisible"),
        ({"vision_config": {"qkv_bias": False}}, "qkv_bias"),
        ({"vision_config": {"hidden_act": "quick_gelu"}}, "hidden_act"),
        ({"qformer_config": {"use_qformer_text_input": True}}, "InstructBLIP"),
    ],
)
def test_config_rejects_other_variants(overrides, message):
    fields = copy.deepcopy(_reference.PINNED_CONFIG)
    for key, values in overrides.items():
        fields[key].update(values)
    with pytest.raises(ValueError, match=message):
        _config.Blip2Config.from_configs(fields)


# =============================================================================
# 3. Factory and engine checks
# =============================================================================


def test_factory_accepts_the_tested_setup():
    _validate()


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized checkpoints"),
        ({"use_decoder_only_language_model": False}, "Flan-T5"),
        ({"text_config": {"model_type": "t5"}}, "OPT decoder only"),
    ],
)
def test_factory_rejects_other_checkpoints(overrides, message):
    fields = copy.deepcopy(_reference.PINNED_CONFIG)
    for key, value in overrides.items():
        if isinstance(value, dict) and key in fields:
            fields[key].update(value)
        else:
            fields[key] = value
    with pytest.raises(ValueError, match=message):
        _validate(hf_config=fields)


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"quantization": "fp8"}, "Quantization"),
        ({"attention_dp_size": 2}, "attention_dp_size"),
        ({"embedding_dp_size": 2}, "embedding_dp_size"),
        ({"mlp_dp_size": 2}, "mlp_dp_size"),
        ({"lm_head_dp_size": 2}, "lm_head_dp_size"),
        ({"fp8_packed_kv": True}, "fp8_packed_kv"),
        ({"gk_decode": True}, "gk_decode"),
        ({"enable_decode_sequence_parallel": True}, "enable_decode_sequence"),
        ({"kv_segment_size_buckets": [512]}, "segmented prefill"),
    ],
)
def test_factory_rejects_unsupported_neuron_config(fields, message):
    """Each Neuron feature that the model does not implement is refused."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    nc = NeuronConfig()
    for name, value in fields.items():
        setattr(nc, name, value)
    with pytest.raises(ValueError, match=message):
        _validate(text=nc)


@pytest.mark.parametrize(
    "encoder, message",
    [
        (None, "needs an encoder config"),
        ({"encoder_attention_block_size": 64}, "encoder_attention_block_size"),
        ({"num_encoder_input_buckets": [48]}, "multiples of 32"),
        ({"encoder_cache_block_size": 16}, "encoder_cache_block_size"),
        ({"tp_size": 8, "dp_size": 2}, "dp_size"),
    ],
)
def test_factory_rejects_unsupported_encoder_config(encoder, message):
    """The encoder config must hold one image in each block and use no DP."""
    encoder_config = None if encoder is None else _encoder_config(**encoder)
    with pytest.raises(ValueError, match=message):
        _validate(encoder=encoder_config)


def test_factory_rejects_a_disaggregated_encoder():
    enc = _encoder_config()
    enc.mm_encoder_only = True
    with pytest.raises(NotImplementedError, match="disaggregated encoder"):
        _validate(encoder=enc)


def test_prefill_must_fit_one_step():
    """Chunked prefill, segmented prefill and prefix caching are refused."""
    check = _factory.check_prefill_in_one_step
    check(2048, 2048, False, False)
    check(4096, 2048, False, False)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(2048, 2048, True, False)
    with pytest.raises(ValueError, match="smaller than max_model_len"):
        check(1024, 2048, False, False)
    with pytest.raises(ValueError, match="prefix caching"):
        check(2048, 2048, False, True)


def _engine_config(**fields):
    values = {
        "cache_config": SimpleNamespace(
            cache_dtype="auto", enable_prefix_caching=False
        ),
        "speculative_config": None,
        "parallel_config": SimpleNamespace(decode_context_parallel_size=1),
        "model_config": SimpleNamespace(max_model_len=2048),
        "scheduler_config": SimpleNamespace(max_num_batched_tokens=2048),
        "additional_config": {"neuron_config": {}},
    }
    values.update(fields)
    return SimpleNamespace(**values)


def test_engine_config_checks():
    """The engine settings of the tested setup pass, and the others fail."""
    check = _factory.check_engine_config
    check(None)
    check(_engine_config())
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(
            _engine_config(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8", enable_prefix_caching=False
                )
            )
        )
    with pytest.raises(ValueError, match="prefix caching"):
        check(
            _engine_config(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            )
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        check(_engine_config(speculative_config=object()))
    with pytest.raises(ValueError, match="decode context parallelism"):
        check(
            _engine_config(
                parallel_config=SimpleNamespace(decode_context_parallel_size=2)
            )
        )
    # A step budget below max_model_len turns the runner's segmented prefill on.
    with pytest.raises(ValueError, match="segmented prefill"):
        check(
            _engine_config(
                scheduler_config=SimpleNamespace(max_num_batched_tokens=1024)
            )
        )


# =============================================================================
# 4. Kernel routing
# =============================================================================


def test_kernel_routing(monkeypatch):
    """Head dimension 80 and a short gate-free biased MLP take the torch path."""
    routing = _local_src.load("kernel_routing")
    x = torch.zeros(1, 1, 2560)
    # On the CPU no kernel runs.
    assert not routing.use_attention_decode_kernel(x, 128)
    monkeypatch.setattr(routing, "can_run_kernel", lambda _x: True)
    assert routing.ATTENTION_DECODE_KERNEL_D_HEADS == (64, 128)
    assert routing.use_attention_decode_kernel(x, 64)
    assert routing.use_attention_decode_kernel(x, 128)
    assert not routing.use_attention_decode_kernel(x, 80)

    calls = []
    monkeypatch.setattr(
        routing, "_can_use_mlp_kernel", lambda *args: calls.append(args) or True
    )
    w = torch.zeros(2560, 640)
    b = torch.zeros(1, 640)
    # nkilib selects the TKG MLP kernel up to TKG_BS_SEQLEN_THRESHOLD tokens.
    assert routing.TKG_BS_SEQLEN_THRESHOLD == 96
    assert not routing.use_mlp_kernel(torch.zeros(96, 2560), w, b)
    assert calls == []
    assert routing.use_mlp_kernel(torch.zeros(2048, 2560), w, b)
    # The shared check gets the fc1 weight as the projection and the fc1 bias
    # as the up bias, with no gate or down bias.
    (args,) = calls
    assert args[1] is w and args[2] is None and args[3] is b and args[4] is None


# =============================================================================
# 5. TP 16 geometry and weight mapping
# =============================================================================


def _model_at_tp(monkeypatch, world_size: int, rank: int = 0):
    _patch_groups(monkeypatch, world_size, rank)
    model = _local_src.load("model")
    with torch.device("meta"):
        return model.Blip2ForConditionalGeneration.from_configs(
            _reference.PINNED_CONFIG, encoder_neuron_config=_encoder_config()
        )


def test_tp16_head_split(monkeypatch):
    """At TP 16 a rank has 2 of the 32 text heads and 1 of the 16 vision heads."""
    m = _model_at_tp(monkeypatch, TP)
    attn = m.language_model.layers[0].self_attn
    assert (attn.num_attention_heads_per_rank, attn.num_key_value_heads_per_rank) == (
        2,
        2,
    )
    assert tuple(attn.qkv_proj_weight.shape) == (2560, 3 * 2 * 80)
    assert tuple(attn.qkv_proj_bias.shape) == (480,)
    assert tuple(attn.o_proj_weight.shape) == (160, 2560)
    mlp = m.language_model.layers[0].mlp
    assert tuple(mlp.fc1_weight.shape) == (2560, 640)
    assert tuple(mlp.fc2_weight.shape) == (640, 2560)
    spec = m.get_kv_spec()
    assert len(spec.layers) == 32
    assert {(s.num_kv_heads, s.head_size, s.dtype) for s in spec.layers} == {
        (2, 80, torch.bfloat16)
    }
    vision = m.visual.layers[0]
    assert vision.self_attn.num_heads_per_rank == 1
    assert tuple(vision.self_attn.qkv_weight.shape) == (1408, 3 * 88)
    assert tuple(vision.mlp.fc1_weight.shape) == (1408, 6144 // TP)
    # The Q-Former and the projection are replicated, in the served dtype.
    assert tuple(m.visual.query_tokens.shape) == (1, 32, 768)
    assert m.visual.query_tokens.dtype == torch.bfloat16
    assert {p.dtype for p in m.parameters()} == {torch.bfloat16}


def test_tp_must_divide_the_heads(monkeypatch):
    with pytest.raises(ValueError, match="not divisible"):
        _model_at_tp(monkeypatch, 3)


def test_weight_mapping_covers_the_checkpoint(monkeypatch):
    """The model reads exactly the tensors of the transformers BLIP-2 model."""
    from transformers import Blip2ForConditionalGeneration as HFBlip2

    with torch.device("meta"):
        hf_keys = set(HFBlip2(_hf_config()).state_dict())
    # The LM head is tied to embed_tokens, and the checkpoint does not store it.
    hf_keys.discard("language_model.lm_head.weight")
    assert len(hf_keys) == 1247

    m = _model_at_tp(monkeypatch, TP)
    read = m.checkpoint_keys_read()
    assert read == hf_keys, (
        f"not read: {sorted(hf_keys - read)[:5]}, "
        f"not in the HF model: {sorted(read - hf_keys)[:5]}"
    )
    # Every model parameter has a source: the text and encoder mappings or,
    # for the Q-Former, the query tokens and the projection, the HF name.
    model = _local_src.load("model")
    text_names = set(
        model.Blip2ForConditionalGeneration.build_text_weight_mappings(32, True)
    )
    params = {n for n, _ in m.named_parameters()}
    assert {n for n in params if not n.startswith("visual.")} == text_names

    check = model.check_checkpoint_coverage
    check(hf_keys, read)
    with pytest.raises(ValueError, match="does not read"):
        check(hf_keys | {"language_model.lm_head.weight"}, read)
    with pytest.raises(ValueError, match="does not have"):
        check(hf_keys - {"query_tokens"}, read)


# =============================================================================
# 6. Weight loaders
# =============================================================================


def test_weight_loaders_reconstruct_the_checkpoint():
    """Over the 16 ranks the shards put the checkpoint tensors back together."""
    loaders = _local_src.load("weight_loaders")
    hidden, heads, head_dim = 1408, 16, 88
    per_rank = heads // TP
    shard = per_rank * head_dim
    torch.manual_seed(0)
    qkv_w = torch.randn(3 * hidden, hidden)
    qkv_b = torch.randn(3 * hidden)
    w_loader = loaders.vision_qkv_weight_loader(hidden, per_rank, head_dim, TP)
    b_loader = loaders.vision_qkv_bias_loader(hidden, per_rank, head_dim, TP)
    w_shards = [w_loader.transform([qkv_w], r) for r in range(TP)]
    b_shards = [b_loader.transform([qkv_b], r) for r in range(TP)]
    assert tuple(w_shards[0].shape) == (hidden, 3 * shard)
    for part in range(3):
        rows = slice(part * hidden, (part + 1) * hidden)
        cols = slice(part * shard, (part + 1) * shard)
        assert torch.equal(
            torch.cat([s[:, cols] for s in w_shards], dim=1), qkv_w[rows].T
        )
        assert torch.equal(torch.cat([s[cols] for s in b_shards]), qkv_b[rows])

    # The text q/k/v biases fuse into [q_r | k_r | v_r] on each rank.
    text_hidden, text_shard = 2560, 2 * 80
    q, k, v = (torch.randn(text_hidden) for _ in range(3))
    fused = loaders.fused_qkv_bias_loader(text_shard, text_shard, TP)
    parts = [fused.transform([q, k, v], r) for r in range(TP)]
    for i, full in enumerate((q, k, v)):
        cols = slice(i * text_shard, (i + 1) * text_shard)
        assert torch.equal(torch.cat([p[cols] for p in parts]), full)
    with pytest.raises(ValueError, match="slices"):
        fused.transform([q, k], 0)

    # The packed patch weight gives the Conv2d(kernel=stride=14) result.
    conv_w = torch.randn(hidden, 3, 14, 14)
    packed = loaders.patch_embedding_weight_loader().transform([conv_w], 3)
    pixels = torch.randn(1, 3, 28, 28)
    expected = torch.nn.functional.conv2d(pixels, conv_w, stride=14)
    patches = (
        pixels.view(1, 3, 2, 14, 2, 14).permute(0, 2, 4, 1, 3, 5).reshape(1, 4, 588)
    )
    torch.testing.assert_close(
        patches @ packed, expected.flatten(2).transpose(1, 2), rtol=1e-4, atol=1e-4
    )


# =============================================================================
# 7. Encoder runs of embed_multimodal
# =============================================================================


class _RecordingEncoder(nn.Module):
    """Stand-in for the image encoder that records each run."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.runs = []

    def forward(self, pixel_values, encoder_cache_buffer, write_block_ids):
        self.runs.append((pixel_values.clone(), write_block_ids.clone()))
        return encoder_cache_buffer


def test_embed_multimodal_splits_images_into_bucket_runs():
    """Three images with buckets of 1 and 2 images run as 2 + 1 images."""
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    model_module = _local_src.load("model")
    config = _config.Blip2Config.from_configs(
        _reference.PINNED_CONFIG,
        encoder_neuron_config=_encoder_config(num_encoder_input_buckets=[32, 64]),
    )
    model = model_module.Blip2ForConditionalGeneration.__new__(
        model_module.Blip2ForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.config = config
    model.visual = _RecordingEncoder()
    cache = EncoderCacheBlocks(num_blocks=6, block_size=32, fat_dim=8)

    pixels = (
        torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1).expand(3, 3, 224, 224)
    )
    model.embed_multimodal(
        pixel_values=pixels, encoder_cache=cache, mm_hashes=["a", "b", "c"]
    )
    blocks = {h: cache.get_block_ids(h) for h in "abc"}
    assert all(len(b) == 1 for b in blocks.values())
    first, second = model.visual.runs
    assert first[1].tolist() == [blocks["a"][0], blocks["b"][0]]
    # The last image fills the 1-image bucket. No pad image.
    assert second[1].tolist() == [blocks["c"][0]]
    assert first[0].dtype == torch.bfloat16
    assert first[0][:, 0, 0, 0].tolist() == [0.0, 1.0]
    assert second[0][:, 0, 0, 0].tolist() == [2.0]

    # One image with only a 2-image bucket: the pad image writes the scratch block.
    config.vision_config.neuron_config = _encoder_config(num_encoder_input_buckets=[64])
    model.visual = _RecordingEncoder()
    model.embed_multimodal(
        pixel_values=[pixels[0]], encoder_cache=cache, mm_hashes=["d"]
    )
    ((run_pixels, run_blocks),) = model.visual.runs
    assert run_blocks.tolist() == [cache.get_block_ids("d")[0], cache.scratch_block_id]
    assert run_pixels[1].abs().sum() == 0

    with pytest.raises(ValueError, match="mm_hash"):
        model.embed_multimodal(
            pixel_values=pixels, encoder_cache=cache, mm_hashes=["x"]
        )
    with pytest.raises(ValueError, match="image_embeds"):
        model.embed_multimodal(image_embeds=torch.zeros(1), encoder_cache=cache)
