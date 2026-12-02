# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing and factory checks of the H2OVL-Mississippi contrib model. CPU only.

These tests check:

1. ``H2OVLChatConfig.from_configs`` maps the pinned ``config.json`` of the
   checkpoint, and the transformers 5 layout (``rope_parameters``, ``dtype``)
   of the same values.
2. The config classes and the factory accept the tested setup and refuse,
   with a ``ValueError``, each setting that the implementation does not
   cover.
3. The engine checks refuse a chunked prefill without segmented prefill, a
   KV cache dtype other than BF16, and an image that can have more tiles than
   the largest encoder bucket. The tile bound is checked against vLLM's own
   H2OVL tiling over many image sizes.
4. The encoder bucket selection and the split of the images of one call into
   encoder runs.
5. The encoder DP groups of the integration test's layout (TP 16, encoder
   TP 4 x DP 4) pass the plugin's Trn2 group-shape check at its LNC degree.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/h2ovl_chat/test/unit -v
"""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_h2ovl_chat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("h2ovl_chat_reference")


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    kwargs = {
        "tp_size": 4,
        "dp_size": 4,
        "num_encoder_input_buckets": [16384],
        "encoder_attention_block_size": 1024,
    }
    kwargs.update(overrides)
    return EncoderNeuronConfig(**kwargs)


def test_pinned_config_maps():
    """The pinned config.json gives the h2ovl-mississippi-2b geometry."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_module = _local_src.load("config")
    text_nc, vision_nc = NeuronConfig(), _encoder_config()
    config = config_module.H2OVLChatConfig.from_configs(
        _reference.pinned_config(), text_nc, vision_nc
    )
    t, v = config.text_config, config.vision_config

    assert (t.hidden_size, t.intermediate_size, t.num_hidden_layers) == (2560, 6912, 24)
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (32, 8, 80)
    assert (t.vocab_size, t.max_position_embeddings) == (32010, 8192)
    assert (t.rope_theta, t.rms_norm_eps, t.torch_dtype) == (
        10000,
        1e-05,
        torch.bfloat16,
    )
    assert not t.tie_word_embeddings
    assert t.neuron_config is text_nc

    assert (v.hidden_size, v.intermediate_size, v.num_hidden_layers) == (1024, 4096, 24)
    assert (v.num_attention_heads, v.head_dim, v.layer_norm_eps) == (16, 64, 1e-06)
    assert (v.image_size, v.patch_size, v.num_patches, v.patch_dim) == (
        448,
        14,
        1024,
        588,
    )
    assert v.neuron_config is vision_nc

    assert (config.merge_size, config.merge_factor, config.num_image_token) == (
        2,
        4,
        256,
    )
    assert (config.image_token_id, config.use_msac) == (32002, True)
    assert config_module.PADDED_HEAD_DIM == 128


def test_transformers5_layout_maps_the_same():
    """``rope_parameters`` and ``dtype`` (transformers 5) give the same config."""
    config_module = _local_src.load("config")
    hf = _reference.pinned_config()
    llm = hf["llm_config"]
    llm["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": llm.pop("rope_theta"),
    }
    llm["dtype"] = llm.pop("torch_dtype")
    hf["vision_config"]["dtype"] = hf["vision_config"].pop("torch_dtype")

    config = config_module.H2OVLChatConfig.from_configs(hf)
    baseline = config_module.H2OVLChatConfig.from_configs(_reference.pinned_config())
    assert config.text_config.rope_theta == baseline.text_config.rope_theta == 10000
    assert config.text_config.torch_dtype == torch.bfloat16
    assert config.text_config == baseline.text_config
    assert config.vision_config == baseline.vision_config


def _set(config: dict, path: str, value):
    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


@pytest.mark.parametrize(
    "path, value, match",
    [
        ("llm_config.hidden_act", "gelu", "hidden_act"),
        ("llm_config.sliding_window", 4096, "sliding_window"),
        (
            "llm_config.rope_scaling",
            {"rope_type": "linear", "factor": 2.0},
            "default RoPE",
        ),
        ("llm_config.head_dim", 160, "head_dim"),
        ("vision_config.norm_type", "rms_norm", "norm_type"),
        ("vision_config.qk_normalization", True, "qk_normalization"),
        ("vision_config.qkv_bias", False, "qkv_bias"),
        ("vision_config.hidden_act", "relu", "hidden_act"),
        ("ps_version", "v1", "ps_version"),
        ("select_layer", -4, "select_layer"),
        ("downsample_ratio", 0.4, "downsample_ratio"),
        ("force_image_size", 336, "force_image_size"),
    ],
)
def test_config_rejects_unsupported(path, value, match):
    """Each setting that the implementation does not cover gives a ValueError."""
    config_module = _local_src.load("config")
    hf = _reference.pinned_config()
    _set(hf, path, value)
    with pytest.raises(ValueError, match=match):
        config_module.H2OVLChatConfig.from_configs(hf)


def test_factory_accepts_tested_setup(monkeypatch):
    """The factory checks pass the tested setup and build the model of model.py."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    model_module = _local_src.load("model")
    built = []

    def fake_from_configs(hf_config, text_neuron_config, encoder_neuron_config):
        built.append((hf_config, text_neuron_config, encoder_neuron_config))
        return "model"

    monkeypatch.setattr(
        model_module.H2OVLChatModel, "from_configs", staticmethod(fake_from_configs)
    )
    hf, text_nc, enc = _reference.pinned_config(), NeuronConfig(), _encoder_config()
    out = factory_module.H2OVLChatModel.from_configs(hf, text_nc, enc)
    assert out == "model"
    assert built == [(hf, text_nc, enc)]


@pytest.mark.parametrize(
    "case, match",
    [
        ("quantization", "Quantization"),
        ("quantization_config", "quantized checkpoints"),
        ("no_encoder_config", "encoder_neuron_config"),
        ("encoder_only", "mm_encoder_only"),
        ("language_only", "mm_encoder_only"),
        ("block_size", "encoder_attention_block_size"),
        ("bucket", "multiple of 1024"),
        ("tile_size", "1024 patches"),
    ],
)
def test_factory_rejects_unsupported_config(case, match):
    """The factory refuses each setting that the model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load("factory").H2OVLChatModel
    hf, text_nc, enc = _reference.pinned_config(), NeuronConfig(), _encoder_config()
    if case == "quantization":
        text_nc.quantization = "fp8"
    elif case == "quantization_config":
        hf["quantization_config"] = {"quant_method": "fp8"}
    elif case == "no_encoder_config":
        enc = None
    elif case == "encoder_only":
        enc = _encoder_config(mm_encoder_only=True)
    elif case == "language_only":
        enc = _encoder_config(mm_language_model_only=True)
    elif case == "block_size":
        enc = _encoder_config(
            encoder_attention_block_size=2048, num_encoder_input_buckets=[16384]
        )
    elif case == "bucket":
        enc = _encoder_config(num_encoder_input_buckets=[1536])
    elif case == "tile_size":
        hf["vision_config"]["image_size"] = 336
        hf["force_image_size"] = 336
    with pytest.raises(ValueError, match=match):
        factory._validate_config(hf, text_nc, enc)


def test_prefill_chunking_check():
    """Without segmented prefill a prompt must prefill in one step."""
    check = _local_src.load("factory").check_prefill_chunking
    check(4096, 4096, False)
    check(8192, 4096, False)
    check(1024, 4096, True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(2048, 4096, False)


def _vllm_config(
    max_num_batched_tokens=4096,
    max_model_len=4096,
    cache_dtype="auto",
    mm_processor_kwargs=None,
    neuron_config=None,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            multimodal_config=SimpleNamespace(mm_processor_kwargs=mm_processor_kwargs),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": neuron_config or {}},
    )


def test_engine_config_checks():
    """The engine checks accept the tested engine and refuse what breaks the model."""
    check = _local_src.load("factory").check_engine_config
    hf = _reference.pinned_config()
    check(None, hf, _encoder_config())
    check(_vllm_config(), hf, _encoder_config())

    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(_vllm_config(cache_dtype="fp8"), hf, _encoder_config())
    # A 2048-token budget under a 4096-token model length turns on segmented
    # prefill by default, so the chunked prefill attends to the cached chunks.
    check(_vllm_config(max_num_batched_tokens=2048), hf, _encoder_config())
    # A budget that is not a segment size leaves segmented prefill off, and a
    # chunked prefill would not see the earlier chunks.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(_vllm_config(max_num_batched_tokens=3000), hf, _encoder_config())
    # A 13-tile image does not fit an 8-tile bucket.
    with pytest.raises(ValueError, match="up to 13 tiles"):
        check(
            _vllm_config(),
            hf,
            _encoder_config(num_encoder_input_buckets=[8192]),
        )
    # Without MSAC, an image has at most 7 tiles, which fit the 8-tile bucket.
    check(
        _vllm_config(mm_processor_kwargs={"use_msac": False}),
        hf,
        _encoder_config(num_encoder_input_buckets=[8192]),
    )


def _vllm_tile_count(width: int, height: int, config: dict, use_msac: bool) -> int:
    """Return the tile count of vLLM's H2OVL processor for one image size."""
    from vllm.transformers_utils.processors.h2ovl import (
        calculate_h2ovl_targets,
        get_h2ovl_target_ratios,
    )

    size = config["vision_config"]["image_size"]
    max_num = config["max_dynamic_patch"]
    if not use_msac:
        ratios = get_h2ovl_target_ratios(
            config["min_dynamic_patch"], max_num, prior_aspect_ratio=None
        )
        blocks, _, _, _ = calculate_h2ovl_targets(
            orig_width=width,
            orig_height=height,
            target_ratios=ratios,
            image_size=size,
            use_thumbnail=config["use_thumbnail"],
        )
        return blocks
    ratios_1 = get_h2ovl_target_ratios(1, max_num, prior_aspect_ratio=None)
    blocks_1, _, _, aspect_1 = calculate_h2ovl_targets(
        orig_width=width,
        orig_height=height,
        target_ratios=ratios_1,
        image_size=size,
        use_thumbnail=True,
    )
    ratios_2 = get_h2ovl_target_ratios(3, max_num, prior_aspect_ratio=aspect_1)
    blocks_2, _, _, _ = calculate_h2ovl_targets(
        orig_width=width,
        orig_height=height,
        target_ratios=ratios_2,
        image_size=size,
        use_thumbnail=True,
    )
    return blocks_1 + blocks_2 - 1


@pytest.mark.parametrize("use_msac", [True, False])
def test_tile_bound_matches_vllm_processor(use_msac):
    """The tile bound of the factory is the largest tile count of vLLM's tiling."""
    factory_module = _local_src.load("factory")
    hf = _reference.pinned_config()
    bound = factory_module.max_tiles_per_image(hf, {"use_msac": use_msac})
    sizes = [(w, h) for w in range(64, 4097, 96) for h in range(64, 4097, 96)]
    counts = [_vllm_tile_count(w, h, hf, use_msac) for w, h in sizes]
    assert max(counts) == bound == (13 if use_msac else 7)
    # The 448x448 picture of the integration test has 5 tiles with MSAC.
    if use_msac:
        assert _vllm_tile_count(448, 448, hf, True) == 5


def test_encoder_bucket_selection_and_runs():
    """A bucket holds whole tiles, padded to the encoder DP degree."""
    model_module = _local_src.load("model")
    enc = _encoder_config()
    assert model_module.select_encoder_tiles(5, enc) == 16
    assert model_module.select_encoder_tiles(16, enc) == 16
    with pytest.raises(ValueError, match="more than the largest encoder bucket"):
        model_module.select_encoder_tiles(17, enc)
    two = _encoder_config(num_encoder_input_buckets=[4096, 16384])
    assert model_module.select_encoder_tiles(3, two) == 4
    assert model_module.select_encoder_tiles(5, two) == 16

    runs = model_module.encoder_runs
    assert runs([5, 7, 5], 16) == [[0, 1], [2]]
    assert runs([13], 16) == [[0]]
    with pytest.raises(ValueError, match="largest encoder bucket holds 16"):
        runs([5, 17], 16)


def _integration_test_module():
    """Load ``test/integration/test_model.py`` by file location, for its settings."""
    name = "contrib_h2ovl_chat_integration_test_model"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "integration"
        spec = importlib.util.spec_from_file_location(name, path / "test_model.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_encoder_dp_groups_fit_the_tested_lnc():
    """The encoder DP groups of the integration test have a shape Trn2 accepts.

    At TP 16, encoder TP 4 x DP 4 gives the encoder DP groups ``[0, 4, 8, 12]``,
    ``[1, 5, 9, 13]``, ... (rank stride 4). vLLM Neuron refuses that shape at
    LNC 1, where it spans two devices of 8 logical cores, and accepts it at
    LNC 2, where it puts one rank on each of 4 devices. The test runs the
    group builder and the shape check of the plugin on the integration test's
    settings, so a change of the LNC degree or of the encoder layout that the
    workers would refuse fails here on CPU.
    """
    from vllm_neuron.parallel.neuron_parallel_state import (
        _build_dp_column_group_ranks,
        _trn2_group_shape_is_supported,
    )

    settings = _integration_test_module()
    encoder = settings.ENCODER_NEURON_CONFIG
    world_size = settings.TENSOR_PARALLEL_SIZE
    assert encoder["tp_size"] * encoder["dp_size"] == world_size
    groups = _build_dp_column_group_ranks(
        world_size, encoder["tp_size"], encoder["dp_size"]
    )
    assert groups[0] == [0, 4, 8, 12]
    assert len(groups) == encoder["tp_size"]

    assert settings.LOGICAL_NC_CONFIG == 2
    for ranks in groups:
        assert _trn2_group_shape_is_supported(sorted(ranks), 2)
        assert not _trn2_group_shape_is_supported(sorted(ranks), 1)
