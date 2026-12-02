# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing and factory checks of the Skywork-R1V contrib model. CPU only.

These tests check:

1. ``SkyworkR1VConfig.from_configs`` maps the pinned ``config.json`` of the
   checkpoint, and the transformers 5 layout (``rope_parameters``, ``dtype``)
   of the same values.
2. The factory accepts the tested setup and refuses, with a ``ValueError``,
   each setting that the implementation does not cover.
3. The engine checks refuse a chunked prefill without segmented prefill, a
   KV cache dtype other than BF16, and an image that can have more tiles than
   the largest encoder bucket. The encoder splits the images of one call into
   runs that fit the largest bucket.
4. The vision geometry: the 25 heads pad to 32 at TP 8, and a tile of 1025
   rows pads to 1152 rows.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/skywork_r1v/test/unit -v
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
    name = "contrib_skywork_r1v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("skywork_r1v_reference")


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    kwargs = {
        "tp_size": 8,
        "num_encoder_input_buckets": [1024],
        "encoder_attention_block_size": 1024,
    }
    kwargs.update(overrides)
    return EncoderNeuronConfig(**kwargs)


def test_pinned_config_maps():
    """The pinned config.json gives the Skywork-R1V-38B geometry."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_module = _local_src.load("config")
    text_nc, vision_nc = NeuronConfig(), _encoder_config()
    config = config_module.SkyworkR1VConfig.from_configs(
        _reference.pinned_config(), text_nc, vision_nc
    )
    t, v = config.text_config, config.vision_config

    assert (t.hidden_size, t.intermediate_size, t.num_hidden_layers) == (
        5120,
        27648,
        64,
    )
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (40, 8, 128)
    assert (t.vocab_size, t.rms_norm_eps, t.rope_theta) == (152064, 1e-5, 1e6)
    assert t.rope_scaling is None
    assert t.use_sliding_window is False
    assert t.tie_word_embeddings is False and config.tie_word_embeddings is False
    assert t.torch_dtype == torch.bfloat16
    assert t.neuron_config is text_nc

    assert (v.hidden_size, v.intermediate_size, v.num_hidden_layers) == (
        3200,
        12800,
        45,
    )
    assert (v.num_attention_heads, v.head_dim) == (25, 128)
    assert (v.image_size, v.patch_size, v.grid_size, v.num_patches) == (
        448,
        14,
        32,
        1024,
    )
    assert (v.downsample_ratio, v.ps_version, v.select_layer) == (0.5, "v2", -1)
    assert (v.merge_unit, v.tokens_per_tile) == (4, _reference.TOKENS_PER_TILE)
    assert v.llm_hidden_size == t.hidden_size
    assert v.qk_normalization is True and v.qkv_bias is False
    assert v.neuron_config is vision_nc


def test_transformers5_config_layout():
    """rope_parameters and a dtype string give the same text config."""
    config_module = _local_src.load("config")
    raw = _reference.pinned_config()
    llm = raw["llm_config"]
    llm["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": llm.pop("rope_theta"),
    }
    llm["dtype"] = llm.pop("torch_dtype")
    t = config_module.SkyworkR1VConfig.from_configs(raw).text_config
    assert t.rope_theta == 1e6
    assert t.rope_scaling is None
    assert t.torch_dtype == torch.bfloat16

    # A RoPE type other than the default reaches rope_scaling, which the
    # factory refuses.
    llm["rope_parameters"] = {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}
    t = config_module.SkyworkR1VConfig.from_configs(raw).text_config
    assert t.rope_scaling["rope_type"] == "yarn"


def test_factory_accepts_tested_setup():
    """The factory checks pass for the configuration of the integration test."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().SkyworkR1VChatModel
    factory._validate_config(
        _reference.pinned_config(), NeuronConfig(), _encoder_config()
    )
    factory._validate_config(
        SimpleNamespace(**_reference.pinned_config()),
        NeuronConfig(quantization="bf16"),
        _encoder_config(num_encoder_input_buckets=[1024, 2048]),
    )


def _with(path: str, value):
    """Return the pinned config with one (possibly nested) field set."""
    config = _reference.pinned_config()
    target = config
    *parents, leaf = path.split(".")
    for key in parents:
        target = target[key]
    target[leaf] = value
    return config


@pytest.mark.parametrize(
    "hf_config, text_kwargs, encoder_kwargs, match",
    [
        (None, {"quantization": "fp8"}, {}, "Quantization 'fp8'"),
        (_with("quantization_config", {"quant_method": "awq"}), {}, {}, "quantized"),
        (_with("select_layer", -4), {}, {}, "select_layer -4"),
        (_with("ps_version", "v1"), {}, {}, "ps_version 'v1'"),
        (_with("force_image_size", 224), {}, {}, "256 patches"),
        (_with("llm_config.use_sliding_window", True), {}, {}, "sliding-window"),
        (
            _with("llm_config.rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
            {},
            {},
            "RoPE type 'yarn'",
        ),
        (_with("llm_config.hidden_act", "gelu"), {}, {}, "text hidden_act"),
        (_with("vision_config.norm_type", "layer_norm"), {}, {}, "norm_type"),
        (_with("vision_config.qkv_bias", True), {}, {}, "qkv_bias"),
        (None, {}, None, "needs encoder_neuron_config"),
        (None, {}, {"mm_encoder_only": True}, "one engine"),
        (None, {}, {"mm_language_model_only": True}, "one engine"),
        (None, {}, {"encoder_attention_block_size": 512}, "needs 1024"),
        (None, {}, {"num_encoder_input_buckets": [1536]}, "Encoder bucket 1536"),
    ],
)
def test_factory_rejects_unsupported_config(
    hf_config, text_kwargs, encoder_kwargs, match
):
    """Each unsupported setting stops the build with a clear error."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().SkyworkR1VChatModel
    hf_config = hf_config or _reference.pinned_config()
    encoder = None if encoder_kwargs is None else _encoder_config(**encoder_kwargs)
    with pytest.raises(ValueError, match=match):
        factory._validate_config(hf_config, NeuronConfig(**text_kwargs), encoder)


def _vllm_config(
    max_num_batched_tokens: int,
    max_model_len: int,
    neuron_config: dict | None = None,
    cache_dtype: str = "auto",
    mm_processor_kwargs: dict | None = None,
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
    """A chunked prefill needs segmented prefill, and the KV cache is BF16."""
    factory_module = _local_src.load("factory")
    check = factory_module.check_engine_config

    # No engine (a unit test that builds the model directly).
    check(None)
    # One-step prefill, the setup of the integration test.
    check(_vllm_config(2048, 2048))
    # A supported segment size below the model length turns segmented prefill
    # on by default, and so do explicit segment buckets.
    check(_vllm_config(1024, 4096))
    check(_vllm_config(1000, 4096, {"kv_segment_size_buckets": [1024]}))

    # 1000 is not a supported segment size, so segmented prefill stays off.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(_vllm_config(1000, 4096))
    # An FP8 KV cache is refused before the prefill check.
    with pytest.raises(ValueError, match="kv_cache_dtype='fp8'"):
        check(_vllm_config(2048, 2048, cache_dtype="fp8"))

    factory_module.check_prefill_chunking(2048, 2048, False)
    factory_module.check_prefill_chunking(1024, 2048, True)
    with pytest.raises(ValueError, match="1024.*2048"):
        factory_module.check_prefill_chunking(1024, 2048, False)


def test_vision_geometry():
    """The encoder pads 25 heads to 32 at TP 8 and 1025 rows to 1152."""
    vision = _local_src.load("vision_encoder")
    assert vision.padded_num_heads(25, 8) == 32
    assert vision.padded_num_heads(25, 1) == 25
    assert vision.padded_num_heads(5, 2) == 6
    assert vision.padded_seq_len(32 * 32 + 1) == 1152
    assert vision.padded_seq_len(4 * 4 + 1) == 128


def test_image_tiles_fit_encoder_bucket():
    """The engine start refuses images that a 1024-patch bucket cannot hold."""
    factory_module = _local_src.load("factory")
    tiles = factory_module.max_tiles_per_image
    config = _reference.pinned_config()
    # The checkpoint default: up to 6 tiles plus a thumbnail tile.
    assert tiles(config, None) == 7
    assert tiles(config, {"max_dynamic_patch": 1}) == 1
    assert tiles(config, {"max_dynamic_patch": 2}) == 3
    assert tiles(config, {"dynamic_image_size": False}) == 1

    check = factory_module.check_engine_config
    one_tile = _vllm_config(2048, 2048, mm_processor_kwargs={"max_dynamic_patch": 1})
    check(one_tile, config, _encoder_config())
    with pytest.raises(ValueError, match="up to 7 tiles"):
        check(_vllm_config(2048, 2048), config, _encoder_config())
    # A bucket of 7 tiles holds the default.
    check(
        _vllm_config(2048, 2048),
        config,
        _encoder_config(num_encoder_input_buckets=[7 * 1024]),
    )


def test_encoder_runs_fit_largest_bucket():
    """Images go to encoder runs in order, each within the largest bucket."""
    model_module = _local_src.load("model")
    runs = model_module.encoder_runs
    assert runs([1, 1, 1], 2) == [[0, 1], [2]]
    assert runs([1], 1) == [[0]]
    assert runs([2, 1, 1, 3], 3) == [[0, 1], [2], [3]]
    with pytest.raises(ValueError, match="An image has 3 tiles"):
        runs([1, 3], 2)
    assert (
        model_module.max_encoder_tiles(
            _encoder_config(num_encoder_input_buckets=[1024, 3072])
        )
        == 3
    )
