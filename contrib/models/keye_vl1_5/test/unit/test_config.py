# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Keye-VL-1.5 contrib model. CPU only.

1. ``test_pinned_config_maps``: the ``config.json`` of the pinned revision
   maps to the text and vision configs, from a dict, a path and a
   ``PretrainedConfig``.
2. ``test_transformers5_rope_layout``: the same RoPE values from the
   ``rope_parameters`` form that transformers 5 can write.
3. ``test_factory_accepts_tested_setup``: the setup of the integration test
   passes the factory checks.
4. ``test_factory_rejects_unsupported_config``: each configuration that the
   code does not implement raises a ``ValueError``.
5. ``test_tp_head_layout``: the TP degrees that divide the heads, the
   intermediate size and the vocabulary pass, and the others raise.
6. ``test_engine_config_checks``: a chunked prefill without segmented
   prefill, an FP8 KV cache and an engine that accepts video raise.
7. ``test_vision_geometry``: the vision MLP shard pads to 640 columns at
   vision TP 8 and runs as one kernel call, and as two calls at TP 1.

The tests read ``config.json`` of the pinned revision from
``KEYE_VL1_5_CHECKPOINT_PATH`` when it is set, and from the HuggingFace Hub
otherwise.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/keye_vl1_5/test/unit -v
"""

import copy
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
    name = "contrib_keye_vl1_5_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("keye_vl1_5_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_loaders = _local_src.load("weight_loaders")

TP = 8


@pytest.fixture(scope="module")
def pinned_config() -> dict:
    return _reference.read_config()


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    kwargs = dict(
        num_encoder_input_buckets=[1024], encoder_attention_block_size=1024, tp_size=TP
    )
    kwargs.update(overrides)
    return EncoderNeuronConfig(**kwargs)


def _check_pinned(cfg):
    tc, vc = cfg.text_config, cfg.vision_config
    assert (tc.hidden_size, tc.intermediate_size, tc.num_hidden_layers) == (
        4096,
        12288,
        36,
    )
    assert (tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim) == (32, 8, 128)
    assert tc.vocab_size == 151936
    assert tc.rope_theta == 8_000_000.0 and tc.mrope_section == [16, 24, 24]
    assert tc.rms_norm_eps == 1e-6 and tc.hidden_act == "silu"
    assert tc.torch_dtype == torch.bfloat16
    assert tc.tie_word_embeddings is False and cfg.tie_word_embeddings is False
    assert tc.max_position_embeddings == 131072
    assert (vc.hidden_size, vc.depth, vc.num_heads, vc.head_dim) == (1152, 27, 16, 72)
    assert (vc.intermediate_size, vc.patch_size, vc.spatial_merge_size) == (4304, 14, 2)
    assert vc.num_position_embeddings == 27 * 27 and vc.num_grid_per_side == 27
    # The image patches have one frame, although vision_config gives 2.
    assert vc.temporal_patch_size == 1 and vc.patch_dim == 3 * 14 * 14
    assert vc.out_hidden_size == 4096 and vc.rope_theta == 10000.0
    assert vc.hidden_act == "gelu_pytorch_tanh"
    assert (cfg.image_token_id, cfg.video_token_id) == (151655, 151656)
    assert (cfg.vision_start_token_id, cfg.vision_end_token_id) == (151652, 151653)
    assert cfg.has_learnable_position_embedding is True


def test_pinned_config_maps(pinned_config):
    from transformers import PretrainedConfig

    assert pinned_config["architectures"] == [_reference.ARCHITECTURE]
    _check_pinned(_config.KeyeVL1_5Config.from_configs(pinned_config))
    _check_pinned(
        _config.KeyeVL1_5Config.from_configs(_reference.checkpoint_file("config.json"))
    )
    hf = PretrainedConfig(**copy.deepcopy(pinned_config))
    _check_pinned(_config.KeyeVL1_5Config.from_configs(hf))


def test_transformers5_rope_layout(pinned_config):
    config = copy.deepcopy(pinned_config)
    theta = config.pop("rope_theta")
    section = config.pop("rope_scaling")["mrope_section"]
    config["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": theta,
        "mrope_section": section,
    }
    _check_pinned(_config.KeyeVL1_5Config.from_configs(config))


def test_factory_accepts_tested_setup(pinned_config):
    from vllm_neuron.model.neuron_config import NeuronConfig

    _factory.validate_config(
        pinned_config, NeuronConfig(), _encoder_config(), tp_degree=TP
    )


def _with(path: str, value):
    """Return a copy of the pinned config with one (dotted) field changed."""
    config = _reference.read_config()
    node = config
    *parents, leaf = path.split(".")
    for key in parents:
        node = node[key]
    node[leaf] = value
    return config


@pytest.mark.parametrize(
    "hf_config, quantization, encoder, match",
    [
        ("pinned", "fp8", "tested", "Quantization 'fp8'"),
        (("quantization_config", {"quant_method": "fp8"}), None, "tested", "quantized"),
        (("torch_dtype", "float32"), None, "tested", "BF16 checkpoint"),
        (("use_sliding_window", True), None, "tested", "sliding-window"),
        (("attention_bias", True), None, "tested", "attention_bias"),
        (("hidden_act", "gelu"), None, "tested", "hidden_act 'gelu'"),
        (
            ("rope_scaling", {"type": "yarn", "mrope_section": [16, 24, 24]}),
            None,
            "tested",
            "RoPE type 'yarn'",
        ),
        (
            ("rope_scaling", {"type": "mrope", "mrope_section": [16, 24, 16]}),
            None,
            "tested",
            "does not cover head_dim",
        ),
        (("vision_config.hidden_act", "gelu"), None, "tested", "vision hidden_act"),
        (
            ("vision_config.has_learnable_position_embedding", False),
            None,
            "tested",
            "has_learnable_position_embedding",
        ),
        ("pinned", None, None, "needs encoder_neuron_config"),
        ("pinned", None, {"mm_encoder_only": True}, "one engine"),
        ("pinned", None, {"encoder_attention_block_size": 1026}, "merge unit"),
    ],
)
def test_factory_rejects_unsupported_config(hf_config, quantization, encoder, match):
    from vllm_neuron.model.neuron_config import NeuronConfig

    config = _reference.read_config() if hf_config == "pinned" else _with(*hf_config)
    neuron_config = NeuronConfig()
    neuron_config.quantization = quantization
    if encoder == "tested":
        encoder = _encoder_config()
    elif encoder is not None:
        encoder = _encoder_config(**encoder)
    with pytest.raises(ValueError, match=match):
        _factory.validate_config(config, neuron_config, encoder, tp_degree=TP)


@pytest.mark.parametrize(
    "tp, ok",
    [(1, True), (2, True), (4, True), (8, True), (16, True), (3, False), (6, False)],
)
def test_tp_head_layout(pinned_config, tp, ok):
    from vllm_neuron.model.neuron_config import NeuronConfig

    args = (pinned_config, NeuronConfig(), _encoder_config())
    if ok:
        _factory.validate_config(*args, tp_degree=tp)
    else:
        with pytest.raises(ValueError, match="does not divide"):
            _factory.validate_config(*args, tp_degree=tp)


def _vllm_config(
    max_batched=2048, max_len=2048, cache_dtype="auto", video=0, extra=None
):
    neuron_config = dict(extra or {})
    limits = {"image": 1, "video": video}
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            max_model_len=max_len,
            multimodal_config=SimpleNamespace(get_limit_per_prompt=limits.__getitem__),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
        additional_config={"neuron_config": neuron_config},
    )


def test_engine_config_checks():
    _factory.check_engine_config(None)
    _factory.check_engine_config(_vllm_config())
    # Segmented prefill on (explicit buckets, or the default for a chunked
    # prefill): a chunk attends to the cached context.
    _factory.check_engine_config(
        _vllm_config(
            max_batched=1024,
            max_len=4096,
            extra={"kv_segment_size_buckets": [1024]},
        )
    )
    _factory.check_engine_config(_vllm_config(max_batched=1024, max_len=4096))
    # Segmented prefill off: a chunked prefill raises.
    _factory.check_prefill_chunking(2048, 2048, False)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(1024, 4096, False)
    with pytest.raises(ValueError, match="bfloat16"):
        _factory.check_engine_config(_vllm_config(cache_dtype="fp8_e4m3"))
    with pytest.raises(ValueError, match="image inputs only"):
        _factory.check_engine_config(_vllm_config(video=1))


def test_vision_geometry():
    # 4304 / 8 = 538 columns pad to 640 and run as one NF.mlp call.
    assert _loaders.padded_intermediate_size(4304 // TP) == 640
    assert _loaders.mlp_intermediate_chunks(640) == [(0, 640)]
    # At vision TP 1, 4304 pads to 4352: more than the 4096 columns of one
    # prefill kernel call, so two calls of 2176.
    assert _loaders.padded_intermediate_size(4304) == 4352
    assert _loaders.mlp_intermediate_chunks(4352) == [(0, 2176), (2176, 4352)]
    limit = _loaders.MLP_MAX_INTERMEDIATE_PER_CALL
    for size in range(128, 3 * limit + 1, 128):
        chunks = _loaders.mlp_intermediate_chunks(size)
        assert chunks[0][0] == 0 and chunks[-1][1] == size
        assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
        assert all((e - s) % 128 == 0 and 0 < e - s <= limit for s, e in chunks)
    with pytest.raises(ValueError, match="multiple of 128"):
        _loaders.mlp_intermediate_chunks(538)
