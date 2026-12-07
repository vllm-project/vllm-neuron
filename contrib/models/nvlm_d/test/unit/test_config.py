# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config parsing, factory checks and encoder layout of the NVLM-D contrib model.

CPU only. These tests check:

1. ``NVLMDConfig.from_configs`` maps the pinned ``config.json`` of the
   checkpoint, and the transformers 5 layout (``Qwen2Config`` with
   ``rope_parameters``) of the same values.
2. The dynamic NTK RoPE of the checkpoint gives the default RoPE tables of
   ``text_model.py`` below ``max_position_embeddings``.
3. The factory accepts the tested setup and refuses, with a ``ValueError``,
   each setting that the implementation does not cover.
4. The engine checks refuse a KV cache dtype other than BF16, a model length
   past the exact RoPE range, a chunked prefill without segmented prefill,
   and an image that can have more tiles than the largest encoder bucket.
5. The geometry of the tested setup (TP 64, encoder TP 8 x encoder DP 8) and
   the encoder layout helpers: the encoder runs of several images, the dense
   cache rows of an image, the scratch rows of the pad tiles and the per-row
   attention bounds.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nvlm_d/test/unit -v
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
    name = "contrib_nvlm_d_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("nvlm_d_reference")


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    kwargs = {
        "tp_size": 8,
        "num_encoder_input_buckets": [9216],
        "encoder_attention_block_size": 1152,
    }
    kwargs.update(overrides)
    return EncoderNeuronConfig(**kwargs)


def _vllm_config(
    max_model_len=2048, max_num_batched_tokens=2048, cache_dtype="auto", mm=None
):
    """A stand-in for the engine config with the fields the checks read."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            multimodal_config=SimpleNamespace(mm_processor_kwargs=mm),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": {}},
    )


def _check_mapped(config):
    t, v = config.text_config, config.vision_config
    assert (t.hidden_size, t.intermediate_size, t.num_hidden_layers) == (
        8192,
        29568,
        80,
    )
    assert (t.num_attention_heads, t.num_key_value_heads, t.head_dim) == (64, 8, 128)
    assert (t.vocab_size, t.rms_norm_eps, t.rope_theta) == (152064, 1e-6, 1e6)
    assert t.rope_type == "dynamic"
    assert t.default_rope_max_positions == 32768
    assert t.hidden_act == "silu"
    assert not t.use_sliding_window
    assert not t.tie_word_embeddings
    assert t.torch_dtype == torch.bfloat16

    assert (v.hidden_size, v.intermediate_size, v.num_hidden_layers) == (
        3200,
        12800,
        45,
    )
    assert (v.num_attention_heads, v.num_dummy_heads, v.head_dim) == (25, 7, 128)
    assert (v.num_padded_heads, v.padded_dim) == (32, 4096)
    assert (v.image_size, v.patch_size, v.num_patches, v.patch_dim) == (
        448,
        14,
        1024,
        588,
    )
    assert (v.merge_factor, v.tokens_per_tile) == (4, 256)
    assert (v.projector_hidden_size, v.out_hidden_size) == (29568, 8192)
    assert (v.hidden_act, v.norm_type) == ("gelu", "rms_norm")
    assert v.qk_normalization and not v.qkv_bias
    assert (config.ps_version, config.select_layer) == ("v2", -1)
    assert config.image_token_id == _reference.IMAGE_PAD_TOKEN_ID


def test_pinned_config_maps():
    """The pinned config.json gives the NVLM-D-72B geometry."""
    config_module = _local_src.load("config")
    config = config_module.NVLMDConfig.from_configs(_reference.pinned_config())
    _check_mapped(config)


def test_transformers5_config_maps():
    """The config objects of transformers 5 give the same geometry.

    The checkpoint's config class builds ``llm_config`` as a ``Qwen2Config``,
    which keeps the RoPE settings in ``rope_parameters``.
    """
    from transformers import Qwen2Config

    config_module = _local_src.load("config")
    pinned = _reference.pinned_config()
    llm_config = Qwen2Config(**pinned["llm_config"])
    assert llm_config.to_dict()["rope_parameters"]["rope_type"] == "dynamic"
    top = SimpleNamespace(
        **{k: v for k, v in pinned.items() if k not in ("llm_config", "vision_config")}
    )
    top.llm_config = llm_config
    top.vision_config = SimpleNamespace(**pinned["vision_config"])
    _check_mapped(config_module.NVLMDConfig.from_configs(top))


def test_dynamic_rope_equals_default_below_limit():
    """The checkpoint's dynamic NTK RoPE gives the default tables up to 32768.

    The transformers ``Qwen2RotaryEmbedding`` with the checkpoint's
    ``rope_scaling`` (``dynamic``, factor 3) and the default RoPE of
    ``text_model.py`` give the same cos and sin tables for the first 2048
    positions.
    """
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    config_module = _local_src.load("config")
    text_model = _local_src.load("text_model")
    pinned = _reference.pinned_config()
    hf_rope = Qwen2RotaryEmbedding(config=Qwen2Config(**pinned["llm_config"]))
    ours = text_model.NVLMDTextRotaryEmbedding(
        config_module.NVLMDTextConfig.from_hf_config(pinned["llm_config"])
    )
    positions = torch.arange(2048)
    x = torch.zeros(1, 2048, 128)
    hf_cos, hf_sin = hf_rope(x, positions[None, :])
    cos, sin = ours(positions, device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=1e-6)


def test_factory_accepts_tested_setup():
    """The pinned config with the tested encoder config passes every check."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load("factory")
    encoder_config = _encoder_config()
    config = factory.validate_config(
        _reference.pinned_config(), NeuronConfig(), encoder_config
    )
    factory.check_engine_config(
        _vllm_config(),
        _reference.pinned_config(),
        encoder_config,
        rope_limit=config.text_config.default_rope_max_positions,
    )


def _set(path: str, value):
    def change(config: dict) -> dict:
        node = config
        keys = path.split(".")
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
        return config

    return change


_REFUSED_CONFIGS = {
    "quantization_config": _set("quantization_config", {"quant_method": "fp8"}),
    "text_quantization_config": _set(
        "llm_config.quantization_config", {"quant_method": "fp8"}
    ),
    "ps_version_v1": _set("ps_version", "v1"),
    "select_layer": _set("select_layer", -2),
    "rope_yarn": _set("llm_config.rope_scaling", {"type": "yarn", "factor": 4.0}),
    "sliding_window": _set("llm_config.use_sliding_window", True),
    "text_activation": _set("llm_config.hidden_act", "gelu"),
    "tied_embeddings": _set("tie_word_embeddings", True),
    "vision_activation": _set("vision_config.hidden_act", "quick_gelu"),
    "vision_layer_norm": _set("vision_config.norm_type", "layer_norm"),
    "vision_qkv_bias": _set("vision_config.qkv_bias", True),
    "no_qk_norm": _set("vision_config.qk_normalization", False),
    "tile_size": _set("force_image_size", 224),
    "downsample_ratio": _set("downsample_ratio", 0.25),
}


@pytest.mark.parametrize("name", sorted(_REFUSED_CONFIGS))
def test_factory_rejects_unsupported_config(name):
    """Each checkpoint setting outside the implementation raises ValueError."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load("factory")
    config = _REFUSED_CONFIGS[name](_reference.pinned_config())
    with pytest.raises(ValueError):
        factory.validate_config(config, NeuronConfig(), _encoder_config())


_REFUSED_ENGINE_SETTINGS = {
    "quantization": ({"quantization": "fp8"}, {}),
    "no_encoder_config": ({}, None),
    "encoder_only_role": ({}, {"mm_encoder_only": True}),
    "language_only_role": ({}, {"mm_language_model_only": True}),
    "graph_shapes": (
        {},
        {
            "num_encoder_input_buckets": None,
            "encoder_graph_shapes": [(1152, 8)],
        },
    ),
    "block_too_small": ({}, {"encoder_attention_block_size": 1024}),
    "block_not_aligned": ({}, {"encoder_attention_block_size": 1200}),
    "no_buckets": ({}, {"num_encoder_input_buckets": None}),
}


@pytest.mark.parametrize("name", sorted(_REFUSED_ENGINE_SETTINGS))
def test_factory_rejects_unsupported_neuron_config(name):
    """Each Neuron setting outside the implementation raises ValueError."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load("factory")
    text_kwargs, encoder_kwargs = _REFUSED_ENGINE_SETTINGS[name]
    text_config = NeuronConfig()
    for key, value in text_kwargs.items():
        setattr(text_config, key, value)
    encoder_config = (
        None if encoder_kwargs is None else _encoder_config(**encoder_kwargs)
    )
    with pytest.raises(ValueError):
        factory.validate_config(_reference.pinned_config(), text_config, encoder_config)


def test_engine_checks():
    """The engine checks refuse the settings the model code cannot serve."""
    factory = _local_src.load("factory")
    pinned = _reference.pinned_config()
    encoder_config = _encoder_config()

    with pytest.raises(ValueError, match="kv_cache_dtype"):
        factory.check_engine_config(_vllm_config(cache_dtype="fp8"), pinned)
    with pytest.raises(ValueError, match="max_model_len 65536"):
        factory.check_engine_config(
            _vllm_config(max_model_len=65536, max_num_batched_tokens=65536),
            pinned,
            rope_limit=32768,
        )
    # Without segmented prefill a prompt must prefill in one step.
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory.check_prefill_chunking(1024, 2048, segmented_prefill=False)
    factory.check_prefill_chunking(1024, 2048, segmented_prefill=True)
    factory.check_prefill_chunking(2048, 2048, segmented_prefill=False)

    # The checkpoint makes up to 7 tiles of an image. A 4-tile bucket is too
    # small, unless the request settings cap the tiles at 4.
    small = _encoder_config(num_encoder_input_buckets=[4608])
    with pytest.raises(ValueError, match="up to 7 tiles"):
        factory.check_engine_config(_vllm_config(), pinned, small)
    factory.check_engine_config(
        _vllm_config(mm={"max_dynamic_patch": 3}), pinned, small
    )
    # An engine without a model config (a CPU test worker) skips the checks.
    factory.check_engine_config(None, pinned, encoder_config)


def test_max_tiles_per_image():
    """The tile count rule of vLLM's InternVL-family processor."""
    factory = _local_src.load("factory")
    pinned = _reference.pinned_config()
    assert factory.max_tiles_per_image(pinned, None) == 7
    assert factory.max_tiles_per_image(pinned, {"max_dynamic_patch": 1}) == 1
    assert factory.max_tiles_per_image(pinned, {"use_thumbnail": False}) == 6
    assert factory.max_tiles_per_image(pinned, {"dynamic_image_size": False}) == 1


def test_tested_geometry():
    """TP 64 and encoder TP 8 x encoder DP 8 split the checkpoint evenly."""
    text_model = _local_src.load("text_model")
    vision_encoder = _local_src.load("vision_encoder")
    packing = _local_src.load("packing")

    # 64 Q heads and 8 KV heads: 1 Q head and 1 KV head per rank, and each
    # KV head on 8 ranks.
    assert text_model.attention_head_split(64, 8, 64) == (1, 1, 8)
    assert 29568 % 64 == 0 and 152064 % 64 == 0
    # 32 padded vision heads: 4 per encoder TP rank. The projector's 29568
    # intermediate rows give 3696 rows per rank, in 4 chunks of 924.
    assert 32 % 8 == 0 and 12800 % 8 == 0
    assert vision_encoder.projector_chunk_size(29568 // 8) == 924
    # A tile of 1025 rows pads to 1152. The 9216-row bucket compiles 8 blocks,
    # 1 on each encoder DP rank, which holds the 7 tiles of the largest image.
    assert vision_encoder.padded_block_size(1025) == 1152
    assert packing.blocks_for_bucket(9216, 1152, 8) == 8
    assert packing.select_num_blocks(3, [9216], 1152, 8) == 8
    with pytest.raises(ValueError):
        packing.select_num_blocks(9, [9216], 1152, 8)
    with pytest.raises(ValueError):
        text_model.attention_head_split(64, 8, 48)


def test_encoder_runs_and_cache_rows():
    """Images split into runs; each image fills its cache blocks densely."""
    packing = _local_src.load("packing")

    assert packing.encoder_runs([3, 7, 1], 8) == [[0], [1, 2]]
    assert packing.encoder_runs([1, 1, 1], 8) == [[0, 1, 2]]
    with pytest.raises(ValueError):
        packing.encoder_runs([9], 8)

    # The contrib cache block holds 1152 rows: a 3-tile image (768 rows) uses
    # one block, a 7-tile image (1792 rows) uses two.
    assert packing.dense_tokens_per_block(768, 1152) == [768]
    assert packing.dense_tokens_per_block(1792, 1152) == [1152, 640]
    rows = packing.image_cache_rows([4, 2], 1792, 1152)
    assert rows[:1152].tolist() == list(range(4 * 1152, 5 * 1152))
    assert rows[1152:].tolist() == list(range(2 * 1152, 2 * 1152 + 640))
    with pytest.raises(ValueError):
        packing.image_cache_rows([4], 1792, 1152)

    # Two images of a run, then the rows of the pad tiles in the scratch block.
    first = packing.image_cache_rows([0], 8, 1152)
    second = packing.image_cache_rows([1], 4, 1152)
    write = packing.build_write_indices([first, second], 3, 4, 4, 1152, 9)
    assert write.shape == (16,)
    assert write[:8].tolist() == list(range(8))
    assert write[8:12].tolist() == list(range(1152, 1156))
    assert write[12:].tolist() == list(range(9 * 1152, 9 * 1152 + 4))
    with pytest.raises(ValueError):
        packing.build_write_indices([first], 3, 4, 4, 1152, 9)


def test_tile_bounds():
    """Each real row attends its own tile; pad rows and pad blocks attend nothing."""
    packing = _local_src.load("packing")
    bound_min, bound_max = packing.build_tile_bounds(2, 4, 128, 17)
    assert bound_min.shape == bound_max.shape == (4, 128, 1)
    assert torch.all(bound_min == 0)
    assert torch.all(bound_max[:2, :17] == 17)
    assert torch.all(bound_max[:2, 17:] == 0)
    assert torch.all(bound_max[2:] == 0)
    with pytest.raises(ValueError):
        packing.build_tile_bounds(1, 1, 16, 17)
