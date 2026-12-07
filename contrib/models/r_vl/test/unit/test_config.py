# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and small components of the R-4B model. CPU only.

1. ``RConfig.from_configs`` maps the ``config.json`` of the pinned revision,
   given as a dict, a path or the checkpoint's ``PretrainedConfig``, and
   accepts the transformers 5 RoPE layout (``rope_parameters``).
2. ``RConfig`` refuses each config feature that the model does not implement.
3. The factory accepts the tested setup and refuses each unsupported setting:
   quantization, a quantized checkpoint, TP degrees that do not divide the
   model, a missing or unsupported encoder config, a KV cache dtype other than
   BF16, and a chunked prefill without segmented prefill.
4. The encoder block size check, the encoder bucket selection and the vision
   MLP chunk layout.
5. The 1D RoPE of the text decoder against the transformers Qwen3 RoPE.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/r_vl/test/unit -v
"""

import copy
import importlib.util
import os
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
    name = "contrib_r_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("r_vl_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")
_text = _local_src.load("text_model")
_vision = _local_src.load("vision_encoder")

TESTED_ENCODER = {
    "num_encoder_input_buckets": [3840],
    "encoder_attention_block_size": 768,
}


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**TESTED_ENCODER, **overrides})


def _check_pinned_fields(cfg):
    raw = _reference.read_config()
    text, vision = raw["text_config"], raw["vision_config"]
    tc, vc = cfg.text_config, cfg.vision_config
    assert tc.hidden_size == text["hidden_size"] == 2560
    assert tc.intermediate_size == text["intermediate_size"] == 9728
    assert tc.num_hidden_layers == text["num_hidden_layers"] == 36
    assert tc.num_attention_heads == text["num_attention_heads"] == 32
    assert tc.num_key_value_heads == text["num_key_value_heads"] == 8
    assert tc.head_dim == text["head_dim"] == 128
    assert tc.vocab_size == text["vocab_size"] == _reference.VOCAB_SIZE
    assert tc.rms_norm_eps == text["rms_norm_eps"]
    assert tc.rope_theta == 1000000.0
    assert tc.rope_parameters == {"rope_type": "default", "rope_theta": 1000000.0}
    assert tc.max_position_embeddings == 40960
    assert tc.tie_word_embeddings is raw["tie_word_embeddings"] is True
    # The config gives float32; the model serves the BF16 tensors in BF16.
    assert raw["torch_dtype"] == "float32"
    assert tc.torch_dtype == torch.bfloat16
    assert vc.hidden_size == vision["hidden_size"] == 1152
    assert vc.intermediate_size == vision["intermediate_size"] == 4304
    assert vc.num_hidden_layers == vision["num_hidden_layers"] == 26
    assert vc.num_attention_heads == vision["num_attention_heads"] == 16
    assert vc.head_dim == 72
    assert vc.image_size == vision["image_size"] == 384
    assert vc.patch_size == vision["patch_size"] == 14
    assert vc.num_patches == 729
    assert vc.patch_dim == 588
    assert vc.layer_norm_eps == vision["layer_norm_eps"]
    assert (
        cfg.image_token_index == raw["image_token_index"] == _reference.IMAGE_TOKEN_ID
    )
    assert cfg.image_grid_pinpoints == [list(p) for p in raw["image_grid_pinpoints"]]


def test_config_of_pinned_checkpoint():
    """The config maps the pinned config.json from a dict, a path and the HF config."""
    from transformers import AutoConfig

    config_dir = _reference.resolve_config_dir()
    raw = _reference.read_config(config_dir)
    for source in (
        raw,
        os.path.join(config_dir, "config.json"),
        AutoConfig.from_pretrained(config_dir, trust_remote_code=True),
    ):
        cfg = _config.RConfig.from_configs(source, None, _encoder_config())
        _check_pinned_fields(cfg)
        assert cfg.vision_config.neuron_config.encoder_attention_block_size == 768
    with pytest.raises(TypeError):
        _config.RConfig.from_configs(42)


def test_transformers5_rope_layout():
    """rope_theta inside rope_parameters (transformers 5) gives the same RoPE."""
    raw = copy.deepcopy(_reference.read_config())
    text = raw["text_config"]
    theta = text.pop("rope_theta")
    text.pop("rope_scaling", None)
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": theta}
    cfg = _config.RConfig.from_configs(raw)
    assert cfg.text_config.rope_theta == float(theta)
    assert cfg.text_config.rope_parameters == {
        "rope_type": "default",
        "rope_theta": float(theta),
    }


@pytest.mark.parametrize(
    "section, field, value, match",
    [
        ("text_config", "rope_scaling", {"rope_type": "yarn", "factor": 4.0}, "RoPE"),
        ("text_config", "rope_parameters", {"rope_type": "linear"}, "RoPE"),
        ("text_config", "hidden_act", "gelu", "hidden_act"),
        ("text_config", "attention_bias", True, "attention_bias"),
        ("text_config", "use_sliding_window", True, "use_sliding_window"),
        ("vision_config", "hidden_act", "gelu", "hidden_act"),
        (None, "projector_hidden_act", "silu", "projector_hidden_act"),
        (None, "multimodal_projector_bias", False, "multimodal_projector_bias"),
        (None, "use_image_newline_parameter", False, "use_image_newline_parameter"),
        (None, "vision_feature_layer", -2, "vision_feature_layer"),
        (None, "vision_feature_select_strategy", "default", "select_strategy"),
        (None, "vision_aspect_ratio", "anyres_max_9", "vision_aspect_ratio"),
        (None, "image_grid_pinpoints", [[384, 500]], "pinpoint"),
    ],
)
def test_config_rejects_unsupported(section, field, value, match):
    """Each config feature that the model does not implement raises."""
    raw = copy.deepcopy(_reference.read_config())
    (raw[section] if section else raw)[field] = value
    with pytest.raises(ValueError, match=match):
        _config.RConfig.from_configs(raw)


def test_factory_accepts_tested_setup():
    """The factory accepts the tested config at TP 16 and at the CPU TP 2."""
    raw = _reference.read_config()
    for tp in (16, 2, 1):
        _factory.validate_config(raw, None, _encoder_config(), tp_degree=tp)
    _factory.validate_config(
        raw, SimpleNamespace(quantization="bf16"), _encoder_config(), tp_degree=16
    )


def test_factory_rejects_unsupported_config():
    """The factory refuses the settings that the model does not implement."""
    raw = _reference.read_config()
    enc = _encoder_config()
    with pytest.raises(ValueError, match="Quantization"):
        _factory.validate_config(raw, SimpleNamespace(quantization="fp8"), enc, 16)
    quantized = {**copy.deepcopy(raw), "quantization_config": {"quant_method": "fp8"}}
    with pytest.raises(ValueError, match="quantized checkpoints"):
        _factory.validate_config(quantized, None, enc, 16)
    with pytest.raises(ValueError, match="num_attention_heads"):
        _factory.validate_config(raw, None, enc, tp_degree=3)
    kv3 = copy.deepcopy(raw)
    kv3["text_config"]["num_key_value_heads"] = 3
    with pytest.raises(ValueError, match="KV heads"):
        _factory.validate_config(kv3, None, enc, tp_degree=2)
    with pytest.raises(ValueError, match="needs encoder_neuron_config"):
        _factory.validate_config(raw, None, None, 16)
    for role in ("mm_encoder_only", "mm_language_model_only"):
        with pytest.raises(ValueError, match="one engine"):
            _factory.validate_config(raw, None, _encoder_config(**{role: True}), 16)
    two_sizes = _encoder_config(
        num_encoder_input_buckets=None,
        encoder_graph_shapes=[[768, 5], [1536, 2]],
    )
    with pytest.raises(ValueError, match="one block size"):
        _factory.validate_config(raw, None, two_sizes, 16)
    with pytest.raises(ValueError, match="encoder_attention_block_size"):
        _factory.validate_config(
            raw, None, _encoder_config(encoder_attention_block_size=640), 16
        )
    with pytest.raises(ValueError, match="encoder TP"):
        _factory.validate_config(raw, None, _encoder_config(tp_size=3), 16)


def test_engine_checks():
    """The engine checks refuse an FP8 KV cache and an unsegmented chunked prefill."""
    _factory.check_prefill_chunking(2048, 2048, segmented_prefill=False)
    _factory.check_prefill_chunking(1024, 4096, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(1024, 2048, segmented_prefill=False)

    def engine(cache_dtype, batched, model_len, neuron_config=None):
        return SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            model_config=SimpleNamespace(max_model_len=model_len),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=batched),
            additional_config={"neuron_config": neuron_config or {}},
        )

    _factory.check_engine_config(None)
    _factory.check_engine_config(engine("auto", 2048, 2048))
    _factory.check_engine_config(engine("bfloat16", 2048, 2048))
    with pytest.raises(ValueError, match="bfloat16"):
        _factory.check_engine_config(engine("fp8_e4m3", 2048, 2048))
    # kv_segment_size_buckets turns segmented prefill on.
    _factory.check_engine_config(
        engine("auto", 1024, 4096, {"kv_segment_size_buckets": [1024]})
    )


def test_encoder_geometry():
    """Block size, bucket selection and the vision MLP chunks."""
    _model.validate_encoder_block_size(768, 729)
    _model.validate_encoder_block_size(1024, 729)
    for bad in (729, 640, 700, 800):
        with pytest.raises(ValueError, match="not valid"):
            _model.validate_encoder_block_size(bad, 729)

    # 3 crops in the 3840-row bucket: 5 blocks, 16 with encoder DP 16.
    assert _model.select_vision_blocks(3, [3840], 768, 1) == 5
    assert _model.select_vision_blocks(3, [3840], 768, 16) == 16
    assert _model.select_vision_blocks(2, [1536, 3840], 768, 1) == 2
    with pytest.raises(ValueError, match="Increase num_encoder_input_buckets"):
        _model.select_vision_blocks(6, [3840], 768, 1)

    # The vision MLP shard is padded to a multiple of 128, in chunks of at most
    # 4096 columns.
    assert _vision.mlp_chunk_layout(4304, 1) == (4304, 2, 2176)
    assert _vision.mlp_chunk_layout(4304, 16) == (269, 1, 384)
    with pytest.raises(ValueError, match="does not divide"):
        _vision.mlp_chunk_layout(4304, 3)


def test_text_rope_matches_transformers_qwen3():
    """The 1D RoPE tables equal those of the transformers Qwen3 RoPE."""
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    raw = _reference.read_config()
    hf_config = Qwen3Config(**raw["text_config"])
    hf_rotary = Qwen3RotaryEmbedding(config=hf_config)
    cfg = _config.RConfig.from_configs(raw)
    ours = _text.RTextRotaryEmbedding(cfg.text_config)

    positions = torch.arange(4096, dtype=torch.int64)
    x = torch.zeros(1, positions.numel(), 8, dtype=torch.float32)
    hf_cos, hf_sin = hf_rotary(x, positions[None, :])
    half = cfg.text_config.head_dim // 2
    # transformers repeats the frequencies, cat(freqs, freqs); the kernels take
    # the first half.
    torch.testing.assert_close(hf_cos[0, :, :half], hf_cos[0, :, half:])
    cos, sin = ours(positions, dtype=torch.float32)
    assert cos.shape == (positions.numel(), half)
    torch.testing.assert_close(cos, hf_cos[0, :, :half], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sin, hf_sin[0, :, :half], atol=1e-5, rtol=1e-5)
