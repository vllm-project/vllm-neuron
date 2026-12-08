# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and encoder-cache layout of Qwen2-Audio. CPU only.

These tests read the ``config.json`` and the safetensors index of the pinned
checkpoint (``QWEN2_AUDIO_CHECKPOINT_DIR``, or the two files from the
HuggingFace Hub), and no weights:

1. ``from_configs`` maps the real config, from the JSON dict and from the
   transformers config.
2. The weight mappings name each checkpoint tensor, and each mapped name is a
   checkpoint tensor.
3. The clip, embedding and MLP padding arithmetic at the real sizes.
4. The factory and the config reject the settings that the code does not
   implement.
5. ``audio_cache_write_indices`` packs the embeddings of each clip densely in
   its cache blocks and sends every other row to the scratch block.
6. ``build_encoder_synthetic_inputs`` gives the shapes of a block-count bucket.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen2_audio/test/unit -v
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
    name = "contrib_qwen2_audio_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_audio_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")
_audio_encoder = _local_src.load("audio_encoder")

# The form that the platform gives "encoder_graph_shapes": [[1536, 1]].
ENCODER_CONFIG = {
    "num_encoder_input_buckets": [1],
    "encoder_attention_block_size": 1536,
    "tp_size": 4,
}


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**ENCODER_CONFIG, **overrides})


@pytest.fixture(scope="module")
def config_json() -> dict:
    return _reference.read_config_json()


def _hf_config(config_json: dict):
    from transformers import Qwen2AudioConfig as HFConfig

    return HFConfig(
        audio_config=dict(config_json["audio_config"]),
        text_config=dict(config_json["text_config"]),
        audio_token_index=config_json["audio_token_index"],
    )


def test_config_maps_real_checkpoint(config_json):
    """from_configs reads the real config, as a dict and as a PretrainedConfig."""
    for source in (config_json, _hf_config(config_json)):
        config = _config.Qwen2AudioConfig.from_configs(
            source, audio_neuron_config=_encoder_config()
        )
        text, audio = config.text_config, config.audio_config
        assert (text.hidden_size, text.intermediate_size) == (4096, 11008)
        assert (text.num_attention_heads, text.num_key_value_heads) == (32, 32)
        assert text.head_dim == 128
        assert text.num_hidden_layers == 32
        assert text.vocab_size == 156032
        assert text.max_position_embeddings == 8192
        assert text.rms_norm_eps == 1e-5
        assert text.rope_theta == 10000.0
        assert text.rope_scaling is None
        assert text.use_sliding_window is False
        assert text.tie_word_embeddings is False
        assert text.torch_dtype == torch.bfloat16
        assert (audio.d_model, audio.encoder_attention_heads, audio.head_dim) == (
            1280,
            20,
            64,
        )
        assert (audio.encoder_ffn_dim, audio.encoder_layers) == (5120, 32)
        assert audio.num_mel_bins == 128
        assert audio.output_dim == 4096
        assert (audio.window_tokens, audio.window_embeds) == (1500, 750)
        assert audio.torch_dtype == torch.bfloat16
        assert config.audio_token_index == _reference.AUDIO_TOKEN_ID


def test_weight_mappings_cover_checkpoint(config_json):
    """Each checkpoint tensor has a mapping, and each mapping names a real tensor."""
    keys = set(_reference.read_weight_map())
    text = config_json["text_config"]
    audio = config_json["audio_config"]
    # The text_config of the checkpoint keeps the Qwen2 default of 32 layers.
    assert "num_hidden_layers" not in text

    mappings = _model.Qwen2AudioForConditionalGeneration.build_text_weight_mappings(
        32, False
    )
    for name, value in _audio_encoder.Qwen2AudioEncoder.build_weight_mappings(
        audio["encoder_layers"]
    ).items():
        mappings[f"audio_tower.{name}"] = value
    mapped = set()
    for value in mappings.values():
        mapped.update(value if isinstance(value, list) else [value])

    assert sorted(mapped - keys) == []
    assert sorted(keys - mapped) == []
    assert len(keys) == 876
    # The audio k_proj has no bias in the checkpoint. The loader adds zeros.
    assert "audio_tower.layers.0.self_attn.k_proj.bias" not in keys
    assert "language_model.model.layers.0.self_attn.k_proj.bias" in keys


def test_clip_and_padding_arithmetic():
    """Clip, embedding and MLP padding sizes at the real dimensions."""
    assert _config.conv_output_len(3000) == 1500
    assert _config.pooled_output_len(3000) == 750
    # The 4-second test clip: 400 mel frames, 200 encoder tokens, 100 embeddings.
    assert _config.conv_output_len(400) == 200
    assert _config.pooled_output_len(400) == _reference.CLIP_AUDIO_TOKENS
    # An odd encoder token count: the last pooled pair holds one pad token,
    # and the HF length formula leaves that embedding out.
    assert _config.conv_output_len(401) == 201
    assert _config.pooled_output_len(401) == 100
    # The per-rank text MLP width, padded to a multiple of 128.
    assert _config.padded_intermediate_size(11008, 4) == 2816
    assert _config.padded_intermediate_size(11008, 8) == 1408
    assert _config.padded_intermediate_size(11008, 1) == 11008
    assert _config.encoder_block_buckets(_encoder_config()) == [1]
    assert _config.encoder_block_buckets(
        _encoder_config(
            num_encoder_input_buckets=None, encoder_graph_shapes=[[1536, 2]]
        )
    ) == [2]


def _with(config_json: dict, section: str | None, **changes) -> dict:
    config = copy.deepcopy(config_json)
    target = config if section is None else config[section]
    target.update(changes)
    return config


@pytest.mark.parametrize(
    "section, changes, message",
    [
        (
            "text_config",
            {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
            "rope_scaling",
        ),
        ("text_config", {"use_sliding_window": True}, "use_sliding_window"),
        ("text_config", {"hidden_act": "gelu"}, "hidden_act"),
        ("audio_config", {"activation_function": "relu"}, "activation_function"),
        ("audio_config", {"scale_embedding": True}, "scale_embedding"),
        ("audio_config", {"max_source_positions": 3000}, "max_source_positions"),
        ("audio_config", {"encoder_attention_heads": 24}, "d_model"),
    ],
)
def test_config_rejects_unsupported_checkpoint(config_json, section, changes, message):
    """The config refuses a checkpoint feature that the code does not implement."""
    with pytest.raises(ValueError, match=message):
        _config.Qwen2AudioConfig.from_configs(
            _with(config_json, section, **changes),
            audio_neuron_config=_encoder_config(),
        )


@pytest.mark.parametrize(
    "encoder_changes, message",
    [
        ({"encoder_attention_block_size": 1024}, "smaller than one clip"),
        ({"encoder_attention_block_size": 1600}, "multiple of 512"),
        ({"num_encoder_input_buckets": [0]}, "block count of 1 or more"),
    ],
)
def test_config_rejects_bad_encoder_layout(config_json, encoder_changes, message):
    """One block must hold one clip, and the buckets count blocks."""
    with pytest.raises(ValueError, match=message):
        _config.Qwen2AudioConfig.from_configs(
            config_json, audio_neuron_config=_encoder_config(**encoder_changes)
        )


def test_config_rejects_missing_audio_config(config_json):
    """A config without audio_config is not a Qwen2-Audio config."""
    config = copy.deepcopy(config_json)
    del config["audio_config"]
    with pytest.raises(ValueError, match="no audio_config"):
        _config.Qwen2AudioConfig.from_configs(config)


def test_factory_rejects_unsupported_settings(config_json):
    """The factory refuses quantization, a missing encoder config and a bad TP."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _factory.Qwen2AudioForConditionalGeneration
    hf = _hf_config(config_json)
    factory._validate_config(hf, NeuronConfig(), _encoder_config())
    factory._validate_config(hf, NeuronConfig(quantization="bf16"), _encoder_config())
    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory._validate_config(
            hf, NeuronConfig(quantization="fp8"), _encoder_config()
        )
    with pytest.raises(ValueError, match="needs an encoder_neuron_config"):
        factory._validate_config(hf, NeuronConfig(), None)
    with pytest.raises(ValueError, match="encoder tp_size 3"):
        factory._validate_config(hf, NeuronConfig(), _encoder_config(tp_size=3))
    quantized = SimpleNamespace(**vars(hf), quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="quantized checkpoints"):
        factory._validate_config(quantized, NeuronConfig(), _encoder_config())


def test_engine_setting_checks():
    """Chunked prefill needs segmented prefill, and TP must split the heads."""
    _factory.check_prefill_chunking(2048, 2048, None)
    _factory.check_prefill_chunking(512, 2048, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(512, 2048, None)
    for tp in (1, 2, 4, 8):
        _factory.check_tensor_parallel_size(tp, 32, 32)
    for tp in (3, 64):
        with pytest.raises(ValueError, match=f"Tensor parallel size {tp}"):
            _factory.check_tensor_parallel_size(tp, 32, 32)


def test_audio_cache_write_indices_pack_clips_densely():
    """Each clip fills its cache blocks densely; other rows go to the scratch block."""
    write = _model.audio_cache_write_indices
    # One clip of 3 embeddings in block 2 (block size 4), one padding encoder
    # block, scratch block 9.
    assert write([3], [[2]], 4, 9, 2, 4).tolist() == [8, 9, 10] + [36] * 5

    # Two clips in a 3-block bucket, 4 output rows per block, block size 4,
    # scratch 7: a 4-embedding clip in block 5 and a 3-embedding clip in
    # block 3. With block size 2, the first clip spans blocks [5, 1].
    rows = write([4, 3], [[5], [3]], 4, 7, 3, 4).tolist()
    scratch = 7 * 4
    assert rows[0:4] == [20, 21, 22, 23]
    assert rows[4:8] == [12, 13, 14, scratch]
    assert rows[8:12] == [scratch] * 4
    rows = write([4, 3], [[5, 1], [3, 0]], 2, 7, 2, 4).tolist()
    assert rows == [10, 11, 2, 3, 6, 7, 0, 7 * 2]

    # With the cache block size of the runner (1536 rows), the 100 embeddings
    # of the test clip fill rows 0-99 of the clip's block.
    rows = write([100], [[0]], 1536, 2, 1, 750)
    assert rows[:100].tolist() == list(range(100))
    assert torch.all(rows[100:] == 2 * 1536)


def test_build_encoder_synthetic_inputs_shapes(config_json):
    """The warmup inputs of a block-count bucket match the encoder forward."""
    config = _config.Qwen2AudioConfig.from_configs(
        config_json, audio_neuron_config=_encoder_config()
    )
    build = _model.Qwen2AudioForConditionalGeneration.build_encoder_synthetic_inputs
    owner = SimpleNamespace(config=config)
    for bucket, dp, blocks in ((1, 1, 1), (2, 1, 2), (3, 2, 4)):
        inputs = build(owner, bucket, _encoder_config(dp_size=dp, tp_size=1), "cpu")
        assert set(inputs) == {
            "input_features",
            "bound_min",
            "bound_max",
            "write_indices",
        }
        assert inputs["input_features"].shape == (blocks, 128, 3000)
        assert inputs["input_features"].dtype == torch.bfloat16
        assert inputs["bound_min"].shape == (blocks, 1536, 1)
        assert inputs["bound_max"].shape == (blocks, 1536, 1)
        # Each warmup row attends to all 1500 tokens of its block.
        assert torch.all(inputs["bound_max"] == 1500)
        assert inputs["write_indices"].shape == (blocks * 750,)
        assert inputs["write_indices"].dtype == torch.int64
