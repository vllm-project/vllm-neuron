# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks and encoder-cache layout of Audio Flamingo 3. CPU only.

These tests read the ``config.json`` and the safetensors index of the pinned
checkpoint (``MUSIC_FLAMINGO_CHECKPOINT_DIR``, or the two files from the
HuggingFace Hub), and no weights:

1. ``from_configs`` maps the real config, from the JSON dict and from the
   transformers config.
2. The weight mappings name each checkpoint tensor, and each mapped name is a
   checkpoint tensor.
3. The window, embedding and MLP slice arithmetic at the real sizes.
4. The factory and the config reject the settings that the code does not
   implement.
5. ``audio_cache_write_indices`` packs the embeddings of each item densely in
   its cache blocks and sends every other row to the scratch block.
6. ``build_encoder_synthetic_inputs`` gives the shapes of a block-count bucket.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/audioflamingo3/test/unit -v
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
    name = "contrib_audioflamingo3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("audioflamingo3_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")
_model = _local_src.load("model")
_audio_encoder = _local_src.load("audio_encoder")

# The form that the platform gives "encoder_graph_shapes": [[1536, 1]].
ENCODER_CONFIG = {
    "num_encoder_input_buckets": [1],
    "encoder_attention_block_size": 1536,
    "tp_size": 2,
}


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**ENCODER_CONFIG, **overrides})


@pytest.fixture(scope="module")
def config_json() -> dict:
    return _reference.read_config_json()


def test_config_maps_real_checkpoint(config_json):
    """from_configs reads the real config, as a dict and as a PretrainedConfig."""
    from transformers import AudioFlamingo3Config as HFConfig

    hf = HFConfig(
        audio_config=dict(config_json["audio_config"]),
        text_config=dict(config_json["text_config"]),
        audio_token_id=config_json["audio_token_id"],
        projector_bias=config_json["projector_bias"],
        projector_hidden_act=config_json["projector_hidden_act"],
    )
    for source in (config_json, hf):
        config = _config.AudioFlamingo3Config.from_configs(
            source, audio_neuron_config=_encoder_config()
        )
        text, audio = config.text_config, config.audio_config
        assert (text.hidden_size, text.intermediate_size) == (3584, 18944)
        assert (text.num_attention_heads, text.num_key_value_heads) == (28, 4)
        assert text.head_dim == 128
        assert text.num_hidden_layers == 28
        assert text.vocab_size == 151672
        assert text.rms_norm_eps == 1e-6
        assert text.rope_theta == 1000000.0
        assert text.rope_scaling is None
        assert text.tie_word_embeddings is False
        assert text.torch_dtype == torch.bfloat16
        assert (audio.hidden_size, audio.num_attention_heads, audio.head_dim) == (
            1280,
            20,
            64,
        )
        assert (audio.intermediate_size, audio.num_hidden_layers) == (5120, 32)
        assert audio.num_mel_bins == 128
        assert (audio.window_tokens, audio.window_embeds) == (1500, 750)
        assert audio.torch_dtype == torch.bfloat16
        assert config.audio_token_id == _reference.AUDIO_TOKEN_ID
        assert config.projector_bias is True


def test_weight_mappings_cover_checkpoint(config_json):
    """Each checkpoint tensor has a mapping, and each mapping names a real tensor."""
    keys = set(_reference.read_weight_map())
    text = config_json["text_config"]
    audio = config_json["audio_config"]
    # The slices at TP 2 and at encoder TP 2, the tested setup.
    num_text_slices = len(
        _config.mlp_intermediate_slices(text["intermediate_size"] // 2)
    )
    num_audio_slices = len(
        _config.mlp_intermediate_slices(audio["intermediate_size"] // 2)
    )
    assert (num_text_slices, num_audio_slices) == (3, 1)

    mappings = _model.AudioFlamingo3ForConditionalGeneration.build_text_weight_mappings(
        text["num_hidden_layers"], False, num_text_slices
    )
    for name, value in _audio_encoder.AudioFlamingo3Encoder.build_weight_mappings(
        audio["num_hidden_layers"], num_audio_slices
    ).items():
        mappings[f"audio_tower.{name}"] = value
    mapped = set()
    for value in mappings.values():
        mapped.update(value if isinstance(value, list) else [value])

    assert sorted(mapped - keys) == []
    assert sorted(keys - mapped) == []
    assert len(keys) == 830
    # The audio k_proj has no bias in the checkpoint. The loader adds zeros.
    assert "audio_tower.layers.0.self_attn.k_proj.bias" not in keys
    assert "language_model.model.layers.0.self_attn.k_proj.bias" in keys


def test_window_and_slice_arithmetic():
    """Window, embedding and slice sizes at the real dimensions."""
    assert _config.conv_output_len(3000) == 1500
    assert _config.pooled_output_len(3000) == 750
    # The 4-second test clip: 400 mel frames, 200 encoder tokens, 100 embeddings.
    assert _config.conv_output_len(400) == 200
    assert _config.pooled_output_len(400) == _reference.CLIP_AUDIO_TOKENS
    # A full window and a partial window give as many embeddings as the HF
    # processor counts from the total mel frames.
    assert _config.pooled_output_len(3000) + _config.pooled_output_len(1001) == (
        _config.pooled_output_len(4001)
    )
    assert _config.mlp_intermediate_slices(18944 // 2) == [
        (0, 3200),
        (3200, 6400),
        (6400, 9472),
    ]
    assert _config.mlp_intermediate_slices(18944) == [
        (0, 3840),
        (3840, 7680),
        (7680, 11520),
        (11520, 15360),
        (15360, 18944),
    ]
    assert _config.mlp_intermediate_slices(5120 // 2) == [(0, 2560)]
    assert _config.mlp_intermediate_slices(5120) == [(0, 2560), (2560, 5120)]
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
        (None, {"projector_hidden_act": "relu"}, "projector_hidden_act"),
        (None, {"projector_bias": False}, "projector_bias"),
    ],
)
def test_config_rejects_unsupported_checkpoint(config_json, section, changes, message):
    """The config refuses a checkpoint feature that the code does not implement."""
    with pytest.raises(ValueError, match=message):
        _config.AudioFlamingo3Config.from_configs(
            _with(config_json, section, **changes),
            audio_neuron_config=_encoder_config(),
        )


@pytest.mark.parametrize(
    "encoder_changes, message",
    [
        ({"encoder_attention_block_size": 1024}, "smaller than one encoder window"),
        ({"encoder_attention_block_size": 1600}, "multiple of 512"),
        ({"num_encoder_input_buckets": [1536]}, "block count from 1 to 20"),
    ],
)
def test_config_rejects_bad_encoder_layout(config_json, encoder_changes, message):
    """One block must hold one 30-second window, and buckets count blocks."""
    with pytest.raises(ValueError, match=message):
        _config.AudioFlamingo3Config.from_configs(
            config_json, audio_neuron_config=_encoder_config(**encoder_changes)
        )


def test_factory_rejects_unsupported_settings(config_json):
    """The factory refuses quantization, a missing encoder config and a bad TP."""
    from transformers import AudioFlamingo3Config as HFConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _factory.AudioFlamingo3ForConditionalGeneration
    hf = HFConfig(
        audio_config=dict(config_json["audio_config"]),
        text_config=dict(config_json["text_config"]),
    )
    factory._validate_config(hf, NeuronConfig(), _encoder_config())
    factory._validate_config(hf, NeuronConfig(quantization="bf16"), _encoder_config())
    with pytest.raises(ValueError, match="Unknown quantization"):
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
    _factory.check_prefill_chunking(1024, 1024, None)
    _factory.check_prefill_chunking(512, 1024, [512])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        _factory.check_prefill_chunking(512, 1024, None)
    for tp in (1, 2, 4):
        _factory.check_tensor_parallel_size(tp, 28, 4)
    for tp in (3, 8):
        with pytest.raises(ValueError, match=f"Tensor parallel size {tp}"):
            _factory.check_tensor_parallel_size(tp, 28, 4)


def test_audio_cache_write_indices_pack_items_densely():
    """Each item fills its cache blocks densely; other rows go to the scratch block."""
    write = _model.audio_cache_write_indices
    # One 3-embedding window in block 2 (block size 4), one padding encoder
    # block, scratch block 9.
    assert write([3], [1], [[2]], 4, 9, 2, 4).tolist() == [8, 9, 10] + [36] * 5

    # Two items: a two-window item (4 + 2 embeddings) in blocks [5, 1] and a
    # one-window item (3 embeddings) in block [3]. Block size 4, scratch 7,
    # 4 output rows per window, 3 windows in a 4-block bucket.
    rows = write([4, 2, 3], [2, 1], [[5, 1], [3]], 4, 7, 4, 4).tolist()
    scratch = 7 * 4
    assert rows[0:4] == [20, 21, 22, 23]  # item 0, embeddings 0-3 in block 5
    assert rows[4:8] == [4, 5, scratch, scratch]  # embeddings 4-5 in block 1
    assert rows[8:12] == [12, 13, 14, scratch]  # item 1 in block 3
    assert rows[12:16] == [scratch] * 4  # padding block

    # With the cache block size of the runner (1536 rows), the 100 embeddings
    # of the test clip fill rows 0-99 of the item's block.
    rows = write([100], [1], [[0]], 1536, 2, 1, 750)
    assert rows[:100].tolist() == list(range(100))
    assert torch.all(rows[100:] == 2 * 1536)


def test_build_encoder_synthetic_inputs_shapes(config_json):
    """The warmup inputs of a block-count bucket match the encoder forward."""
    config = _config.AudioFlamingo3Config.from_configs(
        config_json, audio_neuron_config=_encoder_config()
    )
    build = _model.AudioFlamingo3ForConditionalGeneration.build_encoder_synthetic_inputs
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
        assert inputs["write_indices"].shape == (blocks * 750,)
        assert inputs["write_indices"].dtype == torch.int64
