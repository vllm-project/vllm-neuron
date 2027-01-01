# SPDX-License-Identifier: Apache-2.0
"""Config, registration and the audio-row side channel of IndicCanary. CPU only.

Checks:

1. ``IndicCanaryHFConfig`` gives the decoder-with-prefix view that vLLM reads
   (not an encoder-decoder model, decoder aliases, M-RoPE side channel), and
   survives a save/load round trip.
2. ``IndicCanaryConfig.from_configs`` maps the HF config and rejects a
   ``max_encoder_rows`` that is not a whole number of encoder-cache blocks.
3. ``encoder_rows_for_mel_len`` matches three stride-2 convolutions (kernel 3,
   padding 1) applied in torch, and ``mel_len_for_samples`` matches the STFT.
4. ``get_mrope_input_positions`` gives the table ``p - N`` and the delta
   ``-N``, and rejects placeholders that do not start the prompt.
5. ``pyproject.toml`` declares the plugin entry point and maps
   ``indic_transcribe_neuron`` to ``src/``.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/indic_transcribe/test/unit -v
"""

import importlib.util
import pathlib
import sys
import tomllib
import types

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_indic_transcribe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

FOLDER = pathlib.Path(__file__).resolve().parents[2]


def test_hf_config_view(tmp_path):
    hf_config = _local_src.load("hf_config")
    cfg = hf_config.IndicCanaryHFConfig(decoder_layers=2)
    assert cfg.is_encoder_decoder is False
    assert cfg.hidden_size == cfg.d_model == 1024
    assert cfg.num_attention_heads == cfg.num_key_value_heads == 8
    assert cfg.num_hidden_layers == 2
    assert cfg.head_dim == 128
    assert (
        cfg.max_position_embeddings == cfg.max_target_positions + cfg.max_encoder_rows
    )
    assert cfg.rope_parameters["mrope_section"] == [1, 1, 0]
    cfg.save_pretrained(tmp_path)
    again = hf_config.IndicCanaryHFConfig.from_pretrained(tmp_path)
    assert again.is_encoder_decoder is False
    assert again.num_hidden_layers == 2
    assert again.max_encoder_rows == cfg.max_encoder_rows


def test_register_hf_configs_with_auto_config():
    from transformers import AutoConfig

    hf_config = _local_src.load("hf_config")
    hf_config.register_hf_configs()
    hf_config.register_hf_configs()  # safe to call twice
    cfg = AutoConfig.for_model(hf_config.MODEL_TYPE, decoder_layers=3)
    assert isinstance(cfg, hf_config.IndicCanaryHFConfig)
    assert cfg.num_hidden_layers == 3


def test_model_config_from_hf():
    hf_config = _local_src.load("hf_config")
    config = _local_src.load("config")
    cfg = config.IndicCanaryConfig.from_configs(
        hf_config.IndicCanaryHFConfig(decoder_layers=2)
    )
    assert cfg.decoder_config.decoder_layers == 2
    assert cfg.decoder_config.torch_dtype == torch.bfloat16
    assert cfg.decoder_config.head_dim == 128
    assert cfg.max_encoder_rows == 384
    with pytest.raises(ValueError, match="multiple"):
        config.IndicCanaryConfig.from_configs(
            hf_config.IndicCanaryHFConfig(max_encoder_rows=100)
        )


@pytest.mark.parametrize("mel_len", [2, 3, 8, 9, 100, 101, 1001, 2999, 3001])
def test_encoder_rows_match_three_stride2_convs(mel_len):
    encoder = _local_src.load("encoder")
    x = torch.zeros(1, 1, mel_len)
    for _ in range(3):
        x = torch.nn.functional.conv1d(x, torch.zeros(1, 1, 3), stride=2, padding=1)
    assert encoder.encoder_rows_for_mel_len(mel_len) == x.shape[-1]


@pytest.mark.parametrize("num_samples", [16000, 16159, 16160, 80000, 491200])
def test_mel_len_matches_stft(num_samples):
    feature_extractor = _local_src.load("feature_extractor")
    frames = torch.stft(
        torch.zeros(num_samples),
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=torch.ones(400),
        center=True,
        return_complex=True,
    ).shape[-1]
    assert feature_extractor.mel_len_for_samples(num_samples) == frames


def _feature(offset, length):
    return types.SimpleNamespace(
        mm_position=types.SimpleNamespace(offset=offset, length=length)
    )


def test_mrope_side_channel_gives_minus_n():
    model = _local_src.load("model")
    num_rows, text = 73, 10
    table, delta = model.IndicCanaryForConditionalGeneration.get_mrope_input_positions(
        None, list(range(num_rows + text)), [_feature(0, num_rows)]
    )
    assert table.shape == (3, num_rows + text)
    assert delta == -num_rows
    expected = torch.arange(num_rows + text) - num_rows
    for row in table:
        assert torch.equal(row, expected)
    with pytest.raises(ValueError, match="offset 0"):
        model.IndicCanaryForConditionalGeneration.get_mrope_input_positions(
            None, list(range(20)), [_feature(5, 10)]
        )


def test_pyproject_entry_point():
    meta = tomllib.loads((FOLDER / "pyproject.toml").read_text())
    eps = meta["project"]["entry-points"]["vllm.general_plugins"]
    assert eps == {"indic_transcribe": "indic_transcribe_neuron:register"}
    assert meta["tool"]["setuptools"]["package-dir"] == {
        "indic_transcribe_neuron": "src"
    }
    package = _local_src.load()
    assert package.ARCH == "IndicCanaryForConditionalGeneration"
    assert package.IMPL.endswith("factory:IndicCanaryForConditionalGeneration")
    factory = _local_src.load("factory")
    assert (
        package.IndicCanaryForConditionalGeneration
        is factory.IndicCanaryForConditionalGeneration
    )
