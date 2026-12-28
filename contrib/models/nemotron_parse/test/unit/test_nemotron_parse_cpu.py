# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU-mode unit tests for the Nemotron-Parse contrib model.

The tests need no checkpoint download. They use the fields of the checkpoint
``config.json`` at the pinned revision (``nemotron_parse_utils.REAL_CONFIG``),
a word-level tokenizer, and the tiny random checkpoint of the same helper.

1. The plugin entry point and the vLLM registration contract: the checkpoint
   config loads without remote code, vLLM resolves the architecture to the
   factory of this folder, and the frontend builds the decoder-only processor.
2. ``NemotronParseConfig.from_configs`` maps the real config, and the config
   and the factory refuse unsupported settings.
3. The processor gives the pixels of the independent reference.
4. The weight loaders rebuild the checkpoint tensors, and the weight mappings
   cover every checkpoint tensor.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_parse/test/unit/test_nemotron_parse_cpu.py -v
"""

import copy
import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_FOLDER = Path(__file__).resolve().parents[2]


def _load_local_src():
    name = "contrib_nemotron_parse_local_src"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, _FOLDER / "test" / "_local_src.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
U = _local_src.helper("nemotron_parse_utils")
R = _local_src.helper("nemotron_parse_reference")

ARCHITECTURE = "NemotronParseForConditionalGeneration"
TASK_PROMPT_IDS = [
    2,
    0,
    50004,
    50008,
    50001,
]  # </s><s><predict_bbox><predict_classes><output_markdown>
NUM_IMAGE_TOKENS = 128 * 25 + 1


@pytest.fixture(scope="module")
def real_config_dir(tmp_path_factory):
    """A directory with the checkpoint config, the processor config and a tokenizer."""
    return U.write_config_dir(
        tmp_path_factory.mktemp("nemotron_parse_config"), U.REAL_CONFIG
    )


@pytest.fixture(scope="module")
def registered():
    """Register the config classes and the factory of this folder in this process."""
    from vllm import ModelRegistry

    _local_src.load("hf_config").register_hf_configs()
    factory = _local_src.load().NemotronParseForConditionalGeneration
    ModelRegistry.register_model(ARCHITECTURE, factory)
    return factory


# -----------------------------------------------------------------------------
# 1. Plugin entry point and registration
# -----------------------------------------------------------------------------


def test_plugin_entry_point():
    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {
        "nemotron_parse_neuron": "nemotron_parse_neuron.plugin:register"
    }
    assert pyproject["tool"]["setuptools"]["package-dir"] == {
        "nemotron_parse_neuron": "src"
    }
    assert pyproject["project"]["dependencies"] == []

    plugin = _local_src.load("plugin")
    assert plugin.ARCHITECTURE == ARCHITECTURE
    assert ARCHITECTURE in U.REAL_CONFIG["architectures"]
    assert getattr(_local_src.load(), ARCHITECTURE).__name__ == ARCHITECTURE


def test_config_loads_without_remote_code(real_config_dir, registered):
    from transformers import AutoConfig
    from vllm.transformers_utils.config import get_config

    hf_config_mod = _local_src.load("hf_config")
    for config in (
        AutoConfig.from_pretrained(real_config_dir, trust_remote_code=False),
        get_config(real_config_dir, trust_remote_code=False),
    ):
        assert isinstance(config, hf_config_mod.NemotronParseHFConfig)
        # vLLM Neuron serves the model as a decoder with an image prefix.
        assert config.is_encoder_decoder is False
        assert config.vocab_size == 52352
        assert config.encoder.patch_size == 16
        assert "auto_map" not in config.encoder.to_dict()
        text = config.get_text_config()
        assert isinstance(text, hf_config_mod.NemotronParseTextHFConfig)
        assert (text.hidden_size, text.num_attention_heads) == (1024, 16)
        assert text.decoder_layers == 10


def test_vllm_resolves_factory_and_processor(real_config_dir, registered):
    """The worker resolves the factory; the frontend builds the decoder-only processor."""
    from vllm import ModelRegistry
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing import ProcessorInputs, TimingContext

    from vllm.model_executor.models.nemotron_parse import (
        NemotronParseForConditionalGeneration as VllmNemotronParse,
    )

    model_config = ModelConfig(
        model=real_config_dir, dtype="bfloat16", max_model_len=4096
    )
    assert model_config.architecture == ARCHITECTURE
    assert model_config.is_multimodal_model
    assert not model_config.is_encoder_decoder
    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    assert (model_cls, arch) == (registered, ARCHITECTURE)
    # The registration replaces vLLM's own class for the architecture.
    assert (
        issubclass(registered, VllmNemotronParse)
        and registered is not VllmNemotronParse
    )

    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    assert type(processor).__name__ == "NemotronParseNeuronProcessor"
    image = R.make_document_image()
    out = processor.apply(
        ProcessorInputs(
            prompt=list(TASK_PROMPT_IDS),
            mm_data_items=processor.info.parse_mm_data({"image": [image]}),
        ),
        timing_ctx=TimingContext(enabled=False),
    )
    # One placeholder for each encoder row, at the start of the decoder prompt.
    assert list(out["prompt_token_ids"]) == [0] * NUM_IMAGE_TOKENS + TASK_PROMPT_IDS
    placeholder = out["mm_placeholders"]["image"][0]
    assert (placeholder.offset, placeholder.length) == (0, NUM_IMAGE_TOKENS)
    pixels = out["mm_kwargs"].get_data()["pixel_values"]
    expected = R.pixel_values(image, real_config_dir)
    torch.testing.assert_close(pixels.reshape(expected.shape).float(), expected)


# -----------------------------------------------------------------------------
# 2. Config mapping and unsupported settings
# -----------------------------------------------------------------------------


def test_config_maps_real_checkpoint(real_config_dir, registered):
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    config_mod = _local_src.load("config")
    hf_config = AutoConfig.from_pretrained(real_config_dir, trust_remote_code=False)
    encoder_neuron_config = EncoderNeuronConfig.from_dict(
        {
            "tp_size": 8,
            "dp_size": 1,
            "encoder_attention_block_size": 3328,
            "num_encoder_input_buckets": [3328],
        }
    )
    for source in (hf_config, U.REAL_CONFIG, real_config_dir):
        cfg = config_mod.NemotronParseConfig.from_configs(
            source, encoder_neuron_config=encoder_neuron_config
        )
        dec, enc = cfg.decoder_config, cfg.encoder_config
        assert cfg.num_image_tokens == NUM_IMAGE_TOKENS
        assert (dec.d_model, dec.decoder_layers, dec.decoder_attention_heads) == (
            1024,
            10,
            16,
        )
        assert (dec.decoder_ffn_dim, dec.vocab_size, dec.head_dim) == (4096, 52352, 64)
        assert dec.embed_scale == pytest.approx(32.0)
        assert (dec.decoder_start_token_id, dec.eos_token_id, dec.pad_token_id) == (
            2,
            2,
            1,
        )
        assert dec.tie_word_embeddings is False
        assert (enc.image_height, enc.image_width, enc.patch_size) == (2048, 1648, 16)
        assert (enc.hidden_size, enc.num_hidden_layers, enc.num_attention_heads) == (
            1280,
            32,
            16,
        )
        assert (enc.intermediate_size, enc.neck_hidden_size) == (5120, 1024)
        assert (enc.grid_h, enc.grid_w, enc.pos_embed_grid) == (128, 103, 128)
        assert (enc.vit_seq_len, enc.vit_seq_len_padded) == (13192, 13312)
        assert dec.torch_dtype == enc.torch_dtype == torch.bfloat16


def _with(config: dict, path: tuple, value) -> dict:
    out = copy.deepcopy(config)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


@pytest.mark.parametrize(
    "path, value",
    [
        (("decoder", "activation_function"), "relu"),
        (("tie_word_embeddings",), True),
        (("encoder", "args", "model"), "vit_large_patch16_224"),
        (("encoder", "args", "register_multiple"), 16),
        (("encoder", "args", "cls_token_per_teacher"), False),
        (("image_size",), [1024, 1648]),
        (("image_size",), [2048, 1650]),
    ],
)
def test_config_rejects_unsupported(path, value):
    config_mod = _local_src.load("config")
    with pytest.raises(ValueError):
        config_mod.NemotronParseConfig.from_configs(_with(U.REAL_CONFIG, path, value))


def test_config_and_factory_reject_runtime_settings():
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    config_mod = _local_src.load("config")
    small_block = EncoderNeuronConfig.from_dict(
        {
            "tp_size": 1,
            "dp_size": 1,
            "encoder_attention_block_size": NUM_IMAGE_TOKENS - 1,
            "num_encoder_input_buckets": [NUM_IMAGE_TOKENS - 1],
        }
    )
    # One encoder cache block holds all the rows of one image.
    with pytest.raises(ValueError, match="encoder_attention_block_size"):
        config_mod.NemotronParseConfig.from_configs(
            U.REAL_CONFIG, encoder_neuron_config=small_block
        )
    factory = _local_src.load().NemotronParseForConditionalGeneration
    with pytest.raises(ValueError, match="quantization"):
        factory._validate_config(NeuronConfig.from_dict({"quantization": "fp8"}))
    factory._validate_config(NeuronConfig.from_dict({}))


# -----------------------------------------------------------------------------
# 3. Processor
# -----------------------------------------------------------------------------


def test_preprocess_matches_reference_pixels(real_config_dir):
    processor_mod = _local_src.load("processor")
    image = R.make_document_image()
    pixels = processor_mod.preprocess_image(image)
    assert tuple(pixels.shape) == (3, 2048, 1648)
    torch.testing.assert_close(
        pixels.unsqueeze(0), R.pixel_values(image, real_config_dir)
    )
    # A larger image is made smaller to fit, with the aspect ratio kept.
    from PIL import Image

    big = processor_mod.preprocess_image(
        Image.new("RGB", (3296, 2048), (255, 255, 255))
    )
    assert tuple(big.shape) == (3, 2048, 1648)
    white = (1.0 - torch.tensor(processor_mod.DEFAULT_IMAGE_MEAN)) / torch.tensor(
        processor_mod.DEFAULT_IMAGE_STD
    )
    torch.testing.assert_close(big[:, 1024, 824], white)


# -----------------------------------------------------------------------------
# 4. Weight loaders and mappings
# -----------------------------------------------------------------------------


def test_weight_loaders_reconstruct_checkpoint():
    wl = _local_src.load("weight_loaders")
    torch.manual_seed(0)
    hidden, heads, head_dim, tp = 64, 4, 16, 2
    qkv_w = torch.randn(3 * hidden, hidden)
    qkv_b = torch.randn(3 * hidden)
    per_rank = heads // tp
    w_shards = [
        wl.fused_qkv_weight_loader(per_rank, head_dim, hidden).load([qkv_w], r)
        for r in range(tp)
    ]
    b_shards = [
        wl.fused_qkv_bias_loader(per_rank, head_dim, hidden).load([qkv_b], r)
        for r in range(tp)
    ]
    hd = per_rank * head_dim
    for part in range(3):  # Q, K, V
        w = torch.cat([s[:, part * hd : (part + 1) * hd] for s in w_shards], dim=1)
        b = torch.cat([s[part * hd : (part + 1) * hd] for s in b_shards])
        torch.testing.assert_close(w.T, qkv_w[part * hidden : (part + 1) * hidden])
        torch.testing.assert_close(b, qkv_b[part * hidden : (part + 1) * hidden])

    # Separate q/k/v projections fused for each rank.
    q, k, v = (torch.randn(hidden, hidden) for _ in range(3))
    fused = [
        wl.fused_head_shard_loader(hidden // tp, is_weight=True).load([q, k, v], r)
        for r in range(tp)
    ]
    for part, ref in enumerate((q, k, v)):
        cols = slice(part * hidden // tp, (part + 1) * hidden // tp)
        torch.testing.assert_close(torch.cat([f[:, cols] for f in fused], dim=1).T, ref)

    # The neck convolutions as linear weights give the convolution results.
    neck, grid_h, grid_w = 32, 3, 8
    x = torch.randn(1, hidden, grid_h * grid_w)
    conv1 = torch.randn(neck, hidden, 1)
    lin1 = wl.conv1x1_as_linear_loader().load([conv1], 0)
    torch.testing.assert_close(x[0].T @ lin1, F.conv1d(x, conv1)[0].T)
    y = torch.randn(1, neck, grid_h, grid_w)
    conv2 = torch.randn(neck, neck, 1, 4)
    lin2 = wl.column_merge_conv_as_linear_loader().load([conv2], 0)
    rows = y.permute(0, 2, 3, 1).reshape(grid_h * grid_w // 4, 4 * neck)
    expected = F.conv2d(y, conv2, stride=(1, 4)).flatten(2)[0].T
    torch.testing.assert_close(rows @ lin2, expected, rtol=1e-4, atol=1e-4)

    # The CPE crop is the top-left grid_h x grid_w window of the square grid.
    side, dim = 4, 8
    pos = torch.randn(1, side * side, dim)
    crop = wl.pos_embed_crop_loader(side, 4, 3).load([pos], 0)
    torch.testing.assert_close(
        crop, pos.reshape(side, side, dim)[:4, :3].reshape(12, dim)
    )


def test_weight_mappings_cover_checkpoint():
    model_mod = _local_src.load("model")
    radio_mod = _local_src.load("radio_encoder")
    layers = U.TINY_DECODER["decoder_layers"]
    blocks = U.TINY_ENCODER["num_hidden_layers"]
    mapped = set()
    for (
        value
    ) in model_mod.NemotronParseForConditionalGeneration.build_decoder_weight_mappings(
        layers
    ).values():
        mapped.update([value] if isinstance(value, str) else value)
    mapped.update(
        radio_mod.NemotronParseRadioEncoder.build_weight_mappings(blocks).values()
    )
    skipped = set(model_mod.DECODER_SKIPPED_KEYS) | set(radio_mod.RADIO_SKIPPED_KEYS)
    keys = set(U.tiny_state_dict())
    assert mapped.isdisjoint(skipped)
    assert keys == mapped | skipped, (
        f"unmapped: {sorted(keys - mapped - skipped)[:5]}, "
        f"missing: {sorted((mapped | skipped) - keys)[:5]}"
    )
