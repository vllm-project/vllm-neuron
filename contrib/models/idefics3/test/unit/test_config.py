# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and config checks of the Idefics3 contrib model. CPU only.

1. ``Idefics3Config.from_configs`` maps the ``config.json`` of the pinned
   checkpoint, as a dict and as a transformers ``PretrainedConfig``.
2. The ``llama3`` RoPE of the text decoder matches the transformers Llama
   RoPE of the checkpoint config at positions up to the 131072 of the config.
3. The factory and the config reject what the model does not implement,
   including a chunked prefill without segmented prefill and an FP8 KV cache.
4. The encoder budget and cache layout follow the tile geometry. vLLM
   Neuron gives this model cache blocks of 676 rows, and for that and other
   block sizes the image rows that ``embed_multimodal`` writes are the rows
   that the model runner reads.
5. The HF processor turns the test image into 5 full tiles, and vLLM's
   Idefics3 prompt replacement expands the ``<image>`` token to the same ids.

The tests read the JSON files of the pinned checkpoint (config, tokenizer and
processor), not its weights.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/idefics3/test/unit -v
"""

import copy
import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_idefics3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("idefics3_reference")

TESTED_ENCODER_CONFIG = {
    "num_encoder_input_buckets": [5408],
    "encoder_attention_block_size": 676,
    "tp_size": 4,
    "dp_size": 4,
}


@pytest.fixture(scope="module")
def config_dir():
    return _reference.resolve_config_dir()


@pytest.fixture(scope="module")
def raw_config(config_dir):
    return _reference.read_config(config_dir)


def _encoder_config(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**TESTED_ENCODER_CONFIG, **overrides})


def _check_mapped(config):
    text, vision = config.text_config, config.vision_config
    assert config.image_token_id == _reference.IMAGE_TOKEN_ID == 128257
    assert config.scale_factor == 2
    assert config.tie_word_embeddings is False
    assert text.vocab_size == _reference.VOCAB_SIZE == 128259
    assert (text.hidden_size, text.intermediate_size) == (4096, 14336)
    assert text.num_hidden_layers == 32
    assert (text.num_attention_heads, text.num_key_value_heads) == (32, 8)
    assert text.head_dim == 128
    assert text.rms_norm_eps == 1e-5
    assert text.max_position_embeddings == 131072
    assert text.tie_word_embeddings is False
    assert text.torch_dtype == torch.bfloat16
    rope = text.rope_parameters
    assert rope["rope_type"] == "llama3"
    assert rope["rope_theta"] == 500000.0
    assert rope["factor"] == 8.0
    assert (rope["low_freq_factor"], rope["high_freq_factor"]) == (1.0, 4.0)
    assert rope["original_max_position_embeddings"] == 8192
    assert (vision.hidden_size, vision.intermediate_size) == (1152, 4304)
    assert (vision.num_hidden_layers, vision.num_attention_heads) == (27, 16)
    assert (vision.image_size, vision.patch_size) == (364, 14)
    assert vision.head_dim == 72
    assert vision.num_patches == _reference.PATCHES_PER_TILE == 676
    assert vision.merged_tokens_per_tile == _reference.TOKENS_PER_TILE == 169
    assert vision.patch_dim == 588
    assert vision.out_hidden_size == 4096
    assert vision.hidden_act == "gelu_pytorch_tanh"
    assert vision.layer_norm_eps == 1e-6


def test_from_configs_maps_checkpoint_config(config_dir, raw_config):
    """The nested config of the pinned checkpoint, as a dict and as a PretrainedConfig."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    config_module = _local_src.load("config")
    assert raw_config["architectures"] == [_reference.ARCHITECTURE]
    neuron_config = NeuronConfig()
    encoder_config = _encoder_config()
    from_dict = config_module.Idefics3Config.from_configs(
        copy.deepcopy(raw_config), neuron_config, encoder_config
    )
    _check_mapped(from_dict)
    assert from_dict.text_config.neuron_config is neuron_config
    assert from_dict.vision_config.neuron_config is encoder_config

    hf_config = AutoConfig.from_pretrained(config_dir)
    _check_mapped(config_module.Idefics3Config.from_configs(hf_config))


def test_llama3_rope_matches_transformers(raw_config):
    """The text RoPE matches the transformers Llama RoPE of the checkpoint config."""
    from transformers import LlamaConfig as HFLlamaConfig
    from transformers.models.llama.modeling_llama import (
        LlamaRotaryEmbedding as HFRotary,
    )

    config_module = _local_src.load("config")
    llama_text = _local_src.load("llama_text")
    text = config_module.Idefics3Config.from_configs(
        copy.deepcopy(raw_config)
    ).text_config
    ours = llama_text.LlamaRotaryEmbedding(text)

    hf_text = HFLlamaConfig(**raw_config["text_config"])
    hf_text.head_dim = 128
    hf = HFRotary(hf_text)
    positions = torch.tensor([0, 1, 7, 1000, 8191, 8192, 40000, 131071])
    cos, sin = ours(positions, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.zeros(1, len(positions), 128)
    hf_cos, hf_sin = hf(x, positions[None])
    torch.testing.assert_close(cos, hf_cos[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, hf_sin[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "path, value, message",
    [
        (
            ("text_config", "rope_scaling"),
            {"rope_type": "yarn", "factor": 4.0},
            "rope_type",
        ),
        (("text_config", "attention_bias"), True, "bias"),
        (("text_config", "mlp_bias"), True, "bias"),
        (("text_config", "hidden_act"), "gelu", "hidden_act"),
        (("vision_config", "hidden_act"), "gelu", "Vision hidden_act"),
        (("vision_config", "patch_size"), 15, "patch_size"),
    ],
)
def test_config_rejects_unsupported_fields(raw_config, path, value, message):
    """The config raises for a text or vision feature that the model lacks."""
    config_module = _local_src.load("config")
    config = copy.deepcopy(raw_config)
    config[path[0]][path[1]] = value
    if path[1] == "rope_scaling":
        config["text_config"].pop("rope_parameters", None)
    with pytest.raises(ValueError, match=message):
        config_module.Idefics3Config.from_configs(config)


@pytest.mark.parametrize(
    "quantization, encoder_overrides, message",
    [
        ("fp8", {}, "Quantization"),
        (None, {"num_encoder_input_buckets": None}, "num_encoder_input_buckets"),
        (None, {"encoder_attention_block_size": 2048}, "encoder_attention_block_size"),
        (None, {"num_encoder_input_buckets": [5408, 600]}, "less than one tile"),
        (None, {"mm_encoder_only": True}, "mm_encoder_only"),
        (None, {"mm_language_model_only": True}, "mm_language_model_only"),
    ],
)
def test_factory_rejects_unsupported_config(
    config_dir, quantization, encoder_overrides, message
):
    """The factory raises before it builds the model."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().Idefics3ForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(config_dir)
    neuron_config = NeuronConfig()
    neuron_config.quantization = quantization
    with pytest.raises(ValueError, match=message):
        factory._validate_config(
            hf_config, neuron_config, _encoder_config(**encoder_overrides)
        )
    with pytest.raises(ValueError, match="num_encoder_input_buckets"):
        factory._validate_config(hf_config, NeuronConfig(), None)
    # The tested setup passes.
    factory._validate_config(hf_config, NeuronConfig(), _encoder_config())


def test_prefill_chunking_needs_segmented_prefill():
    """A chunked prefill needs segmented prefill, so that it reads the cached context."""
    factory_module = _local_src.load("factory")
    check = factory_module.check_prefill_chunking
    check(2048, 2048, {}, "auto")
    check(4096, 2048, {}, "auto")
    check(1024, 4096, {"kv_segment_size_buckets": [1024]}, "auto")
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1000, 2048, {}, "auto")
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 2048, {}, "fp8_e4m3")


def test_kv_cache_dtype_must_be_bf16():
    """The attention has no KV quantization scales, so an FP8 cache is rejected."""
    factory_module = _local_src.load("factory")
    for cache_dtype in (None, "auto", "bfloat16"):
        factory_module.check_kv_cache_dtype(cache_dtype)
    for cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        with pytest.raises(ValueError, match="KV cache dtype"):
            factory_module.check_kv_cache_dtype(cache_dtype)


def test_encoder_budget_and_cache_layout(config_dir):
    """The budget and the cache blocks follow the 676-patch, 169-token tile."""
    from transformers import AutoConfig

    factory = _local_src.load().Idefics3ForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(config_dir)
    encoder_config = _encoder_config()
    assert factory.get_vision_token_merge_factor(hf_config) == 4
    # 5408 patches = 8 tiles = 1352 image tokens.
    assert factory.get_max_encoder_embed_budget(hf_config, encoder_config) == 1352
    assert factory.get_encoder_cache_block_size(hf_config, encoder_config) == 169
    assert (
        factory.get_encoder_cache_blocks_needed(hf_config, encoder_config, 2048) == 13
    )
    assert (
        factory.get_encoder_cache_block_size(
            hf_config, _encoder_config(encoder_cache_block_size=13)
        )
        == 13
    )
    with pytest.raises(ValueError, match="encoder_cache_block_size"):
        factory.get_encoder_cache_block_size(
            hf_config, _encoder_config(encoder_cache_block_size=0)
        )


def test_engine_cache_block_size(config_dir):
    """vLLM Neuron gives this model cache blocks of 676 rows (4 tiles of tokens).

    The plugin reads the cache layout hooks only for the models of its own
    registry, so for this contrib model a block has
    ``encoder_attention_block_size`` rows. ``test_tiny_model_cpu.py`` runs
    ``embed_multimodal`` and the image prefill at this block size.
    """
    from transformers import AutoConfig

    from vllm_neuron.utils.mm_utils import get_encoder_cache_block_size

    hf_config = AutoConfig.from_pretrained(config_dir)
    block_size = get_encoder_cache_block_size(hf_config, _encoder_config())
    assert block_size == _reference.PATCHES_PER_TILE == 676


@pytest.mark.parametrize("block_size", [1, 13, 169, 200, 676, 1000])
def test_image_cache_rows_are_the_rows_the_runner_reads(block_size):
    """``embed_multimodal`` writes each image token to the row the runner reads.

    Two images of 5 and 3 tiles get their blocks as ``embed_multimodal``
    allocates them. ``image_cache_rows`` gives the row of each token of each
    tile, and ``encoder_cache_item_rows`` of the model runner gives the rows
    that the prefill reads for the image, from the stored
    ``tokens_per_block``. The two agree token by token, no two tokens share a
    row, and no token row is in the scratch block.
    """
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks
    from vllm_neuron.vllm.worker.neuron_model_runner import encoder_cache_item_rows

    model_module = _local_src.load("model")
    merged = _reference.TOKENS_PER_TILE
    tiles = [5, 3]
    needed = sum(-(-n * merged // block_size) for n in tiles)
    cache = EncoderCacheBlocks(
        num_blocks=needed + 1,
        block_size=block_size,
        fat_dim=8,
        dtype=torch.bfloat16,
        device="cpu",
        min_hold_time_ms=0,
    )
    written = []
    for i, n_tiles in enumerate(tiles):
        mm_hash = f"image{i}"
        tokens_per_block = cache.dense_tokens_per_block(n_tiles * merged, block_size)
        ids = cache.allocate(mm_hash, tokens_per_block)
        rows = model_module.image_cache_rows(ids, n_tiles, merged, block_size)
        assert rows.shape == (n_tiles, merged)
        read = encoder_cache_item_rows(
            cache.get_block_ids(mm_hash),
            cache.get_tokens_per_block(mm_hash),
            block_size,
        )
        assert torch.equal(rows.reshape(-1), read)
        written.append(read)
    rows = torch.cat(written)
    assert rows.unique().numel() == rows.numel() == sum(tiles) * merged
    assert not torch.any(rows // block_size == cache.scratch_block_id)


def test_image_prompt_expansion(config_dir):
    """The test image gives 5 full tiles, and vLLM expands <image> to the HF ids."""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    processor = _reference.load_processor(config_dir)
    image = _reference.make_image()
    prompt = _reference.image_prompt(
        processor, "Describe the shapes in the picture.", image
    )
    ids, collapsed = prompt["ids"], prompt["collapsed_ids"]
    assert tuple(prompt["pixel_values"].shape) == (1, 5, 3, 364, 364)
    assert bool(prompt["pixel_attention_mask"].all())
    assert ids.count(_reference.IMAGE_TOKEN_ID) == _reference.IMAGE_TOKENS == 845
    assert collapsed.count(_reference.IMAGE_TOKEN_ID) == 1
    assert len(ids) == 904

    # vLLM's Idefics3 processor replaces the one <image> id with the token ids
    # of get_image_repl, tokenized without special tokens.
    model_config = ModelConfig(
        model=config_dir,
        tokenizer=config_dir,
        mm_processor_kwargs=_reference.MM_PROCESSOR_KWARGS,
        limit_mm_per_prompt={"image": 1},
        dtype="bfloat16",
    )
    info = MULTIMODAL_REGISTRY.create_processor(model_config).info
    hf_processor = info.get_hf_processor(**_reference.MM_PROCESSOR_KWARGS)
    size = dict(image_width=image.width, image_height=image.height)
    kwargs = dict(processor=hf_processor, mm_kwargs=_reference.MM_PROCESSOR_KWARGS)
    assert info.get_num_patches(**size, **kwargs) == _reference.TILES_PER_IMAGE
    replacement = processor.tokenizer(
        info.get_image_repl(**size, **kwargs), add_special_tokens=False
    )["input_ids"]
    at = collapsed.index(_reference.IMAGE_TOKEN_ID)
    assert collapsed[:at] + replacement + collapsed[at + 1 :] == ids
