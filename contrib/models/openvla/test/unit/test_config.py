# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config mapping and the rejected settings of the OpenVLA contrib model. CPU only.

These tests check:

1. ``OpenVLAConfig.from_configs`` maps the pinned ``config.json`` (through
   vLLM's ``OpenVLAConfig``, the config class that the engine uses) to the
   Llama-2-7B text geometry and the DINOv2 + SigLIP vision geometry.
2. The config rejects a text model that is not a plain Llama-2 decoder and a
   vision backbone other than the fused ``dinosiglip-vit-so-224px`` one.
3. The factory rejects the Neuron settings that the model does not
   implement, and the engine settings under which a prefill would miss
   cached context.
4. The patch flattening of the vision input agrees with the timm ``Conv2d``
   patch embedding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/openvla/test/unit -v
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
    name = "contrib_openvla_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("openvla_reference")
_config = _local_src.load("config")
_factory = _local_src.load("factory")


def _hf_config(**overrides):
    """vLLM's ``OpenVLAConfig`` of the pinned config.json, with overrides."""
    from vllm.transformers_utils.configs.openvla import OpenVLAConfig

    fields = copy.deepcopy(_reference.PINNED_CONFIG)
    text_overrides = overrides.pop("text_config", {})
    fields["text_config"].update(text_overrides)
    fields.update(overrides)
    return OpenVLAConfig(**fields)


def _encoder_config(**fields):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    values = {
        "tp_size": 16,
        "num_encoder_input_buckets": [256],
        "encoder_attention_block_size": 256,
    }
    values.update(fields)
    return EncoderNeuronConfig(**values)


def test_registry_and_config_map_the_pinned_checkpoint():
    """The pinned config gives the Llama-2-7B and dinosiglip-224px geometry."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    nc = NeuronConfig()
    enc = _encoder_config()
    cfg = _config.OpenVLAConfig.from_configs(_hf_config(), nc, enc)

    text = cfg.text_config
    assert (text.vocab_size, text.hidden_size, text.intermediate_size) == (
        32064,
        4096,
        11008,
    )
    assert (text.num_hidden_layers, text.num_attention_heads) == (32, 32)
    assert (text.num_key_value_heads, text.head_dim) == (32, 128)
    assert text.max_position_embeddings == 2048
    assert text.rms_norm_eps == 1e-6
    assert text.rope_theta == 10000.0
    assert text.torch_dtype == torch.bfloat16
    assert text.neuron_config is nc

    vision = cfg.vision_config
    assert vision.neuron_config is enc
    assert (vision.image_size, vision.patch_size, vision.num_patches) == (224, 14, 256)
    assert (vision.patch_dim, vision.fused_patch_dim) == (588, 1176)
    assert vision.vision_dim == 2176
    assert vision.text_hidden_size == 4096
    dino, siglip = vision.featurizer, vision.fused_featurizer
    assert (dino.hidden_size, dino.num_heads, dino.intermediate_size) == (
        1024,
        16,
        4096,
    )
    assert (dino.depth, dino.num_used_blocks, dino.num_prefix_tokens) == (24, 23, 5)
    assert dino.layer_scale
    assert dino.checkpoint_prefix == "vision_backbone.featurizer"
    assert (siglip.hidden_size, siglip.num_heads) == (1152, 16)
    assert (siglip.intermediate_size, siglip.head_dim) == (4304, 72)
    assert (siglip.depth, siglip.num_used_blocks, siglip.num_prefix_tokens) == (
        27,
        26,
        0,
    )
    assert not siglip.layer_scale
    assert siglip.checkpoint_prefix == "vision_backbone.fused_featurizer"
    # vLLM's config class gives the image token id of the processor.
    assert cfg.image_token_id == _reference.IMAGE_TOKEN_ID


def test_raw_config_dict_maps_like_the_config_class():
    """The config.json dict, without transformers defaults, maps the same way."""
    from_dict = _config.OpenVLAConfig.from_configs(
        copy.deepcopy(_reference.PINNED_CONFIG)
    )
    from_class = _config.OpenVLAConfig.from_configs(_hf_config())
    assert from_dict.text_config == from_class.text_config
    assert from_dict.vision_config == from_class.vision_config
    assert from_dict.image_token_id == from_class.image_token_id


@pytest.mark.parametrize(
    "text_config, message",
    [
        ({"hidden_act": "gelu"}, "silu"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"tie_word_embeddings": True}, "ties the word embeddings"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "RoPE type"),
        ({"head_dim": 64}, "head_dim"),
    ],
)
def test_config_rejects_other_text_models(text_config, message):
    """A text model that is not a plain Llama-2 decoder is refused."""
    raw = copy.deepcopy(_reference.PINNED_CONFIG)
    raw["text_config"].update(text_config)
    with pytest.raises(NotImplementedError, match=message):
        _config.OpenVLATextConfig.from_configs(raw)


def test_config_rejects_quantized_checkpoint():
    raw = copy.deepcopy(_reference.PINNED_CONFIG)
    raw["quantization_config"] = {"quant_method": "fp8"}
    with pytest.raises(ValueError, match="quantization_config"):
        _config.OpenVLATextConfig.from_configs(raw)
    with pytest.raises(ValueError, match="no text_config"):
        _config.OpenVLATextConfig.from_configs({"architectures": ["x"]})


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"use_fused_vision_backbone": False}, "fused vision backbone"),
        (
            {"timm_model_ids": ["vit_large_patch14_reg4_dinov2.lvd142m"] * 2},
            "timm_model_ids",
        ),
        ({"image_sizes": [384, 384]}, "image_sizes"),
        ({"timm_override_act_layers": ["quick_gelu", None]}, "exact GELU"),
    ],
)
def test_config_rejects_other_vision_backbones(overrides, message):
    """Only the fused dinosiglip-vit-so-224px backbone is accepted."""
    raw = copy.deepcopy(_reference.PINNED_CONFIG)
    raw.update(overrides)
    with pytest.raises(NotImplementedError, match=message):
        _config.OpenVLAVisionConfig.from_configs(raw, 4096)


def _validate(text=None, encoder="default"):
    from vllm_neuron.model.neuron_config import NeuronConfig

    encoder_config = _encoder_config() if encoder == "default" else encoder
    _factory.OpenVLAForActionPrediction._validate_config(
        _hf_config(), text or NeuronConfig(), encoder_config
    )


def test_factory_accepts_the_tested_setup():
    _validate()


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"quantization": "fp8"}, "Quantization"),
        ({"attention_dp_size": 2}, "attention_dp_size"),
        ({"embedding_dp_size": 2}, "embedding_dp_size"),
        ({"mlp_dp_size": 2}, "mlp_dp_size"),
        ({"lm_head_dp_size": 2}, "lm_head_dp_size"),
        ({"fp8_packed_kv": True}, "fp8_packed_kv"),
        ({"gk_decode": True}, "gk_decode"),
        ({"enable_decode_sequence_parallel": True}, "enable_decode_sequence"),
        ({"kv_segment_size_buckets": [512]}, "segmented prefill"),
    ],
)
def test_factory_rejects_unsupported_neuron_config(fields, message):
    """Each Neuron feature that the model does not implement is refused."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    nc = NeuronConfig()
    for name, value in fields.items():
        setattr(nc, name, value)
    with pytest.raises(ValueError, match=message):
        _validate(text=nc)


@pytest.mark.parametrize(
    "encoder, message",
    [
        (None, "needs an encoder config"),
        ({"encoder_attention_block_size": 512}, "encoder_attention_block_size"),
        ({"num_encoder_input_buckets": [300]}, "multiples of 256"),
        ({"tp_size": 4, "dp_size": 4}, "data-parallel degree"),
    ],
)
def test_factory_rejects_unsupported_encoder_config(encoder, message):
    """The encoder config must hold whole images and shard over all ranks."""
    encoder_config = None if encoder is None else _encoder_config(**encoder)
    with pytest.raises(ValueError, match=message):
        _validate(encoder=encoder_config)


def test_factory_rejects_a_disaggregated_encoder():
    enc = _encoder_config()
    enc.mm_encoder_only = True
    with pytest.raises(NotImplementedError, match="disaggregated encoder"):
        _validate(encoder=enc)


def test_prefill_must_fit_one_step():
    """Chunked prefill, segmented prefill and prefix caching are refused."""
    check = _factory.check_prefill_in_one_step
    check(2048, 2048, False, False)
    check(4096, 2048, False, False)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(2048, 2048, True, False)
    with pytest.raises(ValueError, match="smaller than max_model_len"):
        check(1024, 2048, False, False)
    with pytest.raises(ValueError, match="prefix caching"):
        check(2048, 2048, False, True)


def _engine_config(**fields):
    values = {
        "cache_config": SimpleNamespace(
            cache_dtype="auto", enable_prefix_caching=False
        ),
        "speculative_config": None,
        "parallel_config": SimpleNamespace(decode_context_parallel_size=1),
        "model_config": SimpleNamespace(max_model_len=2048),
        "scheduler_config": SimpleNamespace(max_num_batched_tokens=2048),
        "additional_config": {"neuron_config": {}},
    }
    values.update(fields)
    return SimpleNamespace(**values)


def test_engine_config_checks():
    """The engine settings of the tested setup pass, and the others fail."""
    check = _factory.check_engine_config
    check(None)
    check(_engine_config())
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        check(
            _engine_config(
                cache_config=SimpleNamespace(
                    cache_dtype="fp8", enable_prefix_caching=False
                )
            )
        )
    with pytest.raises(ValueError, match="prefix caching"):
        check(
            _engine_config(
                cache_config=SimpleNamespace(
                    cache_dtype="auto", enable_prefix_caching=True
                )
            )
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        check(_engine_config(speculative_config=object()))
    with pytest.raises(ValueError, match="decode context parallelism"):
        check(
            _engine_config(
                parallel_config=SimpleNamespace(decode_context_parallel_size=2)
            )
        )
    # A step budget below max_model_len turns the runner's segmented prefill on.
    with pytest.raises(ValueError, match="segmented prefill"):
        check(
            _engine_config(
                scheduler_config=SimpleNamespace(max_num_batched_tokens=1024)
            )
        )
    with pytest.raises(ValueError, match="segmented prefill"):
        check(
            _engine_config(
                additional_config={"neuron_config": {"kv_segment_size_buckets": [512]}}
            )
        )


def test_patchify_matches_conv_patch_embedding():
    """The flat patches times the loaded weight equal the timm ``Conv2d``."""
    vision_encoder = _local_src.load("vision_encoder")
    weight_loaders = _local_src.load("weight_loaders")

    gen = torch.Generator().manual_seed(42)
    pixels = torch.randn(2, 6, 224, 224, generator=gen)
    patches = vision_encoder.patchify_pixel_values(pixels)
    assert patches.shape == (2, 256, 1176)

    loader = weight_loaders.patch_embed_loader()
    for tower, col in ((0, 0), (1, 588)):
        w = torch.randn(32, 3, 14, 14, generator=gen)
        b = torch.randn(32, generator=gen)
        conv = torch.nn.functional.conv2d(
            pixels[:, 3 * tower : 3 * tower + 3], w, b, stride=14
        )
        expected = conv.flatten(2).transpose(1, 2)
        actual = patches[:, :, col : col + 588] @ loader.transform([w], 0) + b
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    with pytest.raises(ValueError, match="pixel_values"):
        vision_encoder.patchify_pixel_values(torch.zeros(1, 3, 224, 224))


def test_vision_qkv_loader_takes_the_heads_of_each_rank():
    """Rank r gets its heads from each of the Q, K and V parts of timm's qkv."""
    weight_loaders = _local_src.load("weight_loaders")
    hidden, heads, ranks = 8, 4, 2
    head_dim = hidden // heads
    hpr = heads // ranks
    weight = torch.arange(3 * hidden * hidden, dtype=torch.float32).reshape(
        3 * hidden, hidden
    )
    bias = torch.arange(3 * hidden, dtype=torch.float32)
    w_loader = weight_loaders.vis_qkv_weight_loader(hpr, head_dim, hidden)
    b_loader = weight_loaders.vis_qkv_bias_loader(hpr, head_dim, hidden)
    local = hpr * head_dim
    shards_w = [w_loader.transform([weight], r) for r in range(ranks)]
    shards_b = [b_loader.transform([bias], r) for r in range(ranks)]
    for part in range(3):
        cols = slice(part * local, (part + 1) * local)
        rows = slice(part * hidden, (part + 1) * hidden)
        assert torch.equal(torch.cat([w[:, cols] for w in shards_w], 1).T, weight[rows])
        assert torch.equal(torch.cat([b[cols] for b in shards_b]), bias[rows])
