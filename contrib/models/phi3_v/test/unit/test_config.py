# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks, weight mappings and image-token math. CPU only.

These tests read the config, code, processor and tokenizer files of the pinned
checkpoint (no weights):

1. ``Phi3VConfig.from_configs`` maps the real config from a dict, a
   ``PretrainedConfig`` and a directory to the same values.
2. The config and the factory reject what the model does not implement.
3. The weight mappings name only tensors of the checkpoint, and every
   checkpoint tensor has a mapping except the unused last CLIP layer and the
   CLIP ``post_layernorm``.
4. The image-token count, the HD gather plan and the encoder grouping agree
   with the checkpoint's processor for the test image.
5. vLLM's Phi-3-Vision processor expands the ``<|image_1|>`` placeholder of the
   chat prompt to the token ids of the HF processor.
6. The LongRoPE tables match ``transformers`` for short positions, around
   ``original_max_position_embeddings`` and for long positions.
7. The padded head layout pairs the same RoPE elements as the 96-wide head.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi3_v/test/unit -v
"""

import copy
import importlib.util
import pathlib
import sys
import types

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_phi3_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("phi3_v_reference")

#: The single-node tensor parallel size of the integration test.
TP_SIZE = 16
ENCODER_BUCKET = 20


@pytest.fixture(scope="module")
def config_dir() -> str:
    return _reference.resolve_config_dir()


@pytest.fixture(scope="module")
def raw(config_dir) -> dict:
    return _reference.read_config(config_dir)


def _check_parsed(cfg):
    tc, vc = cfg.text_config, cfg.vision_config
    assert (tc.hidden_size, tc.intermediate_size, tc.num_hidden_layers) == (
        3072,
        8192,
        32,
    )
    assert (tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim) == (
        32,
        32,
        96,
    )
    assert tc.vocab_size == _reference.VOCAB_SIZE
    assert tc.torch_dtype == torch.bfloat16
    assert tc.rope_theta == 10000.0
    assert (tc.original_max_position_embeddings, tc.max_position_embeddings) == (
        4096,
        131072,
    )
    assert len(tc.rope_scaling["short_factor"]) == 48
    assert len(tc.rope_scaling["long_factor"]) == 48
    # sqrt(1 + ln(131072 / 4096) / ln(4096))
    assert tc.rope_attention_factor() == pytest.approx(1.190238, abs=1e-6)
    assert tc.tie_word_embeddings is False
    assert cfg.image_token_id == _reference.IMAGE_TOKEN_ID

    # CLIP ViT-L/14-336. layer_idx -2 reads the output of layer 22.
    assert (vc.hidden_size, vc.num_attention_heads, vc.num_layers_to_run) == (
        1024,
        16,
        23,
    )
    assert vc.hd_transform_order == "sub_glb"
    assert vc.projection_cls == "mlp"
    assert vc.text_hidden_size == 3072
    assert vc.torch_dtype == torch.bfloat16


def test_config_from_each_form(config_dir, raw):
    """A dict, the remote PretrainedConfig and a directory give the same config."""
    from transformers import AutoConfig

    config_module = _local_src.load("config")
    hf_config = AutoConfig.from_pretrained(config_dir, trust_remote_code=True)
    for source in (raw, hf_config, config_dir):
        _check_parsed(config_module.Phi3VConfig.from_configs(source))


def test_tp16_head_split(raw):
    """TP 16 is the largest degree: the 16 CLIP heads bound it."""
    config_module = _local_src.load("config")
    cfg = config_module.Phi3VConfig.from_configs(raw)
    tc, vc = cfg.text_config, cfg.vision_config
    assert vc.num_attention_heads % TP_SIZE == 0
    assert vc.num_attention_heads // TP_SIZE == 1
    # 32 Q heads and 32 KV heads: 2 of each on every rank.
    assert tc.num_attention_heads // TP_SIZE == 2
    assert tc.num_key_value_heads // TP_SIZE == 2
    assert tc.vocab_size % TP_SIZE == 0
    assert tc.intermediate_size % TP_SIZE == 0
    assert vc.intermediate_size % TP_SIZE == 0
    assert tc.hidden_size % TP_SIZE == 0


def _with(raw: dict, **changes) -> dict:
    out = copy.deepcopy(raw)
    out.update(changes)
    return out


def test_config_rejects_unsupported(raw):
    """The config rejects settings that the model does not implement."""
    config_module = _local_src.load("config")
    Phi3VConfig = config_module.Phi3VConfig

    cases = [
        (_with(raw, model_type="phi3"), "model_type"),
        (_with(raw, hidden_act="gelu"), "hidden_act"),
        (_with(raw, sliding_window=2048), "sliding_window"),
        (
            _with(raw, rope_scaling={**raw["rope_scaling"], "type": "yarn"}),
            "rope_scaling type",
        ),
        (
            _with(
                raw,
                rope_scaling={
                    **raw["rope_scaling"],
                    "short_factor": raw["rope_scaling"]["short_factor"][:47],
                },
            ),
            "short_factor",
        ),
        (
            _with(
                raw, embd_layer={**raw["embd_layer"], "hd_transform_order": "glb_sub"}
            ),
            "hd_transform_order",
        ),
        (
            _with(raw, embd_layer={**raw["embd_layer"], "projection_cls": "linear"}),
            "projection_cls",
        ),
        (
            _with(raw, embd_layer={**raw["embd_layer"], "use_hd_transform": False}),
            "use_hd_transform",
        ),
        (
            _with(
                raw,
                img_processor={**raw["img_processor"], "model_name": "openai/clip-b"},
            ),
            "model_name",
        ),
    ]
    for config, match in cases:
        with pytest.raises(ValueError, match=match):
            Phi3VConfig.from_configs(config)


def test_factory_rejects_unsupported_config():
    """The factory rejects quantization, a missing encoder config and EPD roles."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    factory = _local_src.load().Phi3VForCausalLM
    encoder = EncoderNeuronConfig(num_encoder_input_buckets=[ENCODER_BUCKET])
    factory._validate_config(NeuronConfig(), encoder)
    factory._validate_config(types.SimpleNamespace(quantization="bf16"), encoder)
    with pytest.raises(ValueError, match="not supported"):
        factory._validate_config(types.SimpleNamespace(quantization="fp8"), encoder)
    with pytest.raises(ValueError, match="num_encoder_input_buckets"):
        factory._validate_config(NeuronConfig(), None)
    with pytest.raises(ValueError, match="num_encoder_input_buckets"):
        factory._validate_config(NeuronConfig(), EncoderNeuronConfig())
    for role in ("mm_encoder_only", "mm_language_model_only"):
        roled = EncoderNeuronConfig(num_encoder_input_buckets=[ENCODER_BUCKET])
        setattr(roled, role, True)
        with pytest.raises(ValueError, match=role):
            factory._validate_config(NeuronConfig(), roled)


def test_prefill_chunking_check():
    """A chunked prefill needs segmented prefill, which attends to the cache."""
    factory_module = _local_src.load("factory")
    check = factory_module.check_prefill_chunking
    check(4096, 4096, None)
    check(8192, 4096, None)
    check(1024, 4096, [1024])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 4096, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1024, 4096, [])


def test_weight_mappings_cover_checkpoint(config_dir):
    """Every mapped key is a checkpoint tensor, and only unused tensors are unmapped."""
    model_module = _local_src.load("model")
    encoder_module = _local_src.load("vision_encoder")
    weight_map = _reference.read_weight_map(config_dir)
    assert len(weight_map) == 592

    text = model_module.Phi3VForCausalLM.build_text_weight_mappings(32, False)
    vision = encoder_module.Phi3VImageEncoder.build_weight_mappings(23)
    mapped: set[str] = set()
    for value in list(text.values()) + list(vision.values()):
        mapped.update([value] if isinstance(value, str) else value)

    missing = sorted(k for k in mapped if k not in weight_map)
    assert not missing, f"Mapped keys are not in the checkpoint: {missing[:10]}"

    clip = f"{_reference.HF_VISION_PREFIX}.img_processor.vision_model"
    last_layer = f"{clip}.encoder.layers.23."
    unmapped = sorted(k for k in weight_map if k not in mapped)
    assert [k for k in unmapped if not k.startswith(last_layer)] == [
        f"{clip}.post_layernorm.bias",
        f"{clip}.post_layernorm.weight",
    ]
    assert len([k for k in unmapped if k.startswith(last_layer)]) == 16
    # The tied-embedding form maps the lm_head to the token embedding.
    tied = model_module.Phi3VForCausalLM.build_text_weight_mappings(32, True)
    assert tied["lm_head.weight"] == "model.embed_tokens.weight"


def test_image_tokens_and_gather_plan(config_dir):
    """The test image: the processor, the token formula and the HD plan agree."""
    config_module = _local_src.load("config")
    encoder_module = _local_src.load("vision_encoder")
    model_module = _local_src.load("model")

    processor = _reference.load_processor(config_dir)
    image = _reference.make_test_image()
    enc = _reference.encode_image_prompt(processor, "Describe the image.", image)
    h, w = (int(v) for v in enc["image_sizes"][0])
    assert (h, w) == (1008, 1344)
    grid = (h // 336, w // 336)
    assert grid == (3, 4)
    # num_crops 16 pads the crops to 17: the global crop and up to 16 sub crops.
    assert tuple(enc["pixel_values"].shape) == (1, 17, 3, 336, 336)

    hf_ids = enc["input_ids"][0].tolist()
    count = config_module.num_image_tokens(*grid)
    assert count == 1921
    assert sum(1 for i in hf_ids if i < 0) == count
    # The image tokens are one run.
    first = next(i for i, t in enumerate(hf_ids) if t < 0)
    assert all(t < 0 for t in hf_ids[first : first + count])

    indices, counts = encoder_module.build_hd_gather_plan([grid], ENCODER_BUCKET)
    assert counts == [count]
    assert indices.shape[0] == config_module.num_gather_rows(ENCODER_BUCKET) == 3200
    zero_row = ENCODER_BUCKET * 144 + 2
    assert torch.all(indices[count:] == zero_row)
    assert int(indices[:count].max()) <= ENCODER_BUCKET * 144 + 1

    # The largest image of the processor (16 sub crops) fits one bucket.
    largest = max(
        config_module.num_image_tokens(a, b)
        for a in range(1, 17)
        for b in range(1, 17)
        if a * b <= 16
    )
    assert largest == config_module.num_image_tokens(16, 1) == 2653
    assert largest <= config_module.num_gather_rows(ENCODER_BUCKET)
    assert model_module.plan_image_groups([17, 13, 5], [ENCODER_BUCKET]) == [
        ([0], 20),
        ([1, 2], 20),
    ]
    with pytest.raises(ValueError, match="largest encoder bucket"):
        model_module.plan_image_groups([21], [ENCODER_BUCKET])


@pytest.mark.timeout(1200)
def test_vllm_processor_expands_like_hf(config_dir):
    """vLLM's processor turns the chat prompt into the HF processor's token ids."""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    processor = _reference.load_processor(config_dir)
    image = _reference.make_test_image()
    enc = _reference.encode_image_prompt(processor, "Describe the image.", image)
    hf_ids = _reference.to_vllm_ids(enc["input_ids"][0].tolist())

    model_config = ModelConfig(
        model=config_dir,
        tokenizer=config_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
    )
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    mm_items = mm_processor.info.parse_mm_data({"image": [image]})
    result = mm_processor(enc["prompt_token_ids"], mm_items)
    assert list(result["prompt_token_ids"]) == hf_ids


@pytest.mark.parametrize("start,length", [(0, 1024), (4090, 16), (8000, 64)])
def test_longrope_matches_transformers(raw, start, length):
    """The LongRoPE tables match transformers for short, boundary and long positions."""
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    config_module = _local_src.load("config")
    model_module = _local_src.load("model")
    hf_rope = Phi3RotaryEmbedding(config=_reference.build_hf_text_config(raw))
    rope = model_module.Phi3VLongRoPE(config_module.Phi3VTextConfig.from_hf_config(raw))

    # transformers selects the factor set from the whole sequence, so it gets
    # the positions [0, end). The model gets the positions of one step only;
    # a step that ends after 4096 has a long position, so both select the
    # long set.
    end = start + length
    full = torch.arange(end).view(1, -1)
    dummy = torch.zeros(1, end, 3072, dtype=torch.float32)
    cos_hf, sin_hf = hf_rope(dummy, full)
    cos, sin = rope(torch.arange(start, end), torch.float32)
    torch.testing.assert_close(cos, cos_hf[0, start:end], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, sin_hf[0, start:end], rtol=1e-5, atol=1e-5)


def test_padded_head_layout_keeps_rope_pairs():
    """Rotating the padded head equals rotating the 96-wide head, then padding."""
    loaders = _local_src.load("weight_loaders")
    model_module = _local_src.load("model")
    torch.manual_seed(0)
    q = torch.randn(5, 96)
    angle = torch.randn(5, 48)
    cos96 = torch.cat([angle.cos(), angle.cos()], dim=-1)
    sin96 = torch.cat([angle.sin(), angle.sin()], dim=-1)
    rotated = q * cos96 + model_module._rotate_half(q) * sin96

    pad = lambda t: loaders.pad_head_dim(t, 1, 96, 128)  # noqa: E731
    padded = pad(q) * pad(cos96) + model_module._rotate_half(pad(q)) * pad(sin96)
    torch.testing.assert_close(padded, pad(rotated))
    # The layout: [d0..d47, 0 x 16, d48..d95, 0 x 16].
    x = pad(torch.arange(1.0, 97.0).view(1, 96))[0]
    assert x[:48].tolist() == list(range(1, 49))
    assert torch.all(x[48:64] == 0)
    assert x[64:112].tolist() == list(range(49, 97))
    assert torch.all(x[112:] == 0)
