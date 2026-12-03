# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, factory checks, weight mappings and vision helpers of dots.ocr. CPU only.

1. ``test_config_maps_checkpoint``: ``DotsOCRConfig.from_configs`` maps the
   pinned ``config.json``, from the remote-code config class that vLLM parses
   with ``trust_remote_code``, from a dict, and from the file path.
2. ``test_factory_rejects_unsupported_config``: the factory rejects each
   setting that the model does not implement.
3. ``test_prefill_chunking_check``: a chunked prefill without segmented
   prefill is rejected.
4. ``test_weight_mappings_cover_checkpoint``: the text and vision mappings
   read every tensor of the pinned checkpoint, and only those.
5. The vision helpers: one image per attention block, the encoder runs of one
   step, the attention bounds, and the 2D RoPE against the remote-code vision
   tower of the checkpoint.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/dots_ocr/test/unit -v
"""

import copy
import importlib.util
import json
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
    name = "contrib_dots_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("dots_ocr_reference")

EXPECTED_TEXT = {
    "vocab_size": 151936,
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": False,
    "attention_bias": True,
    "image_token_id": _reference.IMAGE_TOKEN_ID,
}
EXPECTED_VISION = {
    "embed_dim": 1536,
    "hidden_size": 1536,
    "intermediate_size": 4224,
    "num_hidden_layers": 42,
    "num_attention_heads": 12,
    "head_dim": 128,
    "patch_size": 14,
    "temporal_patch_size": 1,
    "spatial_merge_size": 2,
    "rms_norm_eps": 1e-5,
    "post_norm": True,
    "use_bias": False,
    "patch_dim": 3 * 14 * 14,
}


def _encoder_config(**kwargs):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    args = {
        "num_encoder_input_buckets": [2048],
        "encoder_attention_block_size": 2048,
        "tp_size": 2,
    }
    args.update(kwargs)
    return EncoderNeuronConfig(**args)


def _config_dir() -> str:
    """A directory with the pinned config.json and its remote config code."""
    path = pathlib.Path(_reference.checkpoint_file("config.json")).parent
    _reference.checkpoint_file("configuration_dots.py")
    return str(path)


def test_config_maps_checkpoint():
    """from_configs maps the pinned config.json, from every caller form."""
    from transformers import AutoConfig

    DotsOCRConfig = _local_src.load("config").DotsOCRConfig
    raw = _reference.load_config_dict()
    assert raw["architectures"] == [_reference.ARCHITECTURE]
    assert "quantization_config" not in raw
    config_dir = _config_dir()

    # vLLM builds the HF config with the checkpoint's remote config code.
    hf_config = AutoConfig.from_pretrained(config_dir, trust_remote_code=True)
    assert type(hf_config).__name__ == "DotsOCRConfig"
    sources = (hf_config, raw, str(pathlib.Path(config_dir) / "config.json"))
    for source in sources:
        cfg = DotsOCRConfig.from_configs(
            source, encoder_neuron_config=_encoder_config()
        )
        for key, value in EXPECTED_TEXT.items():
            assert getattr(cfg, key) == pytest.approx(value), key
        assert cfg.torch_dtype == torch.bfloat16
        for key, value in EXPECTED_VISION.items():
            assert getattr(cfg.vision_config, key) == pytest.approx(value), key
        assert cfg.vision_config.neuron_config.tp_size == 2
    # Without an encoder config, the config has no vision part.
    assert DotsOCRConfig.from_configs(raw).vision_config is None


def _raw_with(**overrides) -> dict:
    raw = copy.deepcopy(_reference.load_config_dict())
    raw.update(overrides)
    return raw


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"torch_dtype": "float32"}, "bfloat16"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "default RoPE"),
        ({"attention_bias": False}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
    ],
)
def test_factory_rejects_unsupported_hf_config(overrides, match):
    """The factory rejects the checkpoint settings that the model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().DotsOCRForCausalLM
    with pytest.raises(ValueError, match=match):
        Factory._validate_config(
            _raw_with(**overrides), NeuronConfig(), _encoder_config()
        )


def test_factory_rejects_unsupported_config():
    """The factory rejects quantization, a missing encoder config and other encoders."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().DotsOCRForCausalLM
    raw = _reference.load_config_dict()
    with pytest.raises(ValueError, match="Quantization"):
        Factory._validate_config(
            raw, NeuronConfig(quantization="fp8"), _encoder_config()
        )
    with pytest.raises(ValueError, match="encoder_neuron_config"):
        Factory._validate_config(raw, NeuronConfig(), None)
    for role in ("mm_encoder_only", "mm_language_model_only"):
        with pytest.raises(ValueError, match="one engine"):
            Factory._validate_config(
                raw, NeuronConfig(), _encoder_config(**{role: True})
            )
    two_sizes = _encoder_config(
        num_encoder_input_buckets=None,
        encoder_attention_block_size=1024,
        encoder_graph_shapes=[[1024, 2], [2048, 1]],
    )
    with pytest.raises(ValueError, match="one encoder attention block size"):
        Factory._validate_config(raw, NeuronConfig(), two_sizes)
    with pytest.raises(ValueError, match="does not read encoder_cache_block_size"):
        Factory._validate_config(
            raw, NeuronConfig(), _encoder_config(encoder_cache_block_size=1)
        )
    Factory._validate_config(raw, NeuronConfig(), _encoder_config())
    Factory._validate_config(raw, NeuronConfig(quantization="bf16"), _encoder_config())


def test_prefill_chunking_check():
    """A prefill chunk without segmented prefill is rejected."""
    check = _local_src.load("factory").check_prefill_chunking
    check({}, 2048, 2048, "auto")
    check({}, 4096, 2048, "auto")
    # 1024 is a supported segment size, so the runner turns segmented prefill on.
    check({}, 1024, 2048, "auto")
    check({"kv_segment_size_buckets": [1024]}, 1024, 2048, "auto")
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check({}, 1000, 2048, "auto")
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check({}, 1024, 2048, "fp8_e4m3")


def test_weight_mappings_cover_checkpoint():
    """The text and vision mappings read every checkpoint tensor."""
    model_module = _local_src.load("model")
    vision_module = _local_src.load("vision_encoder")
    raw = _reference.load_config_dict()

    text = model_module.DotsOCRForCausalLM.build_text_weight_mappings(
        raw["num_hidden_layers"], raw["tie_word_embeddings"]
    )
    vision = vision_module.DotsVisionModel.build_weight_mappings(
        raw["vision_config"]["num_hidden_layers"]
    )
    used = set()
    for source in list(text.values()) + list(vision.values()):
        used.update(source if isinstance(source, list) else [source])
    with open(_reference.checkpoint_file("model.safetensors.index.json")) as f:
        keys = set(json.load(f)["weight_map"])
    assert used == keys, (
        f"Mapped but missing: {sorted(used - keys)[:8]}; "
        f"not mapped: {sorted(keys - used)[:8]}"
    )
    assert text["lm_head.weight"] == "lm_head.weight"


# =============================================================================
# Vision helpers
# =============================================================================


def test_one_image_per_block():
    """Each image takes its own block, and an image larger than a block fails."""
    utils = _local_src.load("vision_utils")
    assignment = utils.one_image_per_block([1024, 512], 2048, 3)
    assert assignment.bins == [[0], [1], []]
    assert (assignment.num_blocks, assignment.block_size) == (3, 2048)
    with pytest.raises(ValueError, match="more than the encoder attention block"):
        utils.one_image_per_block([2049], 2048, 1)
    with pytest.raises(ValueError, match="encoder graph has 1"):
        utils.one_image_per_block([1024, 1024], 2048, 1)


def test_encoder_runs_fit_one_bucket():
    """The images of one step split into runs that each fit one graph."""
    utils = _local_src.load("vision_utils")
    # One 2048-patch bucket has one block: one image per run.
    assert utils.split_into_runs([1024, 256, 2048], [2048], 2048) == [[0], [1], [2]]
    # A 4096-patch bucket has two blocks.
    assert utils.split_into_runs([1024, 256, 2048], [4096], 2048) == [[0, 1], [2]]
    assert utils.select_vision_bucket(1024, [2048, 4096], 2048) == (2048, 1)
    assert utils.select_vision_bucket(1024, [2048, 4096], 2048, min_blocks=2) == (
        4096,
        2,
    )
    with pytest.raises(ValueError, match="No vision bucket"):
        utils.select_vision_bucket(4097, [2048, 4096], 2048)


def test_block_bounds_and_packing():
    """Each image attends to itself only, and padding rows attend to nothing."""
    utils = _local_src.load("vision_utils")
    grid = torch.tensor([[1, 2, 4], [1, 2, 2]])
    tokens = [8, 4]
    assignment = utils.one_image_per_block(tokens, 16, 3)
    bound_min, bound_max = utils.compute_block_bounds(tokens, assignment, grid)
    assert bound_min[0, :8, 0].tolist() == [0] * 8
    assert bound_max[0, :8, 0].tolist() == [8] * 8
    assert bound_max[1, :4, 0].tolist() == [4] * 4
    assert torch.all(bound_min[:, :, 0][bound_max[:, :, 0] == 0] == 0)
    assert torch.all(bound_max[0, 8:] == 0) and torch.all(bound_max[2] == 0)

    flat = torch.arange(12, dtype=torch.float32).unsqueeze(-1)
    packed = utils.scatter_to_blocks(flat, tokens, assignment)
    assert packed.shape == (3, 16, 1)
    assert packed[0, :8, 0].tolist() == list(range(8))
    assert packed[1, :4, 0].tolist() == list(range(8, 12))
    assert torch.all(packed[0, 8:] == 0) and torch.all(packed[2] == 0)


def test_vision_rope_matches_hf():
    """The 2D RoPE matches ``rot_pos_emb`` of the remote-code vision tower."""
    import os
    import shutil
    import tempfile

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    utils = _local_src.load("vision_utils")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("config.json",) + _reference.REMOTE_CODE_FILES:
            shutil.copy(_reference.checkpoint_file(name), os.path.join(tmp, name))
        tower_cls = get_class_from_dynamic_module(
            "modeling_dots_vision.DotsVisionTransformer", tmp
        )
        config_cls = get_class_from_dynamic_module(
            "configuration_dots.DotsVisionConfig", tmp
        )
        vision_cfg = dict(
            _reference.load_config_dict()["vision_config"],
            num_hidden_layers=1,
            attn_implementation="eager",
        )
        with torch.device("meta"):
            tower = tower_cls(config_cls(**vision_cfg))
    head_dim = vision_cfg["embed_dim"] // vision_cfg["num_attention_heads"]
    tower.rotary_pos_emb = type(tower.rotary_pos_emb)(head_dim // 2)

    grid = torch.tensor([[1, 32, 32], [1, 20, 16]])
    freqs = tower.rot_pos_emb(grid)  # [tokens, head_dim // 2]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = utils.compute_rotary_pos_emb(grid, head_dim, 2)
    assert cos.shape == (32 * 32 + 20 * 16, head_dim)
    torch.testing.assert_close(cos, emb.cos())
    torch.testing.assert_close(sin, emb.sin())
