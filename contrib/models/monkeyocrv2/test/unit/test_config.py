# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the MonkeyOCRv2 contrib model. CPU only.

These tests check:

1. ``MonkeyOCRv2Config.from_configs`` maps the text and vision fields of the
   pinned checkpoint, from each form that callers give: the ``AutoConfig``
   object that vLLM builds (with ``rope_parameters`` from transformers 5), the
   ``config.json`` dict and its path.
2. The factory rejects what this model does not implement: a quantization
   other than BF16, a quantized checkpoint, a checkpoint dtype other than
   BF16, a sliding window, an attention bias, a text activation other than
   SiLU, a RoPE type other than ``default``, a vision tower other than that
   of the checkpoint, a missing encoder config, the disaggregated encoder
   roles, an encoder block size that the merger cannot split, an encoder TP
   degree that does not divide the vision heads, and a chunked prefill
   without segmented prefill. The text TP check passes 1, 2, 4, 8 and 16 and
   rejects 3 and 32.
3. The weight mappings cover every tensor of the pinned checkpoint.
4. The vision RoPE tables equal those of the checkpoint's vision tower
   (``MonkeyOCRv2VisionTransformer.rot_pos_emb``).

The tests read ``config.json``, the checkpoint's Python files and the
safetensors header from ``MONKEYOCRV2_CHECKPOINT_DIR``, or from the
HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/monkeyocrv2/test/unit -v
"""

import copy
import importlib.util
import pathlib
import shutil
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_monkeyocrv2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("monkeyocrv2_reference")

EXPECTED_TEXT = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "tie_word_embeddings": True,
    "torch_dtype": torch.bfloat16,
}
EXPECTED_VISION = {
    "embed_dim": 768,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "head_dim": 64,
    "patch_size": 14,
    "patch_dim": 588,
    "spatial_merge_size": 2,
    "temporal_patch_size": 1,
    "rms_norm_eps": 1e-5,
}
ENCODER = {"num_encoder_input_buckets": [8192], "encoder_attention_block_size": 1024}


@pytest.fixture(scope="module")
def code_dir(tmp_path_factory):
    """A directory with the checkpoint's config.json and Python files."""
    path = tmp_path_factory.mktemp("monkeyocrv2_config")
    for name in ("config.json",) + _reference.REMOTE_CODE_FILES:
        shutil.copy(_reference.checkpoint_file(name), path / name)
    return path


def _encoder(**overrides):
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    return EncoderNeuronConfig(**{**ENCODER, **overrides})


def _check_config(config):
    for key, value in EXPECTED_TEXT.items():
        assert getattr(config.text_config, key) == value, key
    for key, value in EXPECTED_VISION.items():
        assert getattr(config.vision_config, key) == value, key
    assert config.image_token_id == _reference.IMAGE_TOKEN_ID
    assert config.vision_start_token_id == _reference.VISION_START_ID
    assert config.vision_end_token_id == _reference.VISION_END_ID
    assert config.tie_word_embeddings


def test_config_maps_pinned_checkpoint(code_dir):
    """The config maps the checkpoint from the AutoConfig, a dict and a path."""
    config_module = _local_src.load("config")
    hf_config = _reference.hf_config(str(code_dir))
    # transformers 5 gives the RoPE as rope_parameters.
    assert hf_config.to_dict()["rope_parameters"]["rope_type"] == "default"
    for source in (
        hf_config,
        _reference.read_config_json(),
        str(code_dir / "config.json"),
    ):
        _check_config(config_module.MonkeyOCRv2Config.from_configs(source))


def _mutated(path_value_pairs):
    config = copy.deepcopy(_reference.read_config_json())
    for path, value in path_value_pairs:
        target = config
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return config


@pytest.mark.parametrize(
    "changes, match",
    [
        ([(("dtype",), "float32")], "serves the BF16 checkpoint"),
        ([(("use_sliding_window",), True)], "sliding-window"),
        ([(("attention_bias",), True)], "attention_bias"),
        ([(("hidden_act",), "gelu")], "hidden_act"),
        ([(("rope_scaling",), {"rope_type": "yarn", "factor": 4.0})], "RoPE type"),
        ([(("quantization_config",), {"quant_method": "fp8"})], "quantized"),
        ([(("vision_config", "use_bias"), True)], "use_bias"),
        ([(("vision_config", "temporal_patch_size"), 2)], "temporal_patch_size"),
        ([(("vision_config", "post_norm"), False)], "post_norm"),
        ([(("vision_config", "is_causal"), True)], "is_causal"),
    ],
)
def test_factory_rejects_unsupported_checkpoint(changes, match):
    """The factory rejects a checkpoint config that this model does not implement."""
    factory = _local_src.load("factory")
    with pytest.raises(ValueError, match=match):
        factory.validate_config(_mutated(changes), None, _encoder(), tp_degree=8)


def test_factory_rejects_unsupported_neuron_config():
    """The factory rejects the engine settings that this model does not implement."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load("factory")
    config = _reference.read_config_json()
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="Quantization"):
        factory.validate_config(config, neuron_config, _encoder(), tp_degree=8)
    with pytest.raises(ValueError, match="needs encoder_neuron_config"):
        factory.validate_config(config, None, None, tp_degree=8)
    for role in ("mm_encoder_only", "mm_language_model_only"):
        with pytest.raises(ValueError, match="one engine"):
            factory.validate_config(config, None, _encoder(**{role: True}), tp_degree=8)
    with pytest.raises(ValueError, match="merge unit"):
        factory.validate_config(
            config,
            None,
            _encoder(
                num_encoder_input_buckets=[1022], encoder_attention_block_size=1022
            ),
            tp_degree=1,
        )
    # 12 vision heads do not split over 8 encoder TP ranks.
    with pytest.raises(ValueError, match="encoder TP degree 8"):
        factory.validate_config(
            config, None, _encoder(), tp_degree=8, encoder_tp_degree=8
        )


def test_factory_accepts_tested_config():
    """The tested setup passes: text TP 8, encoder TP 1."""
    factory = _local_src.load("factory")
    factory.validate_config(
        _reference.read_config_json(),
        None,
        _encoder(),
        tp_degree=8,
        encoder_tp_degree=1,
    )


def test_chunked_prefill_needs_segmented_prefill():
    """A prompt that prefills in more than one step needs segmented prefill."""
    factory = _local_src.load("factory")
    factory.check_prefill_chunking(2048, 2048, False)
    factory.check_prefill_chunking(1024, 4096, True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory.check_prefill_chunking(1024, 2048, False)


@pytest.mark.parametrize("tp", [1, 2, 3, 4, 8, 16, 32])
def test_tensor_parallel_sizes(tp):
    """16 Q heads, 8 KV heads: TP 1, 2, 4, 8 and 16 pass, 3 and 32 do not."""
    factory = _local_src.load("factory")
    config = _reference.read_config_json()
    if tp in (3, 32):
        with pytest.raises(ValueError, match="TP degree"):
            factory.validate_config(config, None, _encoder(), tp_degree=tp)
    else:
        factory.validate_config(config, None, _encoder(), tp_degree=tp)


def test_weight_mapping_covers_checkpoint():
    """The text and vision mappings name every tensor of the checkpoint once."""
    model = _local_src.load("model")
    vision = _local_src.load("vision_encoder")
    config = _reference.read_config_json()
    text_keys = model.MonkeyOCRv2ForCausalLM.build_text_weight_mappings(
        config["num_hidden_layers"]
    ).values()
    vision_keys = vision.MonkeyOCRv2VisionModel.build_weight_mappings(
        config["vision_config"]["num_hidden_layers"]
    ).values()
    mapped = []
    for key in list(text_keys) + list(vision_keys):
        mapped += key if isinstance(key, list) else [key]
    assert len(mapped) == len(set(mapped))
    assert set(mapped) == set(_reference.checkpoint_tensor_dtypes())


@pytest.mark.parametrize("grids", [[(1, 32, 32)], [(1, 8, 12), (1, 6, 6)]])
def test_vision_rope_matches_checkpoint_code(code_dir, grids):
    """The vision RoPE tables are those of the checkpoint's vision tower."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    vision_inputs = _local_src.load("vision_inputs")
    vision_cls = get_class_from_dynamic_module(
        "modeling_monkeyocrv2_vision.MonkeyOCRv2VisionTransformer", str(code_dir)
    )
    config = copy.deepcopy(_reference.hf_config(str(code_dir)).vision_config)
    # rot_pos_emb reads only the merge size and the RoPE module, so one layer
    # of the checkpoint geometry (12 heads of 64) is enough.
    config.num_hidden_layers = 1
    tower = vision_cls(config)
    grid = torch.tensor(grids)
    freqs = tower.rot_pos_emb(grid)  # [N, head_dim / 2]
    cos, sin = vision_inputs.compute_rotary_cos_sin(
        grid, config.embed_dim // config.num_attention_heads, config.spatial_merge_size
    )
    # The checkpoint repeats the half tables along the last dimension.
    assert torch.equal(cos, freqs.cos().repeat(1, 2))
    assert torch.equal(sin, freqs.sin().repeat(1, 2))
