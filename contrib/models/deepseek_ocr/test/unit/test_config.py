# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the DeepSeek-OCR contrib model. CPU only.

These tests check:

1. ``DeepseekOCRTextConfig.from_configs`` maps the text decoder of the pinned
   checkpoint from each form that callers give: vLLM's ``DeepseekVLV2Config``
   (what the model runner passes), a ``config.json`` dict, a ``config.json``
   path and a checkpoint directory.
2. The config and the factory reject what this model does not implement:
   multi-head latent attention, Q or KV LoRA ranks, other router modes,
   group-limited routing, top-k normalization, a routed scale other than 1.0,
   attention bias, tied embeddings, a RoPE type other than ``default``, an
   activation other than SiLU, a dtype other than BF16, a quantization other
   than BF16, expert parallelism, and a chunked prefill without segmented
   prefill.
3. The TP degrees that the model accepts and rejects.
4. The tests and the READMEs pin the same checkpoint revision.

The tests read ``config.json`` of the pinned revision from the copy in
``test/deepseek_ocr_reference.py``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/deepseek_ocr/test/unit -v
"""

import importlib.util
import json
import pathlib
import re
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_deepseek_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("deepseek_ocr_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of deepseek-ai/DeepSeek-OCR.
EXPECTED = {
    "hidden_size": 1280,
    "intermediate_size": 6848,
    "moe_intermediate_size": 896,
    "num_hidden_layers": 12,
    "num_attention_heads": 10,
    "num_key_value_heads": 10,
    "head_dim": 128,
    "first_k_dense_replace": 1,
    "n_routed_experts": 64,
    "n_shared_experts": 2,
    "shared_intermediate_size": 1792,
    "num_experts_per_tok": 6,
    "norm_topk_prob": False,
    "routed_scaling_factor": 1.0,
    "scoring_func": "softmax",
    "topk_method": "greedy",
    "vocab_size": 129280,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "max_position_embeddings": 8192,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
    "use_mla": False,
    "torch_dtype": torch.bfloat16,
}


def _config_cls():
    return _local_src.load("config").DeepseekOCRTextConfig


def _check_fields(config) -> None:
    for name, value in EXPECTED.items():
        assert getattr(config, name) == value, name
    assert [config.is_moe_layer(i) for i in range(12)] == [False] + [True] * 11


def test_from_configs_maps_pinned_config(tmp_path):
    """Every config form gives the text decoder of the pinned checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    DeepseekOCRTextConfig = _config_cls()
    config_dict = _reference.pinned_config_dict()
    neuron_config = NeuronConfig()

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config_dict))
    forms = [
        _reference.vllm_hf_config(config_dict),
        config_dict,
        str(path),
        str(tmp_path),
    ]
    for form in forms:
        config = DeepseekOCRTextConfig.from_configs(form, neuron_config)
        _check_fields(config)
        assert config.neuron_config is neuron_config


def _language_override(**changes) -> dict:
    config = _reference.pinned_config_dict()
    config["language_config"].update(changes)
    return config


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"use_mla": True}, "use_mla"),
        ({"kv_lora_rank": 512}, "LoRA rank"),
        ({"q_lora_rank": 1536}, "LoRA rank"),
        ({"topk_method": "noaux_tc"}, "topk_method"),
        ({"scoring_func": "sigmoid"}, "scoring_func"),
        ({"n_group": 8, "topk_group": 3}, "Group-limited"),
        ({"norm_topk_prob": True}, "norm_topk_prob"),
        ({"routed_scaling_factor": 2.5}, "routed_scaling_factor"),
        ({"attention_bias": True}, "attention_bias"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_scaling"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"moe_layer_freq": 2}, "moe_layer_freq"),
        ({"n_routed_experts": None}, "no routed experts"),
        ({"torch_dtype": "float32"}, "bfloat16"),
    ],
)
def test_config_rejects_unsupported(changes, message):
    """The config rejects a text decoder that the model does not implement."""
    DeepseekOCRTextConfig = _config_cls()
    with pytest.raises(ValueError, match=message):
        DeepseekOCRTextConfig.from_configs(_language_override(**changes))


def test_config_accepts_default_rope_parameters():
    """A transformers 5 ``rope_parameters`` of type default maps to theta and no scaling."""
    DeepseekOCRTextConfig = _config_cls()
    config = DeepseekOCRTextConfig.from_configs(
        _language_override(
            rope_parameters={"rope_theta": 10000.0, "rope_type": "default"}
        )
    )
    assert config.rope_theta == 10000.0
    assert config.rope_scaling is None


def test_config_rejects_missing_text_config():
    """A config without a text decoder is not a DeepSeek-OCR config."""
    DeepseekOCRTextConfig = _config_cls()
    config = _reference.pinned_config_dict()
    del config["language_config"]
    with pytest.raises(ValueError, match="no text_config or language_config"):
        DeepseekOCRTextConfig.from_configs(config)


def test_factory_rejects_unsupported_quantization():
    """The factory rejects a quantization other than BF16."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().DeepseekOCRForCausalLM
    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    Factory._validate_config(NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match="not supported for DeepSeek-OCR"):
        Factory._validate_config(NeuronConfig(quantization="fp8"))


def test_factory_rejects_expert_parallelism():
    """The experts shard with TP only, so the factory rejects expert parallelism."""
    check = _local_src.load("factory").check_parallel_config
    check(False)
    with pytest.raises(ValueError, match="Expert parallelism is not implemented"):
        check(True)


def test_factory_rejects_chunked_prefill_without_segments():
    """A chunked prefill needs segmented prefill; a one-step prefill does not."""
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    check = _local_src.load("factory").check_prefill_chunking
    check(2048, 2048, segmented_prefill=False)
    check(1024, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        check(1000, 2048, segmented_prefill=False)

    # The model runner's decision for the cases above: the tested setup
    # (2048-token steps at a 2048-token model length) prefills in one step.
    assert not segmented_prefill_enabled({}, 2048, 2048, "auto")
    assert segmented_prefill_enabled({}, 1024, 2048, "auto")
    assert not segmented_prefill_enabled({}, 1000, 2048, "auto")


def test_tp_degrees():
    """The TP degree must fit the heads, the MLP and expert sizes and the vocabulary."""
    check_tp = _local_src.load("model").check_tp
    config = _config_cls().from_configs(_reference.pinned_config_dict())
    for world_size in (1, 2):
        check_tp(config, world_size)
    # 5 and 10 divide the heads but not the intermediate sizes.
    for world_size in (3, 4, 5, 8, 10, 16):
        with pytest.raises(ValueError, match="not divisible"):
            check_tp(config, world_size)


def test_checkpoint_is_pinned_revision():
    """The integration test, the README and src/README.md pin the same revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    for readme in (FOLDER / "README.md", FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert revision in text, readme
        # No other 40-hex revision appears.
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) == {revision}, readme
