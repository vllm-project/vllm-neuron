# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the ERNIE 4.5 VL MoE contrib model. CPU only.

These tests check:

1. ``Ernie4_5_VLMoeConfig.from_configs`` maps the text fields of the pinned
   checkpoint, from each form that callers give: the config object that vLLM
   loads with the checkpoint's remote config class, a dict and a
   ``config.json`` path.
2. The factory rejects what this model does not implement: a dtype other than
   BF16, a quantized checkpoint, a quantization other than BF16, 2D RoPE
   (``rope_3d=False``), a RoPE type other than ``default``, projection bias,
   and a chunked prefill without segmented prefill. Given the
   ``encoder_neuron_config`` that the platform adds for a config with a
   ``vision_config``, the factory builds the text decoder with the text
   NeuronConfig.
3. The TP layout of the tested TP 4, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the configs of the pinned revision from
``ERNIE4_5_VL_CHECKPOINT_DIR``, or download them (no weights) from the
HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
"""

import importlib.util
import os
import pathlib
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The integration test runs TP 4.
TP = 4


def _expected_fields(cfg) -> None:
    assert cfg.vocab_size == 103424
    assert cfg.hidden_size == 2560
    assert cfg.intermediate_size == 12288
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 20
    assert cfg.num_key_value_heads == 4
    assert cfg.head_dim == 128
    assert cfg.rope_theta == 500000
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.tie_word_embeddings is True
    assert cfg.use_bias is False
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.moe_num_experts == [64, 64]
    assert cfg.moe_intermediate_size == [1536, 512]
    assert cfg.moe_k == 6
    assert cfg.moe_num_shared_experts == 2
    assert cfg.shared_intermediate_size == 3072
    assert cfg.moe_use_aux_free is True
    assert cfg.im_patch_id == 100295
    assert not cfg.is_moe_layer(0)
    assert all(cfg.is_moe_layer(i) for i in range(1, 28))


def test_config_from_pinned_checkpoint():
    """from_configs maps the text fields of the pinned checkpoint."""
    from transformers import AutoConfig

    Config = _local_src.load("config").Ernie4_5_VLMoeConfig
    config_dir = _reference.config_dir()

    hf_config = AutoConfig.from_pretrained(config_dir, trust_remote_code=True)
    assert hf_config.model_type == "ernie4_5_moe_vl"
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    for source in (
        hf_config,
        _reference.read_config_json(),
        os.path.join(config_dir, "config.json"),
    ):
        _expected_fields(Config.from_configs(source))


def _hf_config(**overrides):
    fields = {
        "dtype": torch.bfloat16,
        "quantization_config": None,
        "rope_3d": True,
        "rope_parameters": {"rope_type": "default", "mrope_section": [22, 22, 20]},
        "use_bias": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "overrides, neuron_config, match",
    [
        ({"dtype": torch.float16}, None, "bfloat16 checkpoints only"),
        ({"dtype": torch.float32}, None, "bfloat16 checkpoints only"),
        ({"quantization_config": {"quant_method": "fp8"}}, None, "BF16 checkpoint"),
        ({}, SimpleNamespace(quantization="fp8"), "Quantization 'fp8'"),
        ({"rope_3d": False}, None, "rope_3d=True"),
        (
            {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
            None,
            "RoPE type 'yarn'",
        ),
        (
            {"rope_parameters": None, "rope_scaling": {"type": "linear"}},
            None,
            "RoPE type 'linear'",
        ),
        ({"use_bias": True}, None, "without bias"),
    ],
)
def test_factory_rejects_unsupported(overrides, neuron_config, match):
    """The factory stops at construction on a config it does not implement."""
    Factory = _local_src.load("factory").Ernie4_5_VLMoeForConditionalGeneration
    with pytest.raises(ValueError, match=match):
        Factory._validate_config(_hf_config(**overrides), neuron_config)
    # The supported config passes.
    Factory._validate_config(_hf_config(), SimpleNamespace(quantization="bf16"))
    Factory._validate_config(_hf_config(), None)


def test_factory_rejects_chunked_prefill_without_segments():
    """A split prefill needs segmented prefill, which attends to the cache."""
    factory = _local_src.load("factory")
    factory.check_prefill_chunking(2048, 2048, None)
    factory.check_prefill_chunking(1024, 4096, [1024])
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory.check_prefill_chunking(1024, 2048, None)


def test_factory_routes_configs():
    """from_configs builds the text decoder from the text NeuronConfig.

    Model Runner V2 calls it positionally. Model Runner V1 uses the
    ``text_neuron_config`` and ``encoder_neuron_config`` keywords when the
    platform made an encoder config for the ``vision_config``.
    """
    factory = _local_src.load("factory")
    model_module = _local_src.load("model")
    Factory = factory.Ernie4_5_VLMoeForConditionalGeneration
    hf_config = _hf_config()
    with patch.object(
        model_module.Ernie4_5_VLMoeForCausalLM, "from_configs"
    ) as from_configs:
        from_configs.return_value = MagicMock()
        Factory.from_configs(hf_config, None)
        from_configs.assert_called_once_with(hf_config, None)

        from_configs.reset_mock()
        text_config, encoder_config = MagicMock(), MagicMock()
        text_config.quantization = None
        Factory.from_configs(
            hf_config=hf_config,
            text_neuron_config=text_config,
            encoder_neuron_config=encoder_config,
        )
        from_configs.assert_called_once_with(hf_config, text_config)

    with pytest.raises(ValueError, match="Give only one of them"):
        Factory.from_configs(hf_config, MagicMock(), text_neuron_config=MagicMock())


def test_tp_layout():
    """TP 4: the layout of the tested TP degree, and the degrees it rejects."""
    model = _local_src.load("model")
    cfg = _local_src.load("config").Ernie4_5_VLMoeConfig.from_configs(
        _reference.read_config_json()
    )
    # 20 Q heads and 4 KV heads. vLLM requires the Q head count to divide by
    # the TP degree. Attention is replicated, so each rank holds all heads.
    assert cfg.num_attention_heads % TP == 0
    # 16 of the 64 text experts and 16 of the 64 vision experts per rank.
    assert model.expert_layout(64, 1536, TP) == (16, 1, 1536)
    assert model.expert_layout(64, 512, TP) == (16, 1, 512)
    assert model.local_expert_ids(3, 16, 1) == list(range(48, 64))
    assert cfg.vocab_size % TP == 0
    assert cfg.intermediate_size % TP == 0
    assert cfg.shared_intermediate_size % TP == 0
    # More ranks than experts: two ranks share each expert.
    assert model.expert_layout(64, 1536, 128) == (1, 2, 768)
    assert model.local_expert_ids(5, 1, 2) == [2]
    for world_size in (3, 96):
        with pytest.raises(ValueError):
            model.expert_layout(64, 1536, world_size)


def test_checkpoint_is_pinned_revision():
    """The integration test, the README and the helpers pin one revision."""
    revision = _reference.REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", revision)

    test_source = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{revision}"' in test_source
    assert f'MODEL_ID = "{_reference.MODEL_ID}"' in test_source
    assert f'"{_reference.CHECKPOINT_ENV}"' in test_source

    readme = (FOLDER / "README.md").read_text()
    assert f"--revision {revision}" in readme
    assert f"tree/{revision}" in readme
