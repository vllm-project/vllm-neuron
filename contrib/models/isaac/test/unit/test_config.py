# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the Isaac contrib model. CPU only.

These tests check:

1. ``IsaacTextConfig.from_configs`` maps the text config of the pinned
   checkpoint, from each form that callers give (the top-level config that
   vLLM loads with its own ``IsaacConfig``, its text config, a dict and a
   checkpoint path), and always computes in BF16 from the FP32 checkpoint.
   The tokenizer of the checkpoint loads without remote code.
2. The config and the factory reject what this model does not implement:
   a text model type other than ``qwen3``, tied embeddings, a sliding window,
   an attention bias, an activation other than SiLU, a RoPE type other than
   ``default``, RoPE scaling, a quantization other than BF16, an engine dtype
   other than BF16, and a chunked prefill without segmented prefill.
3. The TP head layout at the tested TP 8, and the TP degrees that the model
   rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the configs of the pinned revision from
``ISAAC_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/isaac/test/unit -v
"""

import importlib.util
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
    name = "contrib_isaac_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("isaac_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of Isaac-0.2-2B-Preview.
EXPECTED = {
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
}


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    # The checkpoint stores FP32 weights. The model computes in BF16.
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.use_sliding_window is False
    assert cfg.sliding_window is None
    assert cfg.attention_bias is False
    assert cfg.hidden_act == "silu"
    assert cfg.model_type == "qwen3"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm.transformers_utils.config import uses_mrope

    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().IsaacTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["text_config"]["dtype"] == "float32"

    hf_config = _reference.vllm_hf_config(_reference.config_dir())
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    # The checkpoint config has no M-RoPE section, so vLLM serves the model
    # with 1D positions.
    assert not uses_mrope(hf_config)
    neuron_config = NeuronConfig()
    sources = {
        "top-level config": hf_config,
        "text config": hf_config.text_config,
        "config.json dict": config_json,
        "checkpoint path": _reference.config_dir(),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label


def test_mrope_keys_do_not_change_text_config():
    """An M-RoPE section in the config gives the same text decoder config.

    For a text token the M-RoPE position is the same on all three axes, so
    the section only places image tokens.
    """
    Config = _local_src.load().IsaacTextConfig
    base = Config.from_configs(_text_dict())
    with_section = Config.from_configs(
        _text_dict(
            rope_scaling=None,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "mrope_section": [32, 16, 16],
                "mrope_interleaved": False,
            },
        )
    )
    assert with_section == base


def test_tokenizer_of_pinned_checkpoint():
    """The tokenizer loads without remote code and covers the model vocabulary.

    The base vocabulary (151,643) is smaller than the 151,936 ids that the
    model scores, which is why the integration test packs every id itself.
    """
    tokenizer = _reference.load_tokenizer(_reference.config_dir())
    assert type(tokenizer).__name__ == "Qwen2Tokenizer"
    assert tokenizer.vocab_size == 151643
    assert len(tokenizer) == EXPECTED["vocab_size"]
    assert tokenizer.bos_token is None
    assert tokenizer("The color of the sky is").input_ids[0] != tokenizer.eos_token_id


def _text_dict(**overrides) -> dict:
    config_json = _reference.read_config_json()
    text = dict(config_json["text_config"])
    text.update(overrides)
    return text


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"model_type": "llama"}, "Only 'qwen3'"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"use_sliding_window": True}, "sliding window"),
        ({"sliding_window": 4096}, "sliding window"),
        ({"attention_bias": True}, "attention_bias"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "RoPE settings"),
        (
            {"rope_scaling": {"rope_type": "default", "factor": 2.0}},
            "RoPE settings",
        ),
        ({"rope_theta": None}, "rope_theta"),
        ({"num_key_value_heads": 5}, "num_key_value_heads"),
    ],
    ids=[
        "model_type",
        "tied",
        "use_sliding_window",
        "sliding_window",
        "bias",
        "gelu",
        "yarn",
        "scaling",
        "no_theta",
        "heads",
    ],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().IsaacTextConfig
    with pytest.raises(ValueError, match=match):
        Config.from_configs(_text_dict(**overrides))


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, a dtype and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.IsaacForConditionalGeneration

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    factory_module.check_serving_dtype(torch.bfloat16)
    factory_module.check_serving_dtype(None)
    for dtype in (torch.float32, torch.float16):
        with pytest.raises(ValueError, match="computes in torch.bfloat16"):
            factory_module.check_serving_dtype(dtype)

    # The factory reads the dtype and the token budget from the vLLM config of
    # the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len, dtype):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type(
                "M", (), {"max_model_len": max_model_len, "dtype": dtype}
            )()

    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: _Fake(1024, 2048, torch.bfloat16),
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_config(segmented)

    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config",
        lambda: _Fake(2048, 2048, torch.float32),
    )
    with pytest.raises(ValueError, match="computes in torch.bfloat16"):
        factory_module._check_vllm_config(NeuronConfig())


def test_tp_layout():
    """TP 8 gives 2 Q heads and 1 KV head per rank, and divides the weights."""
    model = _local_src.load("model")

    assert model.tp_head_layout(16, 8, 8) == (2, 1, 1)
    assert model.tp_head_layout(16, 8, 4) == (4, 2, 1)
    assert model.tp_head_layout(16, 8, 16) == (1, 1, 2)
    assert model.tp_head_layout(16, 8, 1) == (16, 8, 1)
    for tp in (3, 6, 32):
        with pytest.raises(ValueError, match="attention heads"):
            model.tp_head_layout(16, 8, tp)
    with pytest.raises(ValueError, match="KV heads"):
        model.tp_head_layout(24, 8, 12)
    with pytest.raises(ValueError, match="KV heads"):
        model.tp_head_layout(24, 6, 4)

    assert EXPECTED["intermediate_size"] % 8 == 0
    assert EXPECTED["vocab_size"] % 8 == 0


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
