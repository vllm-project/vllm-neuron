# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config, tokenizer and factory checks of the Ultravox contrib model. CPU only.

These tests check:

1. The config of the pinned checkpoint, as vLLM parses it and as the raw
   ``config.json``, gives the Llama-3.1-8B text decoder config, with the text
   decoder in the checkpoint (``language_model.*``).
2. A checkpoint with ``text_model_id`` reads the text config of that
   checkpoint and its weights from there (``model.*``, tied embeddings).
3. The config and the factory reject the settings the model does not
   implement.
4. The tokenizer of the pinned checkpoint loads without remote code.
5. The integration test, the README and the helpers pin one revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ultravox/test/unit -v
"""

import copy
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
    name = "contrib_ultravox_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ultravox_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The Llama-3.1-8B-Instruct text decoder of ultravox-v0_4. The checkpoint's
# text_config leaves hidden_size, num_hidden_layers and num_attention_heads at
# the Llama defaults.
EXPECTED = {
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
}
EXPECTED_ROPE = {
    "rope_type": "llama3",
    "rope_theta": 500000.0,
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


def _check_text_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-5)
    for key, value in EXPECTED_ROPE.items():
        assert cfg.rope_parameters[key] == value, key
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.attention_bias is False
    assert cfg.mlp_bias is False
    assert cfg.hidden_act == "silu"


def test_config_from_pinned_checkpoint():
    """vLLM's config and the raw config.json give the same text decoder config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().UltravoxConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["model_type"] == "ultravox"
    assert config_json["text_model_id"] is None
    assert config_json["text_config"]["model_type"] == "llama"

    hf_config = _reference.vllm_hf_config(_reference.config_dir())
    assert type(hf_config).__name__ == "UltravoxConfig"
    assert hf_config.architectures == [_reference.ARCHITECTURE]
    assert not hasattr(hf_config, "vision_config")
    neuron_config = NeuronConfig()
    sources = {
        "vLLM config": hf_config,
        "config.json dict": config_json,
        "checkpoint path": _reference.config_dir(),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_text_fields(cfg.text_config)
        assert cfg.text_config.neuron_config is neuron_config, label
        assert cfg.text_model_id is None, label
        assert cfg.text_weight_prefix == "language_model.", label


def test_config_with_text_model_id(tmp_path):
    """A checkpoint with text_model_id reads the text config of that checkpoint."""
    Config = _local_src.load().UltravoxConfig
    path = _reference.save_tiny_text_model_id_checkpoint(str(tmp_path))
    text_dir = str(tmp_path / "text")

    for source in (path, _reference.vllm_hf_config(path)):
        cfg = Config.from_configs(source)
        assert cfg.text_model_id == text_dir
        assert cfg.text_weight_prefix == ""
        tc = cfg.text_config
        assert tc.tie_word_embeddings is True
        assert (tc.hidden_size, tc.num_attention_heads, tc.head_dim) == (2048, 32, 64)
        assert tc.rope_parameters["rope_type"] == "llama3"
        assert tc.rope_parameters["factor"] == 32.0


def _config_json(**text_overrides) -> dict:
    config = copy.deepcopy(_reference.read_config_json())
    config["text_config"].update(text_overrides)
    return config


@pytest.mark.parametrize(
    "text_overrides, top_overrides, match",
    [
        ({"model_type": "mistral"}, {}, "implements"),
        ({}, {"text_model_lora_config": {"r": 8}}, "LoRA"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, {}, "rope_type"),
        ({"attention_bias": True}, {}, "bias"),
        ({"mlp_bias": True}, {}, "bias"),
        ({"hidden_act": "gelu"}, {}, "hidden_act"),
        ({"pretraining_tp": 2}, {}, "pretraining_tp"),
        ({"num_key_value_heads": 5}, {}, "num_key_value_heads"),
    ],
    ids=["mistral", "lora", "yarn", "attn_bias", "mlp_bias", "gelu", "tp", "heads"],
)
def test_config_rejects_unsupported(text_overrides, top_overrides, match):
    """The config rejects a text feature that the model does not implement."""
    Config = _local_src.load().UltravoxConfig
    config = _config_json(**text_overrides)
    config.update(top_overrides)
    with pytest.raises(ValueError, match=match):
        Config.from_configs(config)


def test_config_accepts_text_lora_of_rank_zero():
    """A text LoRA config of rank 0 has no LoRA weights, so the config loads."""
    Config = _local_src.load().UltravoxConfig
    config = _config_json()
    config["text_model_lora_config"] = {"r": 0, "lora_alpha": 8}
    _check_text_fields(Config.from_configs(config).text_config)


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization, an audio encoder config, dtypes,
    prompt embeddings and an unsafe chunked prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.UltravoxModel

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)
    with pytest.raises(ValueError, match="no audio encoder"):
        Factory.from_configs(
            _reference.read_config_json(),
            text_neuron_config=NeuronConfig(),
            encoder_neuron_config=object(),
        )

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    factory_module.check_serving_dtypes(torch.bfloat16, "auto")
    factory_module.check_serving_dtypes(None, None)
    factory_module.check_serving_dtypes(torch.bfloat16, "bfloat16")
    for dtype in (torch.float32, torch.float16):
        with pytest.raises(ValueError, match="computes in torch.bfloat16"):
            factory_module.check_serving_dtypes(dtype, "auto")
    for cache_dtype in ("fp8", "fp8_e4m3"):
        with pytest.raises(ValueError, match="KV cache in bfloat16"):
            factory_module.check_serving_dtypes(torch.bfloat16, cache_dtype)

    # The factory reads the engine settings from the vLLM config of the process.
    import vllm.config

    class _Fake:
        def __init__(
            self, max_num_batched_tokens, max_model_len, dtype, prompt_embeds=False
        ):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type(
                "M",
                (),
                {
                    "max_model_len": max_model_len,
                    "dtype": dtype,
                    "enable_prompt_embeds": prompt_embeds,
                },
            )()
            self.cache_config = type("C", (), {"cache_dtype": "auto"})()

    def use(fake):
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda: fake
        )

    use(_Fake(1024, 2048, torch.bfloat16))
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_config(segmented)

    use(_Fake(2048, 2048, torch.float32))
    with pytest.raises(ValueError, match="computes in torch.bfloat16"):
        factory_module._check_vllm_config(NeuronConfig())

    use(_Fake(2048, 2048, torch.bfloat16, prompt_embeds=True))
    with pytest.raises(ValueError, match="prompt embeddings"):
        factory_module._check_vllm_config(NeuronConfig())

    use(None)
    factory_module._check_vllm_config(NeuronConfig())


def test_tokenizer_of_pinned_checkpoint():
    """The tokenizer loads without remote code.

    Its base vocabulary (128,000) is smaller than the 128,256 ids that the
    model scores, which is why the integration test packs every id itself.
    ``<|audio|>`` is an added token with id 128,256, outside the model
    vocabulary; a text prompt does not contain it.
    """
    tokenizer = _reference.load_tokenizer(_reference.config_dir())
    assert tokenizer.vocab_size == 128000
    assert len(tokenizer) == EXPECTED["vocab_size"] + 1
    assert tokenizer.convert_tokens_to_ids("<|audio|>") == EXPECTED["vocab_size"]
    assert tokenizer.bos_token_id == 128000
    for prompt, length in (
        ("The color of the sky is", 7),
        ("A short summary of the history of the printing press:", 12),
    ):
        ids = tokenizer(prompt).input_ids
        assert ids[0] == tokenizer.bos_token_id
        assert len(ids) == length
        assert max(ids) < EXPECTED["vocab_size"]


def test_tp_layout():
    """TP 8 divides the heads, the MLP and the vocabulary of the text decoder."""
    tp = 8
    assert EXPECTED["num_attention_heads"] % tp == 0
    assert tp % EXPECTED["num_key_value_heads"] == 0
    assert EXPECTED["intermediate_size"] % tp == 0
    assert EXPECTED["vocab_size"] % tp == 0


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
