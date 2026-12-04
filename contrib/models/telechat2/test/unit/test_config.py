# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config, factory and tokenizer tests for TeleChat2 in CPU mode.

The tests check:
  1. The registration contract: the architecture of the pinned checkpoint, the
     factory that ``src/`` exports, vLLM's model protocol, the
     ``vllm.general_plugins`` entry point of ``pyproject.toml`` and
     ``src/plugin.py``, and that the registration makes vLLM accept an
     architecture that it lists as no longer supported.
  2. The config parse of the pinned ``config.json``, as a dict and as the
     remote-code config object that vLLM builds from it.
  3. The TP degrees the factory accepts, and the configurations it rejects.
  4. The prefill check: a prompt must prefill in one step unless segmented
     prefill is on.
  5. The tokenizer of the pinned revision: its vocabulary has the model's
     width, and the integration test prompts are short.
  6. The pinned revision of the tests.

``config.json``, ``tokenizer_config.json``, the remote code and
``tokenizer.model`` come from ``TELECHAT2_35B_CHECKPOINT_PATH`` when it is
set, and otherwise from the Hugging Face Hub at the pinned revision (small
files only, no weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/telechat2/test/unit/ -v
"""

import contextlib
import pathlib
import re
import tomllib
from unittest.mock import MagicMock, patch

import pytest
import torch

import telechat2_test_utils as U
from _local_src import SRC_PACKAGE_NAME, src_module, src_package

_FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def hf_config_dict():
    return U.get_config_dict()


def _factory():
    return src_package().TeleChatForCausalLM


def _config_cls():
    return src_package().TeleChat2Config


# -- Registration -------------------------------------------------------------


def test_registration_contract(hf_config_dict, monkeypatch):
    """The architecture string, the exported factory and the plugin entry point.

    A contrib model is not in ``vllm_neuron.model.registry.get_models()``, so
    this checks what registers it instead: the checkpoint names the
    architecture, ``src/`` exports the factory, the factory satisfies vLLM's
    text-generation model protocol, and the entry point registers the
    installed package's factory with the lazy string form.
    """
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    assert hf_config_dict["architectures"] == [U.ARCHITECTURE]
    factory = _factory()
    assert factory is src_module("factory").TeleChatForCausalLM
    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"telechat2_neuron": "telechat2_neuron.plugin:register"}
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"telechat2_neuron": "src"}

    plugin = src_module("plugin")
    assert plugin.ARCHITECTURE == U.ARCHITECTURE
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda arch, cls: calls.append((arch, cls))
    )
    plugin.register()
    plugin.register()
    assert (
        calls == [(U.ARCHITECTURE, "telechat2_neuron.factory:TeleChatForCausalLM")] * 2
    )


def test_registration_makes_vllm_accept_the_architecture():
    """vLLM 0.32 lists the architecture as no longer supported.

    Without a registration, vLLM refuses the checkpoint's architecture. After
    a registration of the factory, vLLM resolves the architecture to it.
    """
    from vllm import ModelRegistry
    from vllm.model_executor.models import registry as vllm_registry

    assert U.ARCHITECTURE in vllm_registry._PREVIOUSLY_SUPPORTED_MODELS
    ModelRegistry.register_model(U.ARCHITECTURE, _factory())
    assert U.ARCHITECTURE in ModelRegistry.get_supported_archs()
    model_cls, arch = ModelRegistry.resolve_model_cls(
        [U.ARCHITECTURE], model_config=MagicMock(model_impl="auto")
    )
    assert arch == U.ARCHITECTURE
    assert model_cls is _factory()


# -- Config -------------------------------------------------------------------


def _check_35b_config(cfg) -> None:
    assert cfg.num_hidden_layers == 64
    assert cfg.num_attention_heads == 48
    assert cfg.num_key_value_heads == 48
    assert cfg.head_dim == 128
    assert cfg.hidden_size == 6144
    assert cfg.intermediate_size == 20480
    assert cfg.vocab_size == 131072
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.rope_theta == 10000.0
    assert cfg.training_seqlen == 8192
    assert cfg.tie_word_embeddings is False
    assert cfg.embed_layernorm is False
    assert cfg.apply_residual_connection_post_layernorm is False
    assert cfg.torch_dtype == torch.bfloat16


def test_config_from_checkpoint_dict(hf_config_dict):
    """Map the Megatron-style fields of config.json to the model config."""
    assert "torch_dtype" not in hf_config_dict
    assert "dtype" not in hf_config_dict
    assert hf_config_dict["seq_length"] == 8192
    for key in ("vision_config", "audio_config", "rope_scaling", "sliding_window"):
        assert key not in hf_config_dict
    _check_35b_config(_config_cls().from_configs(hf_config_dict))


def test_config_from_remote_config_object():
    """Parse the remote-code config object, as vLLM loads it."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(
        U.get_small_files_dir(), trust_remote_code=True
    )
    assert hf_config.architectures == [U.ARCHITECTURE]
    assert hf_config.num_attention_heads == 48
    assert hf_config.num_hidden_layers == 64
    _check_35b_config(_config_cls().from_configs(hf_config))


# -- Factory --------------------------------------------------------------------


def _small_config(**overrides) -> dict:
    raw = {
        "n_layer": 2,
        "n_head": 48,
        "num_key_value_heads": 48,
        "hidden_size": 6144,
        "ffn_hidden_size": 20480,
        "vocab_size": 131072,
        "layer_norm_epsilon": 1e-5,
        "training_seqlen": 8192,
    }
    raw.update(overrides)
    return raw


@contextlib.contextmanager
def _factory_env(tp: int, max_model_len: int | None):
    factory = _factory()
    with (
        patch.object(factory, "_tp_world_size", return_value=tp),
        patch.object(factory, "_max_model_len", return_value=max_model_len),
    ):
        yield


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_factory_accepts_tp(tp):
    """TP degrees that divide 48 heads, 20480 MLP rows and 131072 ids."""
    with _factory_env(tp, 2048):
        _factory()._validate_config(_small_config(), None)


@pytest.mark.parametrize(
    "tp,overrides,quantization,max_model_len,match",
    [
        (32, {}, None, 2048, "num_attention_heads"),
        (48, {}, None, 2048, "intermediate_size"),
        (16, {}, "mxfp4", 2048, "quantization"),
        (16, {"quantization_config": {"quant_method": "fp8"}}, None, 2048, "BF16"),
        (16, {"torch_dtype": "float16"}, None, 2048, "bfloat16"),
        (16, {}, None, 16384, "training_seqlen"),
        (16, {"embed_layernorm": True}, None, 2048, "embed_layernorm"),
        (
            16,
            {"apply_residual_connection_post_layernorm": True},
            None,
            2048,
            "apply_residual_connection_post_layernorm",
        ),
        (16, {"tie_word_embeddings": True}, None, 2048, "tied"),
        (16, {"num_key_value_heads": 36}, None, 2048, "multiple"),
    ],
)
def test_factory_rejects_unsupported_config(
    tp, overrides, quantization, max_model_len, match
):
    overrides = dict(overrides)
    neuron_config = MagicMock()
    neuron_config.quantization = quantization
    hf_config = MagicMock()
    hf_config.quantization_config = overrides.pop("quantization_config", None)
    config_cls = _config_cls()
    parsed = config_cls.from_configs(_small_config(**overrides))
    with (
        _factory_env(tp, max_model_len),
        patch.object(config_cls, "from_configs", return_value=parsed),
    ):
        with pytest.raises(ValueError, match=match):
            _factory()._validate_config(hf_config, neuron_config)


def test_prefill_check():
    """A prompt prefills in one step, or segmented prefill is on."""
    check = src_module("factory").check_prefill_fits_one_step
    check(2048, 2048, segmented_prefill=False)
    check(2048, 4096, segmented_prefill=False)
    check(8192, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(8192, 2048, segmented_prefill=False)


def test_prefill_check_reads_engine_config():
    """The factory applies the prefill check to the current vLLM config.

    Segmented prefill is on by default when the token budget is below the
    model length, and off with an FP8 KV cache in the unpacked layout.
    """
    factory_module = src_module("factory")

    def engine(max_model_len, budget, neuron_config, cache_dtype="auto"):
        cfg = MagicMock()
        cfg.model_config.max_model_len = max_model_len
        cfg.scheduler_config.max_num_batched_tokens = budget
        cfg.additional_config = {"neuron_config": neuron_config}
        cfg.cache_config.cache_dtype = cache_dtype
        return cfg

    target = "vllm.config.vllm.get_current_vllm_config_or_none"
    for accepted in (
        engine(2048, 2048, {}),
        engine(4096, 2048, {}),
        engine(4096, 2048, {"kv_segment_size_buckets": [2048]}),
        engine(2048, 2048, {}, cache_dtype="fp8_e4m3"),
    ):
        with patch(target, return_value=accepted):
            factory_module._validate_engine_config()
    with patch(target, return_value=engine(4096, 2048, {}, cache_dtype="fp8_e4m3")):
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_module._validate_engine_config()
    with patch(target, return_value=None):
        factory_module._validate_engine_config()


# -- Tokenizer and pinned revision ------------------------------------------------


def test_tokenizer_has_model_width(hf_config_dict):
    """The tokenizer's ``vocab_size`` is the model's vocabulary size.

    ``create_offline_vllm_generate_fn`` sizes the logit rows from it, so the
    rows of the integration test have the width of the reference logits.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        U.get_small_files_dir(), trust_remote_code=True
    )
    assert tokenizer.vocab_size == hf_config_dict["vocab_size"]
    assert tokenizer.eos_token_id == hf_config_dict["eos_token_id"]
    assert tokenizer.pad_token_id == hf_config_dict["pad_token_id"]

    test_model = _FOLDER / "test" / "integration" / "test_model.py"
    source = test_model.read_text()
    block = source[
        source.index("PROMPTS = [") : source.index("]\n", source.index("PROMPTS = ["))
    ]
    prompts = re.findall(r'^    "(.+)",$', block, flags=re.MULTILINE)
    assert prompts == [
        "The color of the sky is",
        "A short summary of the history of the printing press:",
    ]
    lengths = [len(tokenizer([p])["input_ids"][0]) for p in prompts]
    assert lengths == [6, 11]


def test_checkpoint_is_pinned_revision():
    """The tests pin one 40-character revision of one checkpoint."""
    assert re.fullmatch(r"[0-9a-f]{40}", U.HF_REVISION)
    assert U.MODEL_ID == "chuhac/TeleChat2-35B"
    assert SRC_PACKAGE_NAME == "contrib_telechat2_src"
