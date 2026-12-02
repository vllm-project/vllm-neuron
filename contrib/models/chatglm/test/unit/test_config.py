# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Registration, config, factory and tokenizer tests for ChatGLM in CPU mode.

The tests check:
  1. The registration contract: the architecture of the pinned checkpoint, the
     factory that ``src/`` exports, vLLM's model protocol, and the
     ``vllm.general_plugins`` entry point of ``pyproject.toml`` and
     ``src/plugin.py``.
  2. The config parse of the pinned ``config.json``, as a dict and as the
     ``ChatGLMConfig`` object that vLLM builds from it.
  3. The configurations that the factory rejects.
  4. The prefill check: a prompt must prefill in one step unless segmented
     prefill is on.
  5. The sentencepiece tokenizer of the tests: the ``[gMASK] sop`` prefix and
     the special token ids of the checkpoint's ``tokenizer_config.json``.

``config.json``, ``tokenizer_config.json`` and ``tokenizer.model`` come from
``CHATGLM3_6B_CHECKPOINT_PATH`` when it is set, and otherwise from the
HuggingFace Hub at the pinned revision (three small files).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/chatglm/test/unit/ -v
"""

import json
import pathlib
import tomllib

import pytest
import torch

import chatglm_test_utils as U
from _local_src import SRC_PACKAGE_NAME, src_module, src_package

_FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def hf_config_dict():
    return U.get_config_dict()


def _vllm_config(hf_config_dict):
    """Build the config object that vLLM makes from the checkpoint config."""
    from vllm.transformers_utils.configs.chatglm import (
        ChatGLMConfig as VllmChatGLMConfig,
    )

    fields = {
        k: v
        for k, v in hf_config_dict.items()
        if not k.startswith("_") and k != "auto_map"
    }
    return VllmChatGLMConfig(**fields)


def test_registration_contract(hf_config_dict, monkeypatch):
    """The architecture strings, the exported factory and the plugin entry point.

    A contrib model is not in ``vllm_neuron.model.registry.get_models()``, so
    this checks what registers it instead: the checkpoint names the
    architecture, ``src/`` exports the factory, the factory satisfies vLLM's
    text-generation model protocol, and the entry point registers the
    installed package's factory with the lazy string form under both names
    that vLLM maps to its own ChatGLM class. A registration of the factory
    replaces vLLM's class.
    """
    import vllm
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    assert hf_config_dict["architectures"] == [U.ARCHITECTURE]
    factory = src_package().ChatGLMForCausalLM
    assert factory is src_module("factory").ChatGLMForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    pyproject = tomllib.loads((_FOLDER / "pyproject.toml").read_text())
    entry_points = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"chatglm_neuron": "chatglm_neuron.plugin:register"}
    setuptools = pyproject["tool"]["setuptools"]
    assert setuptools["package-dir"] == {"chatglm_neuron": "src"}
    assert setuptools["packages"] == ["chatglm_neuron", "chatglm_neuron.kernels"]

    calls = []
    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, model_cls: calls.append((arch, model_cls)),
    )
    src_module("plugin").register()
    src_module("plugin").register()
    lazy = "chatglm_neuron.factory:ChatGLMForCausalLM"
    expected = [(arch, lazy) for arch in U.ARCHITECTURES]
    assert calls == expected + expected
    monkeypatch.undo()

    for arch in U.ARCHITECTURES:
        ModelRegistry.register_model(arch, factory)
        assert ModelRegistry._try_load_model_cls(arch) is factory


def test_config_from_pinned_checkpoint(hf_config_dict):
    """The pinned config.json gives the ChatGLM3-6B geometry."""
    ChatGLMConfig = src_module("config").ChatGLMConfig

    for source in (hf_config_dict, _vllm_config(hf_config_dict)):
        config = ChatGLMConfig.from_configs(source)
        assert config.hidden_size == 4096
        assert config.num_layers == 28
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 2
        assert config.head_dim == 128
        assert config.rotary_dim == 64
        assert config.rope_theta == pytest.approx(10000.0)
        assert config.ffn_hidden_size == 13696
        assert config.vocab_size == 65024
        assert config.layernorm_epsilon == pytest.approx(1e-5)
        assert config.seq_length == 8192
        assert config.add_qkv_bias is True
        assert config.add_bias_linear is False
        assert config.original_rope is True
        # The checkpoint stores float16 weights. The model computes in bf16.
        assert config.torch_dtype == torch.bfloat16

    assert hf_config_dict["torch_dtype"] == "float16"
    # vLLM derives the maximum model length from seq_length.
    assert _vllm_config(hf_config_dict).max_position_embeddings == 8192

    # The pinned config passes the validation at the TP of the device test.
    validate = src_module("factory").validate_chatglm_config
    validate(hf_config_dict, 8)
    validate(_vllm_config(hf_config_dict), 8)


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("original_rope", False, "original_rope"),
        ("rmsnorm", False, "rmsnorm"),
        ("post_layer_norm", False, "post_layer_norm"),
        ("apply_residual_connection_post_layernorm", True, "post_layernorm"),
        ("add_bias_linear", True, "add_bias_linear"),
        ("quantization_bit", 4, "quantization_bit"),
        ("quantization_config", {"quant_method": "fp8"}, "quantization_config"),
        ("pre_seq_len", 128, "pre_seq_len"),
        ("kv_channels", 256, "kv_channels"),
    ],
)
def test_factory_rejects_unsupported_config(hf_config_dict, field, value, match):
    """The factory stops on a config that the implementation does not handle."""
    validate = src_module("factory").validate_chatglm_config
    with pytest.raises(ValueError, match=match):
        validate({**hf_config_dict, field: value}, 8)


def test_factory_rejects_unsupported_tp(hf_config_dict):
    """TP sizes that do not split the heads, the groups or the MLP evenly."""
    validate = src_module("factory").validate_chatglm_config
    for tp in (1, 2, 4, 8, 16):
        validate(hf_config_dict, tp)
    # TP 32 gives one Q head on each rank; an even count is needed.
    with pytest.raises(ValueError, match="even number of heads"):
        validate(hf_config_dict, 32)
    with pytest.raises(ValueError, match="num_attention_heads"):
        validate(hf_config_dict, 3)
    with pytest.raises(ValueError, match="multi_query_group_num"):
        validate({**hf_config_dict, "multi_query_group_num": 3}, 2)
    with pytest.raises(ValueError, match="ffn_hidden_size"):
        validate({**hf_config_dict, "ffn_hidden_size": 13698}, 4)
    with pytest.raises(ValueError, match="padded_vocab_size"):
        validate({**hf_config_dict, "padded_vocab_size": 65026}, 4)


def test_prefill_must_fit_one_step_without_segmented_prefill():
    """A split prefill needs segmented prefill, which attends to the cache."""
    check = src_module("factory").check_prefill_fits_one_step
    check(2048, 2048, segmented_prefill=False)
    check(2048, 4096, segmented_prefill=False)
    check(8192, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(8192, 2048, segmented_prefill=False)


def test_tokenizer_prefix_and_special_ids():
    """The test tokenizer gives the ids of the checkpoint's special tokens."""
    tokenizer = U.get_tokenizer()
    with open(U.get_checkpoint_file("tokenizer_config.json")) as f:
        tokenizer_config = json.load(f)
    added = {
        token["content"]: int(index)
        for index, token in tokenizer_config["added_tokens_decoder"].items()
    }
    for name, index in added.items():
        assert tokenizer.special[name] == index, name
    assert tokenizer.prefix == [added["[gMASK]"], added["sop"]] == [64790, 64792]
    assert tokenizer.vocab_size == 64798
    assert tokenizer.vocab_size < U.get_config_dict()["padded_vocab_size"]

    out = tokenizer(["The color of the sky is"], return_tensors="pt")
    ids = out["input_ids"]
    assert ids.shape[0] == 1 and ids[0, :2].tolist() == tokenizer.prefix
    assert ids[0, 2:].tolist() == tokenizer.sp.encode("The color of the sky is")
    assert tokenizer.decode(ids[0]) == "[gMASK]sopThe color of the sky is"
