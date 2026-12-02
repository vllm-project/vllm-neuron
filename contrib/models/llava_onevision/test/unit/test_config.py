# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the LLaVA-OneVision contrib model. CPU only.

These tests check:

1. The text config of the pinned ``config.json``, from each form that
   ``from_configs`` takes (a path, a dict and the HF ``LlavaOnevisionConfig``):
   the Qwen2 settings, the defaults that the file leaves out
   (``max_position_embeddings`` 32768, ``head_dim`` 128), the untied LM head
   and the BF16 compute dtype of an FP16 checkpoint.
2. The rejected configurations: a RoPE type other than ``default``, an
   activation other than SiLU, a sliding window, a quantization other than
   BF16, a vLLM model dtype other than BF16, a chunked prefill without
   segmented prefill (also from the engine config inside ``from_configs``),
   and a TP degree that does not divide the heads, the
   MLP or the vocabulary.
3. The head layout of the tested TP degree (4) for the 7B checkpoint.
4. The pinned revision is the same in the tests and in the README.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_onevision/test/unit -v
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
    name = "contrib_llava_onevision_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("llava_onevision_test_utils")

FOLDER = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def config_json() -> dict:
    return _utils.read_config_json()


def _check_7b(cfg) -> None:
    assert cfg.hidden_size == 3584
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 28
    assert cfg.num_key_value_heads == 4
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 18944
    assert cfg.vocab_size == 152128
    assert cfg.max_position_embeddings == 32768
    assert cfg.rope_theta == 1000000.0
    assert cfg.rope_type == "default"
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.hidden_act == "silu"
    assert cfg.tie_word_embeddings is False
    assert cfg.torch_dtype == torch.bfloat16


def test_pinned_config_every_form(config_json, tmp_path):
    """The pinned config.json gives the same text config from each form."""
    from transformers import AutoConfig

    config_cls = _local_src.load().LlavaOnevisionTextConfig
    assert config_json["torch_dtype"] == "float16"
    assert config_json["tie_word_embeddings"] is False

    path = pathlib.Path(_utils.checkpoint_file("config.json"))
    from_path = config_cls.from_configs(str(path))
    from_dict = config_cls.from_configs(copy.deepcopy(config_json))
    hf_config = AutoConfig.from_pretrained(str(path.parent))
    assert hf_config.torch_dtype == torch.float16
    from_hf = config_cls.from_configs(hf_config)
    for cfg in (from_path, from_dict, from_hf):
        _check_7b(cfg)


def test_rejects_unsupported_text_configs(config_json):
    """The text config rejects what the model does not compute."""
    config_cls = _local_src.load().LlavaOnevisionTextConfig

    def with_text(**overrides):
        top = copy.deepcopy(config_json)
        if "rope_parameters" in overrides:
            # The transformers 5 layout keeps rope_theta under rope_parameters.
            top["text_config"].pop("rope_theta", None)
        top["text_config"].update(overrides)
        return top

    with pytest.raises(ValueError, match="RoPE type 'linear'"):
        config_cls.from_configs(
            with_text(rope_parameters={"rope_type": "linear", "factor": 2.0})
        )
    with pytest.raises(ValueError, match="RoPE type 'yarn'"):
        config_cls.from_configs(
            with_text(rope_scaling={"rope_type": "yarn", "factor": 4.0})
        )
    with pytest.raises(ValueError, match="Activation 'gelu'"):
        config_cls.from_configs(with_text(hidden_act="gelu"))
    with pytest.raises(ValueError, match="sliding window"):
        config_cls.from_configs(with_text(use_sliding_window=True))
    with pytest.raises(ValueError, match="sliding window"):
        config_cls.from_configs(
            with_text(layer_types=["full_attention", "sliding_attention"])
        )
    # A plain default-RoPE entry is accepted.
    cfg = config_cls.from_configs(
        with_text(rope_parameters={"rope_type": "default", "rope_theta": 5e5})
    )
    assert cfg.rope_theta == 5e5


def test_factory_rejects_unsupported_configs():
    """The factory rejects a quantization, a dtype and a chunking it does not run."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    factory = factory_module.LlavaOnevisionForConditionalGeneration

    with pytest.raises(ValueError, match="Quantization 'fp8'"):
        factory._validate_config(NeuronConfig(quantization="fp8"))
    factory._validate_config(NeuronConfig(quantization="bf16"))
    factory._validate_config(None)

    with pytest.raises(ValueError, match="--dtype bfloat16"):
        factory_module.check_model_dtype(torch.float16)
    factory_module.check_model_dtype(torch.bfloat16)

    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)
    factory_module.check_prefill_chunking(2048, 2048, None)
    factory_module.check_prefill_chunking(512, 2048, [512])


def test_factory_checks_the_engine_config(config_json, monkeypatch):
    """Inside an engine, from_configs checks the model dtype and the prefill chunking."""
    from types import SimpleNamespace

    import vllm.config

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = _local_src.load().LlavaOnevisionForConditionalGeneration

    def engine(dtype, max_num_batched_tokens):
        config = SimpleNamespace(
            model_config=SimpleNamespace(dtype=dtype, max_model_len=2048),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=max_num_batched_tokens
            ),
        )
        monkeypatch.setattr(
            vllm.config, "get_current_vllm_config_or_none", lambda: config
        )

    # The checkpoint says float16, which vLLM picks without --dtype.
    engine(torch.float16, 2048)
    with pytest.raises(ValueError, match="--dtype bfloat16"):
        factory.from_configs(config_json, NeuronConfig())
    engine(torch.bfloat16, 1024)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory.from_configs(config_json, NeuronConfig())


def _tp_layout(tp: int, cfg) -> dict:
    """Build the attention and MLP of one layer at ``tp`` and return its layout."""
    from unittest import mock

    model = _local_src.load("model")
    group = mock.Mock(world_size=tp, rank_in_group=0)
    with (
        mock.patch.object(model, "get_tp_group", return_value=group),
        torch.device("meta"),
    ):
        attn = model.LlavaOnevisionTextAttention(cfg, layer_idx=0)
        mlp = model.LlavaOnevisionTextMLP(cfg)
    return {
        "q_heads": attn.num_attention_heads_per_rank,
        "kv_heads": attn.num_key_value_heads_per_rank,
        "kv_replicas": attn.num_kv_replicas,
        "qkv_cols": tuple(attn.qkv_proj_weight.shape),
        "mlp": (mlp.num_chunks, mlp.chunk),
    }


def test_tp4_head_layout_and_rejected_tp(config_json):
    """TP 4 gives 7 Q heads, 1 KV head and 2 MLP chunks per rank; TP 3 and 8 fail."""
    cfg = _local_src.load().LlavaOnevisionTextConfig.from_configs(config_json)
    assert _tp_layout(4, cfg) == {
        "q_heads": 7,
        "kv_heads": 1,
        "kv_replicas": 1,
        "qkv_cols": (3584, 7 * 128 + 2 * 128),
        "mlp": (2, 2432),
    }
    # 28 Q heads do not divide by 3 or 8.
    for tp in (3, 8):
        with pytest.raises(ValueError, match="does not divide"):
            _tp_layout(tp, cfg)
    # 28 Q heads divide by 14, but 14 is not a multiple of the 4 KV heads.
    with pytest.raises(ValueError, match="not a multiple of the KV head count"):
        _tp_layout(14, cfg)


def test_lm_head_rejects_tp_that_does_not_divide_vocab(config_json):
    """The vocabulary-sharded LM head needs a TP degree that divides the vocabulary."""
    from unittest import mock

    model = _local_src.load("model")
    cfg = _local_src.load().LlavaOnevisionTextConfig.from_configs(config_json)
    cfg.num_hidden_layers = 1
    cfg.vocab_size = 152130  # not a multiple of 4
    group = mock.Mock(world_size=4, rank_in_group=0)
    with (
        mock.patch.object(model, "get_tp_group", return_value=group),
        mock.patch.object(model, "VocabDimShardedEmbedding", mock.MagicMock()),
        mock.patch.object(model, "set_weight_loader"),
        torch.device("meta"),
        pytest.raises(ValueError, match="Vocabulary size 152130"),
    ):
        model.LlavaOnevisionForCausalLM(cfg)


def test_pinned_revision_matches_readme():
    """The tests and the README pin the same 40-character revision."""
    assert re.fullmatch(r"[0-9a-f]{40}", _utils.REVISION)
    integration = (FOLDER / "test" / "integration" / "test_model.py").read_text()
    assert f'REVISION = "{_utils.REVISION}"' in integration
    readme = (FOLDER / "README.md").read_text()
    revisions = set(re.findall(r"\b[0-9a-f]{40}\b", readme))
    assert revisions == {_utils.REVISION}
