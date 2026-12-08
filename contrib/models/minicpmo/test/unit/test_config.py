# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config and factory checks of the MiniCPM-o contrib model. CPU only.

These tests check:

1. ``MiniCPMOTextConfig.from_configs`` maps the text decoder fields of the
   pinned checkpoint, from each form that callers give (the HF config object,
   the ``config.json`` dict and a checkpoint path).
2. The config and the factory reject what this model does not implement:
   tied embeddings, a sliding window, an activation other than SiLU, a RoPE
   type other than ``default``, a quantization other than BF16, and a chunked
   prefill without segmented prefill. The factory builds the text model when
   the runner also passes the default encoder config.
3. The TP head layout and the MLP chunks at the tested TP 4, and the TP
   degrees that the model rejects.
4. The tests and the README pin the same checkpoint revision.

The tests read the config of the pinned revision from
``MINICPMO_CHECKPOINT_DIR``, or download it from the HuggingFace Hub. The HF
config class is the checkpoint's own code (``configuration_minicpm.py``), so
the HF config form needs ``trust_remote_code=True``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/minicpmo/test/unit -v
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
    name = "contrib_minicpmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmo_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]

# The text decoder of MiniCPM-o 2.6.
EXPECTED = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "vocab_size": 151700,
    "max_position_embeddings": 32768,
}


def _hf_config():
    """Return the HF config object of the pinned checkpoint (its own code)."""
    from transformers import AutoConfig

    local = _reference.local_checkpoint_dir()
    if local is not None:
        return AutoConfig.from_pretrained(local, trust_remote_code=True)
    return AutoConfig.from_pretrained(
        _reference.MODEL_ID, revision=_reference.REVISION, trust_remote_code=True
    )


def _check_fields(cfg):
    for key, value in EXPECTED.items():
        assert getattr(cfg, key) == value, f"{key}: {getattr(cfg, key)} != {value}"
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.rope_scaling is None
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is False
    assert cfg.use_sliding_window is False
    assert cfg.hidden_act == "silu"


def test_config_from_pinned_checkpoint():
    """Each config form of the pinned checkpoint gives the same text config."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Config = _local_src.load().MiniCPMOTextConfig
    config_json = _reference.read_config_json()
    assert config_json["architectures"] == [_reference.ARCHITECTURE]
    assert config_json["model_type"] == "minicpmo"
    # The text decoder has full attention: the sliding window is off.
    assert config_json["use_sliding_window"] is False

    hf_config = _hf_config()
    neuron_config = NeuronConfig()
    sources = {
        "HF config": hf_config,
        "config.json dict": config_json,
        "checkpoint path": str(
            pathlib.Path(_reference.checkpoint_file("config.json")).parent
        ),
    }
    for label, source in sources.items():
        cfg = Config.from_configs(source, neuron_config)
        _check_fields(cfg)
        assert cfg.neuron_config is neuron_config, label


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        (
            {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            "RoPE type 'yarn'",
        ),
        ({"num_key_value_heads": 5}, "num_key_value_heads"),
    ],
    ids=["tied", "sliding_window", "gelu", "yarn", "heads"],
)
def test_config_rejects_unsupported(overrides, match):
    """The text config rejects a feature that the model does not implement."""
    Config = _local_src.load().MiniCPMOTextConfig
    config_json = dict(_reference.read_config_json(), **overrides)
    with pytest.raises(ValueError, match=match):
        Config.from_configs(config_json)


def test_factory_rejects_unsupported(monkeypatch):
    """The factory rejects a quantization and an unsafe chunked prefill.

    It ignores the encoder config that the plugin fills in.
    """
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory_module = _local_src.load("factory")
    Factory = factory_module.MiniCPMO

    Factory._validate_config(None)
    Factory._validate_config(NeuronConfig())
    bad = NeuronConfig()
    bad.quantization = "fp8_typo"
    with pytest.raises(ValueError, match="Quantization 'fp8_typo'"):
        Factory._validate_config(bad)

    # The plugin fills in a default encoder config for a config with a
    # vision_config. The factory ignores it and builds the text model from the
    # text neuron config (test_vllm_engine_cpu.py builds it in an engine).
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    calls = []

    def _record(cls, hf_config, neuron_config):
        calls.append((hf_config, neuron_config))
        return "built"

    monkeypatch.setattr(Factory, "_select_implementation", classmethod(_record))
    text_nc = NeuronConfig()
    config_json = _reference.read_config_json()
    assert (
        Factory.from_configs(
            config_json,
            text_neuron_config=text_nc,
            encoder_neuron_config=EncoderNeuronConfig(),
        )
        == "built"
    )
    assert calls == [(config_json, text_nc)]
    monkeypatch.undo()

    # Segmented prefill attends to the cached context, and a one-step prefill
    # has no earlier chunk.
    factory_module.check_prefill_chunking(1024, 8192, [1024])
    factory_module.check_prefill_chunking(2048, 2048, None)
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module.check_prefill_chunking(1024, 2048, None)

    # The factory reads the token budget from the vLLM config of the process.
    import vllm.config

    class _Fake:
        def __init__(self, max_num_batched_tokens, max_model_len):
            self.scheduler_config = type(
                "S", (), {"max_num_batched_tokens": max_num_batched_tokens}
            )()
            self.model_config = type("M", (), {"max_model_len": max_model_len})()

    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config", lambda: _Fake(1024, 2048)
    )
    with pytest.raises(ValueError, match="segmented prefill is off"):
        factory_module._check_vllm_prefill_config(NeuronConfig())
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory_module._check_vllm_prefill_config(segmented)


def test_tp_layout_and_mlp_chunks():
    """TP 4 gives 7 Q heads, 1 KV head and two MLP chunks per rank."""
    model = _local_src.load("model")

    assert model.tp_head_layout(28, 4, 4) == (7, 1, 1)
    assert model.tp_head_layout(28, 4, 2) == (14, 2, 1)
    assert model.tp_head_layout(28, 4, 1) == (28, 4, 1)
    assert model.tp_head_layout(28, 4, 28) == (1, 1, 7)
    with pytest.raises(ValueError, match="num_attention_heads"):
        model.tp_head_layout(28, 4, 8)
    with pytest.raises(ValueError, match="not a multiple of num_key_value_heads"):
        model.tp_head_layout(28, 4, 14)

    # 18944 / 4 = 4736 columns per rank: padded to 4864, two chunks of 2432.
    padded, chunks = model.mlp_chunking(EXPECTED["intermediate_size"] // 4)
    assert (padded, chunks) == (4864, 2)
    assert (padded // chunks) % model.MLP_CHUNK_ALIGN == 0
    assert padded // chunks <= model.MLP_MAX_CHUNK
    assert model.mlp_chunking(EXPECTED["intermediate_size"] // 2) == (9600, 3)
    assert EXPECTED["vocab_size"] % 4 == 0


def test_mlp_padding_is_zero():
    """The MLP loaders pad the intermediate columns of a rank with zeros."""
    weight_loaders = _local_src.load("weight_loaders")

    torch.manual_seed(0)
    gate = torch.randn(4 * 6, 8)  # [I, H] with 6 columns per rank at TP 4
    down = torch.randn(8, 4 * 6)  # [H, I]
    up_loader = weight_loaders.chunked_mlp_up_loader(6, 4, 8, 2)
    down_loader = weight_loaders.chunked_mlp_down_loader(6, 4, 8, 2)
    for rank in range(4):
        up = up_loader.transform([gate], rank)
        dn = down_loader.transform([down], rank)
        assert up.shape == (2, 8, 4) and dn.shape == (2, 4, 8)
        cols = slice(rank * 6, (rank + 1) * 6)
        assert torch.equal(torch.cat(list(up), dim=1)[:, :6], gate[cols].T)
        assert torch.equal(torch.cat(list(dn), dim=0)[:6], down[:, cols].T)
        assert torch.all(torch.cat(list(up), dim=1)[:, 6:] == 0)
        assert torch.all(torch.cat(list(dn), dim=0)[6:] == 0)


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
