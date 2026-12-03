# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""MiniCPM registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_checkpoint_is_pinned_revision``: the metadata of the pinned revision
   has the ``config.json`` that the tests copy, and the integration test pins
   the same revision. ``test_tokenizer``: the tokenizer decodes exactly the
   vocabulary that the model scores, and it adds ``<s>``.
3. ``test_config_parse``: the ``MiniCPMConfig`` of the pinned config, read as
   a ``config.json`` path, as a dict and through the remote config code
   (transformers 5 ``rope_parameters`` layout).
4. ``test_factory_refuses_*`` and ``test_factory_checks_engine_config``: the
   factory refuses the options that this implementation does not have, among
   them a prefill in more than one step without segmented prefill.
5. ``test_attention_head_split`` and ``test_tp_size_refused``: the TP sizes
   that divide the heads and give an even head count per rank build. Other TP
   sizes stop with a clear error. ``test_o_proj_head_groups``: the head groups
   of the prefill o_proj.
6. ``test_checkpoint_mapping_coverage``: each model parameter has a mapping,
   and the mappings use each tensor name of the checkpoint exactly once
   (the tied LM head reads the embedding).
7. ``test_open_checkpoint_selects_the_format``: ``.bin`` checkpoints open
   with ``TorchBinCheckpoint`` and safetensors checkpoints with the plugin's
   ``SafetensorsCheckpoint``. ``test_open_checkpoint_reads_the_engine_revision``:
   a Hub checkpoint opens at the engine's ``--revision``.
8. ``test_full_model_load``: a TP 2 CPU load of the tiny random-weight
   ``.bin`` checkpoint through ``load_weights``, checked against slices of the
   checkpoint tensors, with the padding rows of the embedding and the LM head
   zero. ``test_load_weights_refuses_unexpected_tensors``: a checkpoint with an
   unused tensor (an untied ``lm_head.weight``) stops the load.

The tests read the metadata of the pinned revision (about 5 MB, downloaded
from the HuggingFace hub unless ``MINICPM_CHECKPOINT_PATH`` is set). No
Neuron hardware is needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/minicpm/test/unit/test_loading.py -v
"""

import copy
import math
import os
import re
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from minicpm_test_utils import (
    ARCHITECTURE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TOP_LEVEL_TENSORS,
    load_remote_config,
    load_tokenizer,
    make_tiny_checkpoint,
    metadata_path,
    read_raw_config,
    src_config,
)

NUM_LAYERS = PINNED_CONFIG["num_hidden_layers"]


class _FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _patch_tp_group(monkeypatch, world_size: int, rank: int = 0) -> None:
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: _FakeTPGroup(world_size, rank)
    )


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


@pytest.fixture(scope="module")
def remote_config(metadata_dir):
    return load_remote_config(metadata_dir)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_minicpm")))


def _factory():
    return src_package().MiniCPMForCausalLM


# =============================================================================
# 1. Registration
# =============================================================================


def test_registration_contract(monkeypatch):
    """The entry point registers the checkpoint architecture with the factory."""
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    factory_cls = _factory()
    plugin = src_module("plugin")

    assert PINNED_CONFIG["architectures"] == [ARCHITECTURE]
    assert getattr(src_package(), ARCHITECTURE) is factory_cls, (
        f"src/__init__.py must export {ARCHITECTURE}."
    )

    # The entry point registers "<package>.factory:<class>". The package name
    # comes from pyproject.toml, so check the module path and the class name.
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    plugin.register()
    assert calls == [(ARCHITECTURE, "minicpm_neuron.factory:MiniCPMForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'minicpm_neuron = "minicpm_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"minicpm_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Pinned checkpoint and tokenizer
# =============================================================================


def test_checkpoint_is_pinned_revision(metadata_dir):
    """The pinned revision has the config that the tests copy."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert read_raw_config(metadata_dir) == PINNED_CONFIG

    # The integration test reads the revision from the shared helper module.
    test_dir = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(test_dir, "minicpm_test_utils.py")) as f:
        assert f'HF_REVISION = "{HF_REVISION}"' in f.read()
    with open(os.path.join(test_dir, "integration", "test_model.py")) as f:
        assert "HF_REVISION" in f.read()


def test_tokenizer(metadata_dir):
    """The tokenizer decodes the model vocabulary and adds ``<s>``."""
    tokenizer = load_tokenizer(metadata_dir)
    assert len(tokenizer) == PINNED_CONFIG["vocab_size"]
    ids = tokenizer("The color of the sky is")["input_ids"]
    assert ids[0] == tokenizer.bos_token_id == PINNED_CONFIG["bos_token_id"]
    assert tokenizer.eos_token_id == PINNED_CONFIG["eos_token_id"]


# =============================================================================
# 3. Config parse
# =============================================================================


def _check_parsed(cfg) -> None:
    assert cfg.head_dim == 64
    assert cfg.num_hidden_layers == 40
    assert cfg.num_attention_heads == cfg.num_key_value_heads == 36
    assert cfg.intermediate_size == 5760
    assert cfg.vocab_size == 122753
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings
    assert cfg.rope_theta == 10000.0
    assert cfg.scale_emb == 12
    assert cfg.residual_scale == pytest.approx(1.4 / math.sqrt(40))
    assert cfg.logit_divisor == pytest.approx(9.0)


def test_config_parse(metadata_dir, remote_config):
    """The pinned config parses the same from a path, a dict and the remote class."""
    config_cls = src_module("config").MiniCPMConfig
    _check_parsed(config_cls.from_configs(os.path.join(metadata_dir, "config.json")))
    _check_parsed(config_cls.from_configs(copy.deepcopy(PINNED_CONFIG)))
    parsed = config_cls.from_configs(remote_config, NeuronConfig())
    _check_parsed(parsed)
    assert parsed.neuron_config is not None
    # transformers 5 moves the RoPE settings to rope_parameters.
    assert remote_config.rope_parameters["rope_type"] == "default"


# =============================================================================
# 4. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": "float16"}, "bfloat16"),
        ({"scale_emb": None}, "trust-remote-code"),
        ({"rope_scaling": {"type": "dynamic", "factor": 2.0}}, "default RoPE"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "default RoPE"),
        ({"hidden_act": "gelu"}, "silu"),
        ({"attention_bias": True}, "attention_bias"),
        ({"tie_word_embeddings": False}, "tied LM head"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"num_experts": 8, "num_experts_per_tok": 2}, "dense MLP only"),
        ({"num_attention_heads": 35}, "not divisible"),
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    config = {**PINNED_CONFIG, **override}
    with pytest.raises(ValueError, match=message):
        _factory()._validate_config(SimpleNamespace(**config), None)


def test_factory_accepts_pinned_configs(remote_config):
    """The raw pinned config and the remote config class both pass."""
    _factory()._validate_config(SimpleNamespace(**PINNED_CONFIG), None)
    _factory()._validate_config(remote_config, NeuronConfig())


@pytest.mark.parametrize(
    "neuron_config, message",
    [
        ({"quantization": "fp8"}, "quantization"),
        ({"attention_dp_size": 2}, "attention_dp_size"),
        ({"mlp_dp_size": 2}, "mlp_dp_size"),
        ({"fp8_packed_kv": True}, "fp8_packed_kv"),
    ],
)
def test_factory_refuses_neuron_config(remote_config, neuron_config, message):
    with pytest.raises(ValueError, match=message):
        _factory()._validate_config(
            remote_config, NeuronConfig.from_dict(neuron_config)
        )


def _engine(cache_dtype="auto", dcp=1, max_model_len=2048, max_num_batched_tokens=2048):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )


@pytest.mark.parametrize(
    "engine_kwargs, neuron_config, message",
    [
        ({"cache_dtype": "fp8"}, {}, "bfloat16"),
        ({"dcp": 2}, {}, "decode context"),
        ({"max_num_batched_tokens": 512}, {}, "segmented prefill"),
        ({}, {}, None),
        ({"max_num_batched_tokens": 512}, {"kv_segment_size_buckets": [512]}, None),
    ],
)
def test_factory_checks_engine_config(engine_kwargs, neuron_config, message):
    vllm_config = _engine(**engine_kwargs)
    neuron_config = NeuronConfig.from_dict(neuron_config)
    if message is None:
        _factory()._validate_engine_config(neuron_config, vllm_config)
        return
    with pytest.raises(ValueError, match=message):
        _factory()._validate_engine_config(neuron_config, vllm_config)


def test_factory_engine_config_outside_engine():
    """Outside an engine (no vllm_config) the engine checks do nothing."""
    _factory()._validate_engine_config(None, None)


# =============================================================================
# 5. TP head split
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, heads_per_rank", [(1, 36), (2, 18), (3, 12), (6, 6), (9, 4), (18, 2)]
)
def test_attention_head_split(monkeypatch, tp_size: int, heads_per_rank: int):
    _patch_tp_group(monkeypatch, tp_size)
    cfg = src_config(PINNED_CONFIG)
    with torch.device("meta"):
        attn = src_module("model").MiniCPMAttention(cfg, layer_idx=0)
        mlp = src_module("model").MiniCPMMLP(cfg)
    assert attn.num_attention_heads_per_rank == heads_per_rank
    assert attn.num_key_value_heads_per_rank == heads_per_rank
    assert attn.num_kv_replicas == 1
    assert tuple(attn.qkv_proj_weight.shape) == (2304, 3 * heads_per_rank * 64)
    assert tuple(attn.o_proj_weight.shape) == (heads_per_rank * 64, 2304)
    assert mlp.intermediate_size_per_rank == 5760 // tp_size


@pytest.mark.parametrize(
    "tp_size, message",
    [
        (4, "even number of query heads"),
        (12, "even number of query heads"),
        (36, "even number of query heads"),
        (5, "not divisible"),
        (8, "not divisible"),
    ],
)
def test_tp_size_refused(monkeypatch, tp_size: int, message: str):
    _patch_tp_group(monkeypatch, tp_size)
    cfg = src_config(PINNED_CONFIG)
    with torch.device("meta"), pytest.raises(ValueError, match=message):
        src_module("model").MiniCPMAttention(cfg, layer_idx=0)


@pytest.mark.parametrize(
    "num_heads, groups", [(36, 3), (18, 2), (12, 1), (6, 1), (17, 1), (34, 2)]
)
def test_o_proj_head_groups(num_heads: int, groups: int):
    model = src_module("model")
    assert model._o_proj_head_groups(num_heads) == groups
    assert num_heads % groups == 0
    assert num_heads // groups <= model.O_PROJ_MAX_HEADS


# =============================================================================
# 6. Checkpoint mappings
# =============================================================================


def _checkpoint_tensor_names(num_layers: int) -> set[str]:
    names = {"model.embed_tokens.weight", "model.norm.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        names |= {f"{p}.self_attn.{n}_proj.weight" for n in ("q", "k", "v", "o")} | {
            f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up", "down")
        }
        names |= {f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"}
    return names


def test_checkpoint_mapping_coverage(monkeypatch):
    """Every parameter maps to checkpoint tensors; every tensor is used."""
    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = src_module("model").MiniCPMForCausalLM.from_configs(
            copy.deepcopy(PINNED_CONFIG), NeuronConfig()
        )
    mappings = model.get_weight_mappings()
    params = {name for name, _ in model.named_parameters()}
    assert params == set(mappings)

    used = []
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    expected = _checkpoint_tensor_names(NUM_LAYERS)
    assert len(expected) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS
    assert set(used) == expected
    # The tied LM head is the only parameter that reads a tensor a second time.
    assert len(used) == len(expected) + 1
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"

    # The vocabulary does not divide by 2. The LM head pads it by one column.
    assert model.vocab_size_per_rank == 122754 // DEVICE_TP
    assert model.padded_vocab_size == 122754


# =============================================================================
# 7. Checkpoint format
# =============================================================================


def test_open_checkpoint_selects_the_format(tmp_path, tiny_checkpoint):
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    bin_checkpoint = src_module("bin_checkpoint")
    checkpoint = bin_checkpoint.open_checkpoint(tiny_checkpoint)
    assert isinstance(checkpoint, bin_checkpoint.TorchBinCheckpoint)
    assert checkpoint.get_num_files() == 1
    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    assert checkpoint.get_tensor_names() == _checkpoint_tensor_names(num_layers)

    from safetensors.torch import save_file

    st_dir = tmp_path / "st"
    st_dir.mkdir()
    save_file({"x": torch.zeros(2)}, str(st_dir / "model.safetensors"))
    assert isinstance(
        bin_checkpoint.open_checkpoint(str(st_dir)), SafetensorsCheckpoint
    )

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="pytorch_model"):
        bin_checkpoint.open_checkpoint(str(empty))


def test_open_checkpoint_reads_the_engine_revision(monkeypatch, tiny_checkpoint):
    """A Hub checkpoint opens at the engine's --revision."""
    import huggingface_hub
    import vllm.config

    calls = []

    def list_repo_files(repo_id, revision=None):
        calls.append(("list", repo_id, revision))
        return ["config.json", "pytorch_model.bin", "sub/pytorch_model.bin"]

    def hf_hub_download(repo_id, filename, revision=None, cache_dir=None):
        calls.append(("download", repo_id, filename, revision))
        return os.path.join(tiny_checkpoint, filename)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", list_repo_files)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    engine = SimpleNamespace(model_config=SimpleNamespace(revision=HF_REVISION))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: engine)

    bin_checkpoint = src_module("bin_checkpoint")
    checkpoint = bin_checkpoint.open_checkpoint("openbmb/MiniCPM-2B-sft-bf16")
    assert isinstance(checkpoint, bin_checkpoint.TorchBinCheckpoint)
    assert checkpoint.get_num_files() == 1
    assert "model.norm.weight" in checkpoint.get_tensor_names()
    repo = "openbmb/MiniCPM-2B-sft-bf16"
    assert calls == [
        ("list", repo, HF_REVISION),
        ("list", repo, HF_REVISION),
        ("download", repo, "pytorch_model.bin", HF_REVISION),
    ]


# =============================================================================
# 8. Full-model load at TP 2
# =============================================================================


def _check_full_model_load(checkpoint: str) -> torch.Tensor:
    """Load the tiny checkpoint on this rank. Compare each shard with the tensors."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    config = read_raw_config(checkpoint)
    model = src_module("model").MiniCPMForCausalLM.from_configs(
        copy.deepcopy(config), NeuronConfig()
    )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    hf = torch.load(
        os.path.join(checkpoint, "pytorch_model.bin"),
        map_location="cpu",
        weights_only=True,
    )

    heads = config["num_attention_heads"] // world_size
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    q_rows = heads * head_dim
    inter = config["intermediate_size"] // world_size
    vocab = config["vocab_size"]
    per_rank_vocab = math.ceil(vocab / world_size)

    def rows(t: torch.Tensor, n: int) -> torch.Tensor:
        return t[rank * n : (rank + 1) * n]

    def vocab_rows(t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(per_rank_vocab, t.shape[1], dtype=t.dtype)
        part = t[rank * per_rank_vocab : (rank + 1) * per_rank_vocab]
        out[: part.shape[0]] = part
        return out

    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}"
        attn = f"{p}.self_attn"
        expected = {
            "qkv": torch.cat(
                [rows(hf[f"{attn}.{n}_proj.weight"], q_rows) for n in ("q", "k", "v")],
                dim=0,
            ).t(),
            "o": hf[f"{attn}.o_proj.weight"][
                :, rank * q_rows : (rank + 1) * q_rows
            ].t(),
            "gate": rows(hf[f"{p}.mlp.gate_proj.weight"], inter).t(),
            "up": rows(hf[f"{p}.mlp.up_proj.weight"], inter).t(),
            "down": hf[f"{p}.mlp.down_proj.weight"][
                :, rank * inter : (rank + 1) * inter
            ].t(),
            "input_norm": hf[f"{p}.input_layernorm.weight"],
            "post_norm": hf[f"{p}.post_attention_layernorm.weight"],
        }
        actual = {
            "qkv": layer.self_attn.qkv_proj_weight,
            "o": layer.self_attn.o_proj_weight,
            "gate": layer.mlp.gate_proj_weight,
            "up": layer.mlp.up_proj_weight,
            "down": layer.mlp.down_proj_weight,
            "input_norm": layer.input_layernorm.weight,
            "post_norm": layer.post_attention_layernorm.weight,
        }
        for name, want in expected.items():
            got = actual[name].detach()
            if got.shape != want.shape or not torch.equal(got, want):
                raise AssertionError(
                    f"Rank {rank} layer {i}: {name} does not match the checkpoint "
                    f"({tuple(got.shape)} vs {tuple(want.shape)})."
                )

    embed = vocab_rows(hf["model.embed_tokens.weight"])
    for name, got in (
        ("embed", model.model.embed_tokens.weight),
        ("lm_head", model.lm_head.weight),
    ):
        if not torch.equal(got.detach(), embed):
            raise AssertionError(f"Rank {rank}: {name} does not match the embedding.")
    if not torch.equal(model.model.norm.weight.detach(), hf["model.norm.weight"]):
        raise AssertionError(f"Rank {rank}: the final norm does not match.")

    pad_rows = per_rank_vocab * (rank + 1) - vocab
    return torch.tensor([len(model.model.layers), max(pad_rows, 0)])


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint)


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(tiny_checkpoint):
    """Load every layer of the tiny checkpoint at TP 2 through load_weights."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=DEVICE_TP,
        model_load=partial(_full_model_load, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    counts = [
        torch.as_tensor(c).tolist() for c in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]
    # 515 ids over 2 ranks: 258 rows each, the last row of rank 1 is padding.
    assert counts == [[TINY_OVERRIDES["num_hidden_layers"], 0], [2, 1]]


def test_load_weights_refuses_unexpected_tensors(monkeypatch, tmp_path):
    """A tensor that no parameter reads (an untied LM head) stops the load."""
    _patch_tp_group(monkeypatch, 1)
    checkpoint = make_tiny_checkpoint(str(tmp_path))
    path = os.path.join(checkpoint, "pytorch_model.bin")
    state = torch.load(path, weights_only=True)
    state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
    torch.save(state, path)

    model = src_module("model").MiniCPMForCausalLM.from_configs(
        read_raw_config(checkpoint), NeuronConfig()
    )
    with pytest.raises(ValueError, match="lm_head.weight"):
        model.load_weights(checkpoint, torch.device("cpu"), None)
