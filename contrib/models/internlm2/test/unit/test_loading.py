# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""InternLM2 registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_checkpoint_is_pinned_revision``: the metadata of the pinned
   revision has the ``config.json`` that the tests copy, and the weight index
   has the expected tensors. ``test_tokenizer``: the remote SentencePiece
   tokenizer class gives the ids of the SentencePiece model with BOS first,
   and vLLM's tokenizer for this model type gives the same ids without BOS.
3. ``test_config_parse``: the ``InternLM2Config`` of the pinned config, read
   as raw JSON, as a dict and through the remote config code (transformers 5
   ``rope_parameters`` layout).
4. ``test_factory_refuses_unsupported_config`` and the engine-config tests:
   the factory refuses the options that this implementation does not have,
   among them a prefill in more than one step without segmented prefill.
5. ``test_attention_head_split`` and ``test_tp_size_checks``: the TP sizes
   that divide the heads, the intermediate dim and the vocabulary build. Other
   TP sizes stop with a clear error.
6. ``test_checkpoint_mapping_coverage``: each model parameter maps to a tensor
   of the pinned weight index, and each tensor of the index is used.
7. ``test_full_model_load``: CPU loads of tiny random-weight checkpoints
   through ``load_weights`` at TP 2 (``.bin`` and ``.safetensors``) and at TP
   8 with the internlm2-7b head layout, checked against slices that the test
   cuts from the original tensors with the index rule of the remote code.
   ``test_load_refuses_unknown_tensors``: a checkpoint tensor that no
   parameter reads (a bias) stops the load.

The tests read the metadata of the pinned revision (about 1.6 MB, downloaded
from the HuggingFace hub unless ``INTERNLM2_CHECKPOINT_PATH`` is set). No
Neuron hardware is needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/internlm2/test/unit/test_loading.py -v
"""

import copy
import json
import os
import re
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from internlm2_test_utils import (
    ARCHITECTURE,
    CHECKPOINT_TOTAL_SIZE,
    COLLECT_TIMEOUT_S,
    DEVICE_TP,
    HF_REVISION,
    PINNED_CONFIG,
    TENSORS_PER_LAYER,
    TINY_OVERRIDES,
    TINY_TP,
    TOKENIZER_SIZE,
    TOP_LEVEL_TENSORS,
    load_remote_config,
    load_tokenizer,
    make_tiny_checkpoint,
    metadata_path,
    random_internlm2_state,
    read_raw_config,
    read_weight_index,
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


def _src_config():
    return src_module("config").InternLM2Config.from_configs(
        copy.deepcopy(PINNED_CONFIG), NeuronConfig()
    )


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

    factory_cls = src_package().InternLM2ForCausalLM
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
    assert calls == [(ARCHITECTURE, "internlm2_neuron.factory:InternLM2ForCausalLM")]
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'internlm2_neuron = "internlm2_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"internlm2_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Pinned checkpoint and tokenizer
# =============================================================================


def test_checkpoint_is_pinned_revision(metadata_dir):
    """The pinned revision has the config and the tensors that the tests expect."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    assert read_raw_config(metadata_dir) == PINNED_CONFIG

    index = read_weight_index(metadata_dir)
    assert index["metadata"]["total_size"] == CHECKPOINT_TOTAL_SIZE
    keys = set(index["weight_map"])
    assert len(keys) == TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS
    assert not any(k.endswith(".bias") for k in keys), "The checkpoint has no bias."
    assert "output.weight" in keys, "The checkpoint has an untied output head."
    assert all(f.endswith(".bin") for f in index["weight_map"].values())

    # The integration test pins the same revision.
    with open(
        os.path.join(os.path.dirname(__file__), "../internlm2_test_utils.py")
    ) as f:
        assert f'HF_REVISION = "{HF_REVISION}"' in f.read()


_TOKENIZER_PROMPTS = (
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):",
)


def test_tokenizer(metadata_dir):
    """The SentencePiece tokenizer class gives the ids of the SentencePiece model.

    vLLM 0.32 loads the tokenizer of this model type as a generic fast
    tokenizer, which gives the same ids without the BOS token. The fast
    tokenizer that ``AutoTokenizer`` builds on transformers 5.17 gives other
    ids, which is why ``load_tokenizer`` does not use it.
    """
    import sentencepiece as spm
    from transformers import AutoTokenizer

    from vllm.tokenizers.registry import get_tokenizer

    tokenizer = load_tokenizer(metadata_dir)
    assert type(tokenizer).__name__ == "InternLM2Tokenizer"
    assert len(tokenizer) == TOKENIZER_SIZE == PINNED_CONFIG["vocab_size"]

    sp = spm.SentencePieceProcessor(
        model_file=os.path.join(metadata_dir, "tokenizer.model")
    )
    vllm_tokenizer = get_tokenizer(metadata_dir, trust_remote_code=True)
    # create_offline_vllm_generate_fn of the integration test requests the
    # logits of vocab_size ids, which must be all ids of the model.
    assert len(vllm_tokenizer) == vllm_tokenizer.vocab_size == TOKENIZER_SIZE
    for prompt in _TOKENIZER_PROMPTS:
        ids = tokenizer(prompt)["input_ids"]
        assert ids == [PINNED_CONFIG["bos_token_id"], *sp.encode(prompt)], prompt
        assert tokenizer.decode(ids, skip_special_tokens=True) == prompt
        assert vllm_tokenizer(prompt)["input_ids"] == ids[1:], prompt
        assert vllm_tokenizer.decode(ids, skip_special_tokens=True) == prompt

    auto = AutoTokenizer.from_pretrained(metadata_dir, trust_remote_code=True)
    prompt = "The color of the sky is"
    assert auto(prompt)["input_ids"] != tokenizer(prompt)["input_ids"]

    # Padding, as the golden helper tokenizes with padding=True.
    batch = tokenizer(["The color of the sky is"], return_tensors="pt", padding=True)
    assert batch["input_ids"].tolist() == [
        tokenizer("The color of the sky is")["input_ids"]
    ]


# =============================================================================
# 3. Config
# =============================================================================

_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "bias",
    "tie_word_embeddings",
)


def test_config_parse(metadata_dir, remote_config):
    """The InternLM2Config of the pinned config has the real geometry."""
    config_cls = src_module("config").InternLM2Config

    from_json = config_cls.from_configs(
        os.path.join(metadata_dir, "config.json"), NeuronConfig()
    )
    from_dict = config_cls.from_configs(copy.deepcopy(PINNED_CONFIG), NeuronConfig())
    from_remote = config_cls.from_configs(remote_config, NeuronConfig())
    for config in (from_json, from_dict, from_remote):
        for field in _GEOMETRY_FIELDS:
            assert getattr(config, field) == PINNED_CONFIG[field], field
        assert config.head_dim == 128
        assert config.torch_dtype == torch.bfloat16
        assert config.neuron_config is not None
        assert config.rope_theta == pytest.approx(1e6)
        assert config.rope_type == "default"
        assert config.rope_scaling is None

    # The remote config is in the BF16 dtype that the golden reference reads.
    assert remote_config.torch_dtype == torch.bfloat16

    # transformers >= 5 moves rope_theta into rope_parameters and writes
    # "dtype". The config must find them there.
    nested = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("rope_theta", "rope_scaling", "torch_dtype")
    }
    nested["rope_parameters"] = {"rope_type": "default", "rope_theta": 500.0}
    nested["dtype"] = "bfloat16"
    config = config_cls.from_configs(nested, None)
    assert config.rope_theta == pytest.approx(500.0)
    assert config.rope_type == "default"
    assert config.torch_dtype == torch.bfloat16

    # As in the HF config, no KV head count means one KV head per query head.
    mha = {k: v for k, v in PINNED_CONFIG.items() if k != "num_key_value_heads"}
    assert config_cls.from_configs(mha).num_key_value_heads == 32
    with pytest.raises(ValueError, match="hidden_size"):
        config_cls.from_configs({**PINNED_CONFIG, "num_attention_heads": 30})


# =============================================================================
# 4. Factory checks
# =============================================================================


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": torch.float16}, "bfloat16"),
        ({"quantization_config": {"quant_method": "awq"}}, "quantized"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"bias": True}, "bias=True"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}, "rope_type"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_type"),
        ({"num_key_value_heads": 6}, "num_key_value_heads"),
    ],
)
def test_factory_refuses_unsupported_config(remote_config, override, message):
    factory_cls = src_package().InternLM2ForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig())

    cfg = copy.deepcopy(remote_config)
    for k, v in override.items():
        setattr(cfg, k, v)
    if "rope_scaling" in override:
        # transformers 5 reads RoPE from rope_parameters.
        cfg.rope_parameters = {**override["rope_scaling"], "rope_theta": 1e6}
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(cfg, NeuronConfig())

    # The raw config.json form gives the same answer.
    raw = copy.deepcopy(PINNED_CONFIG)
    raw.update(
        {
            k: (str(v).split(".")[-1] if k == "torch_dtype" else v)
            for k, v in override.items()
        }
    )
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(raw, NeuronConfig())


@pytest.mark.parametrize(
    "neuron_config, message",
    [
        (NeuronConfig(quantization="fp8"), "quantization"),
        (NeuronConfig(attention_dp_size=2), "attention_dp_size"),
        (NeuronConfig(mlp_dp_size=2), "mlp_dp_size"),
        (NeuronConfig(embedding_dp_size=2), "embedding_dp_size"),
        (NeuronConfig(lm_head_dp_size=2), "lm_head_dp_size"),
        (NeuronConfig(fp8_packed_kv=True), "fp8_packed_kv"),
    ],
)
def test_factory_refuses_neuron_config(remote_config, neuron_config, message):
    factory_cls = src_package().InternLM2ForCausalLM

    factory_cls._validate_config(remote_config, NeuronConfig(quantization="bf16"))
    with pytest.raises(ValueError, match=message):
        factory_cls._validate_config(remote_config, neuron_config)


def _engine_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
    dcp_size: int = 1,
):
    """The parts of a vLLM engine config that the factory reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


@pytest.mark.parametrize(
    "engine_kwargs, message",
    [
        ({}, None),
        ({"cache_dtype": "bfloat16"}, None),
        ({"cache_dtype": "fp8"}, "kv_cache_dtype"),
        ({"dcp_size": 2}, "decode context parallelism"),
        ({"max_model_len": 32768, "max_num_batched_tokens": 32768}, None),
        ({"max_model_len": 4096, "max_num_batched_tokens": 2048}, "segmented prefill"),
    ],
)
def test_factory_checks_engine_config(engine_kwargs, message):
    """The factory checks the KV cache dtype, DCP and the prefill."""
    factory_cls = src_package().InternLM2ForCausalLM
    engine_config = _engine_config(**engine_kwargs)
    if message is None:
        factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    else:
        with pytest.raises(ValueError, match=message):
            factory_cls._validate_engine_config(NeuronConfig(), engine_config)
    # Outside an engine there is nothing to check.
    factory_cls._validate_engine_config(NeuronConfig(), None)


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 2048, 4096, True),
        ([], 2048, 4096, True),
        ([2048], 2048, 4096, False),
        (None, 2048, 2048, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().InternLM2ForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=segments)
    if refused:
        with pytest.raises(ValueError, match="segmented prefill"):
            factory_cls._validate_prefill_config(
                neuron_config, max_num_batched_tokens, max_model_len
            )
    else:
        factory_cls._validate_prefill_config(
            neuron_config, max_num_batched_tokens, max_model_len
        )


def test_factory_reads_the_engine_config(monkeypatch, remote_config):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().InternLM2ForCausalLM
    engine_config = _engine_config(max_model_len=4096, max_num_batched_tokens=2048)
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        factory_cls.from_configs(remote_config, NeuronConfig())


# =============================================================================
# 5. TP sizes
# =============================================================================


@pytest.mark.parametrize(
    "tp_size, expected",
    [(1, (32, 8, 1)), (2, (16, 4, 1)), (4, (8, 2, 1)), (8, (4, 1, 1)), (16, (2, 1, 2))],
)
def test_attention_head_split(tp_size: int, expected: tuple[int, int, int]):
    """32 query heads and 8 KV heads: (Q heads per rank, KV heads per rank, replicas)."""
    split = src_module("model").attention_head_split(32, 8, tp_size)
    assert split == expected


@pytest.mark.parametrize(
    "num_heads, num_kv_heads, tp_size, message",
    [
        (32, 8, 3, "num_attention_heads"),
        (32, 8, 64, "num_attention_heads"),
        (24, 4, 6, "num_key_value_heads"),
    ],
)
def test_attention_head_split_refused(num_heads, num_kv_heads, tp_size, message):
    with pytest.raises(ValueError, match=message):
        src_module("model").attention_head_split(num_heads, num_kv_heads, tp_size)


@pytest.mark.parametrize("tp_size", [2, 4, DEVICE_TP])
def test_tp_size_checks(monkeypatch, tp_size: int):
    """TP 2, 4 and 8 build a decoder layer with the expected weight shapes."""
    model_module = src_module("model")
    config = _src_config()
    _patch_tp_group(monkeypatch, tp_size)
    with torch.device("meta"):
        layer = model_module.InternLM2DecoderLayer(config, layer_idx=0)
    attn = layer.self_attn
    q_heads = 32 // tp_size
    kv_heads = 8 // tp_size
    assert attn.num_attention_heads_per_rank == q_heads
    assert attn.num_key_value_heads_per_rank == kv_heads
    assert attn.num_kv_replicas == 1
    assert attn.num_key_value_groups == 4
    assert attn.qkv_proj_weight.shape == (4096, (q_heads + 2 * kv_heads) * 128)
    assert attn.o_proj_weight.shape == (q_heads * 128, 4096)
    inter = 14336 // tp_size
    assert layer.mlp.gate_proj_weight.shape == (4096, inter)
    assert layer.mlp.up_proj_weight.shape == (4096, inter)
    assert layer.mlp.down_proj_weight.shape == (inter, 4096)


def test_tp_size_refused(monkeypatch):
    """TP 3 does not divide the 32 attention heads."""
    config = _src_config()
    _patch_tp_group(monkeypatch, 3)
    with pytest.raises(ValueError, match="num_attention_heads"):
        with torch.device("meta"):
            src_module("model").InternLM2Attention(config, layer_idx=0)


def test_tp_size_refused_mlp(monkeypatch):
    """An intermediate size that the TP size does not divide is refused."""
    config = _src_config()
    config.intermediate_size = 14336 + 4
    _patch_tp_group(monkeypatch, 8)
    with pytest.raises(ValueError, match="intermediate_size"):
        with torch.device("meta"):
            src_module("model").InternLM2MLP(config)


def test_vocab_not_divisible_refused(monkeypatch):
    """A vocabulary that is not a multiple of the TP size is refused."""
    config = _src_config()
    config.vocab_size = 92544 + 4
    _patch_tp_group(monkeypatch, 8)
    with pytest.raises(ValueError, match="vocab_size"):
        with torch.device("meta"):
            src_module("model").InternLM2ForCausalLM(config)


# =============================================================================
# 6. Checkpoint mapping coverage
# =============================================================================


def test_checkpoint_mapping_coverage(monkeypatch, metadata_dir):
    """Each parameter maps to a checkpoint tensor. Each checkpoint tensor is used."""
    model_cls = src_module("model").InternLM2ForCausalLM
    checkpoint_keys = set(read_weight_index(metadata_dir)["weight_map"])

    _patch_tp_group(monkeypatch, DEVICE_TP)
    with torch.device("meta"):
        model = model_cls(_src_config())
    mappings = model.checkpoint_mappings()
    param_names = {name for name, _ in model.named_parameters()}

    assert set(mappings) == param_names, sorted(set(mappings) ^ param_names)[:5]
    assert set(mappings.values()) == checkpoint_keys, (
        f"not mapped: {sorted(checkpoint_keys - set(mappings.values()))[:5]}, "
        f"not in checkpoint: {sorted(set(mappings.values()) - checkpoint_keys)[:5]}"
    )
    assert len(model.model.layers) == NUM_LAYERS


# =============================================================================
# 7. Full-model loads of tiny checkpoints
# =============================================================================


def _expected_shards(state: dict, raw: dict, rank: int, ws: int, layer: int) -> dict:
    """Cut this rank's shards from the original tensors, without src/ code.

    Q, K and V come from ``wqkv`` with the index rule of the remote code: KV
    group ``h`` holds query heads ``h * groups .. h * groups + groups - 1``,
    then its key head and its value head.
    """
    heads, nkv = raw["num_attention_heads"], raw["num_key_value_heads"]
    d = raw["hidden_size"] // heads
    groups = heads // nkv
    hidden = raw["hidden_size"]
    p = f"model.layers.{layer}."
    grouped = state[p + "attention.wqkv.weight"].view(nkv, groups + 2, d, hidden)
    q_heads = [grouped[h, g] for h in range(nkv) for g in range(groups)]
    q = torch.cat(q_heads, dim=0)
    k = torch.cat([grouped[h, groups] for h in range(nkv)], dim=0)
    v = torch.cat([grouped[h, groups + 1] for h in range(nkv)], dim=0)

    q_rows = heads // ws * d
    if ws >= nkv:
        kv_idx, kv_rows = rank // (ws // nkv), d
    else:
        kv_idx, kv_rows = rank, nkv // ws * d
    inter = raw["intermediate_size"] // ws
    vocab = raw["vocab_size"] // ws

    def rows(w, n, i):
        return w[i * n : (i + 1) * n]

    return {
        "qkv": torch.cat(
            [rows(q, q_rows, rank), rows(k, kv_rows, kv_idx), rows(v, kv_rows, kv_idx)]
        ).t(),
        "o": state[p + "attention.wo.weight"][
            :, rank * q_rows : (rank + 1) * q_rows
        ].t(),
        "gate": rows(state[p + "feed_forward.w1.weight"], inter, rank).t(),
        "up": rows(state[p + "feed_forward.w3.weight"], inter, rank).t(),
        "down": state[p + "feed_forward.w2.weight"][
            :, rank * inter : (rank + 1) * inter
        ].t(),
        "input_norm": state[p + "attention_norm.weight"],
        "post_norm": state[p + "ffn_norm.weight"],
        "norm": state["model.norm.weight"],
        "embed": rows(state["model.tok_embeddings.weight"], vocab, rank),
        "lm_head": rows(state["output.weight"], vocab, rank),
    }


def _check_full_model_load(checkpoint: str, device: str) -> torch.Tensor:
    """Load all weights for this rank the way the runner does. Raise on a problem.

    Return the counts [layers, loaded parameters, checked layers].
    """
    factory_cls = src_package().InternLM2ForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    raw = read_raw_config(checkpoint)
    # The model runner builds the model inside a meta device context and then
    # calls load_weights.
    with torch.device("meta"):
        model = factory_cls.from_configs(
            os.path.join(checkpoint, "config.json"), NeuronConfig()
        )
    model.load_weights(checkpoint, torch.device(device), None)

    params = dict(model.named_parameters())
    problems = {
        "on_meta": [n for n, p in params.items() if p.is_meta],
        "non_bf16": [n for n, p in params.items() if p.dtype != torch.bfloat16],
        "non_finite": [
            n for n, p in params.items() if not torch.isfinite(p.float()).all().item()
        ],
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise AssertionError(f"Rank {rank}: the weight load has problems: {problems}")

    state = random_internlm2_state(raw)
    for layer_idx, layer in enumerate(model.model.layers):
        expected = _expected_shards(state, raw, rank, ws, layer_idx)
        actual = {
            "qkv": layer.self_attn.qkv_proj_weight,
            "o": layer.self_attn.o_proj_weight,
            "gate": layer.mlp.gate_proj_weight,
            "up": layer.mlp.up_proj_weight,
            "down": layer.mlp.down_proj_weight,
            "input_norm": layer.input_layernorm.weight,
            "post_norm": layer.post_attention_layernorm.weight,
            "norm": model.model.norm.weight,
            "embed": model.model.embed_tokens.weight,
            "lm_head": model.lm_head.weight,
        }
        for name, want in expected.items():
            got = actual[name].detach().cpu()
            if got.shape != want.shape or not torch.equal(got, want):
                raise AssertionError(
                    f"Rank {rank} layer {layer_idx}: {name} does not match the "
                    f"checkpoint ({tuple(got.shape)} vs {tuple(want.shape)})."
                )

    return torch.tensor(
        [len(model.model.layers), len(params), len(model.model.layers)],
        dtype=torch.int64,
    )


class _LoadReport(torch.nn.Module):
    """Load the model at construction. Return the counts at each call."""

    def __init__(self, checkpoint: str, device: str):
        super().__init__()
        self.error = None
        self.counts = None
        try:
            self.counts = _check_full_model_load(checkpoint, device)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.counts


def _full_model_load(checkpoint: str, device: str) -> torch.nn.Module:
    """Top-level picklable model load for the full-checkpoint test."""
    return _LoadReport(checkpoint, device)


# The TP 8 case has the head layout of internlm2-7b (32 query heads, 8 KV
# heads: 4 query heads and 1 KV head per rank) with a head size of 32.
_LOAD_CASES = {
    "tp2-bin": (TINY_TP, "bin", {}),
    "tp2-safetensors": (TINY_TP, "safetensors", {}),
    "tp8-bin": (
        DEVICE_TP,
        "bin",
        {"num_attention_heads": 32, "num_key_value_heads": 8},
    ),
}


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("case", list(_LOAD_CASES))
def test_full_model_load(tmp_path, case: str):
    """Load every layer of a tiny checkpoint through load_weights on CPU ranks."""
    from vllm_neuron.utils.executor import MPExecutor

    world_size, fmt, overrides = _LOAD_CASES[case]
    checkpoint = make_tiny_checkpoint(str(tmp_path / case), fmt=fmt, **overrides)
    with open(os.path.join(checkpoint, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_full_model_load, checkpoint=checkpoint, device="cpu"),
        device="cpu",
    )
    executor.dispatch()
    counts = executor.collect(timeout=COLLECT_TIMEOUT_S)

    num_layers = TINY_OVERRIDES["num_hidden_layers"]
    # Per layer: the fused QKV weight, the O projection, the gate, up and down
    # projections and the 2 RMSNorms. Outside the layers: the embedding, the
    # final RMSNorm and the output head.
    num_params = TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * num_layers
    assert len(counts) == world_size
    for rank, c in enumerate(counts):
        c = torch.as_tensor(c).tolist()
        assert c == [num_layers, num_params, num_layers], f"rank {rank}: counts {c}"


def test_load_refuses_unknown_tensors(monkeypatch, tmp_path):
    """A checkpoint tensor that no parameter reads (a bias) stops the load."""
    checkpoint = make_tiny_checkpoint(str(tmp_path / "bias"), num_shards=1)
    shard = os.path.join(checkpoint, "pytorch_model-00001-of-00001.bin")
    tensors = torch.load(shard, weights_only=True)
    tensors["model.layers.0.attention.wqkv.bias"] = torch.zeros(3, dtype=torch.bfloat16)
    torch.save(tensors, shard)

    _patch_tp_group(monkeypatch, 1)
    config = src_module("config").InternLM2Config.from_configs(
        os.path.join(checkpoint, "config.json"), NeuronConfig()
    )
    with torch.device("meta"):
        model = src_module("model").InternLM2ForCausalLM(config)
    with pytest.raises(ValueError, match="wqkv.bias"):
        model.load_weights(checkpoint, torch.device("cpu"), None)

    # Without the bias, the same model loads, and no parameter stays on meta.
    del tensors["model.layers.0.attention.wqkv.bias"]
    torch.save(tensors, shard)
    with torch.device("meta"):
        model = src_module("model").InternLM2ForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    assert not any(p.is_meta for p in model.parameters())
