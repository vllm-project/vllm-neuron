# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Limite registration, configuration and loading tests (CPU).

1. ``test_registration_contract``: the plugin entry point registers the
   architecture string of the checkpoint, and the factory satisfies vLLM's
   model protocol for a text generation model.
2. ``test_config_parse``: the ``LimiteConfig`` of the pinned ``config.json``.
   ``test_config_parse_hf_config``: the same from the HF config object of the
   checkpoint code, which keeps ``sliding_window + 1`` as an attribute.
3. ``test_factory_accepts_pinned_config`` and
   ``test_factory_refuses_unsupported_config``: the factory refuses the
   options that this implementation does not have.
   ``test_factory_refuses_chunked_prefill_without_segments``: the factory
   refuses a prefill in more than one step when segmented prefill is off.
   ``test_factory_refuses_fp8_kv_cache``: the factory refuses a KV cache dtype
   other than BF16. ``test_factory_reads_the_engine_config``: the factory reads
   those settings from the engine config when the model runner builds it.
4. ``test_tp_size_checks`` and ``test_tp_size_refused``: TP 1 and TP 2 build
   the full-size model (on the meta device). Other TP sizes stop with a clear
   error, because the checkpoint has 2 KV heads.
5. ``test_checkpoint_mapping_coverage``: each checkpoint tensor of the pinned
   revision has a mapping, with the expected shape and dtype, and each mapped
   key exists. The tensor list comes from the safetensors header on the
   HuggingFace hub, so the test downloads no weights.
6. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint through ``load_weights``. Each rank compares its folded and
   sharded parameters with slices that the test reads from the safetensors
   file.
7. ``test_kv_write_maps_padding_slots_to_the_null_block``: a slot mapping
   with padding slots (-1) writes the null block 0 and leaves the other cache
   blocks unchanged.

``test_config_parse_hf_config``, ``test_checkpoint_mapping_coverage`` and
``test_full_model_load`` download the config, the modeling code or the
safetensors header of the pinned revision (no weights). Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/limite/test/unit/test_loading.py -v
"""

import json
import os
from functools import partial

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module, src_package
from limite_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    PINNED_CONFIG,
    TINY_TP,
    hf_code_dir,
    import_hf_limite,
    make_tiny_checkpoint,
    read_checkpoint_tensors,
    src_config,
    write_pinned_config,
)

COLLECT_TIMEOUT_S = 1800.0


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
def pinned_config_dir(tmp_path_factory) -> str:
    """A directory with the pinned ``config.json`` and no weights."""
    return write_pinned_config(str(tmp_path_factory.mktemp("limite_config")))


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_limite")))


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

    factory_cls = src_package().LimiteForCausalLM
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
    plugin.register()
    assert calls == [(ARCHITECTURE, "limite_neuron.factory:LimiteForCausalLM")] * 2
    with open(os.path.join(os.path.dirname(__file__), "../../pyproject.toml")) as f:
        pyproject = f.read()
    assert 'limite_neuron = "limite_neuron.plugin:register"' in pyproject
    assert 'package-dir = {"limite_neuron" = "src"}' in pyproject

    # vLLM checks the model protocol when the class is registered.
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)


# =============================================================================
# 2. Config
# =============================================================================


def _check_pinned_config(config) -> None:
    assert config.torch_dtype == torch.bfloat16
    assert config.vocab_size == 151680
    assert config.hidden_size == 1280
    assert config.intermediate_size == 3328
    assert config.num_hidden_layers == 48
    assert (config.num_attention_heads, config.num_key_value_heads) == (10, 2)
    assert config.head_dim == 128
    assert config.max_position_embeddings == 131072
    assert config.attention_softmax_scale == 0.1
    # The serialized value is the window rule k >= q - 1024.
    assert config.sliding_window == 1024
    assert config.global_layers == list(range(3, 48, 4))
    assert config.ve_layers == list(range(1, 48, 3))
    assert config.xsa_layers == list(range(48))
    assert config.mudd_tap_idx == {"24": [0, 12, 24], "47": [0, 23, 47]}
    assert config.retained_taps() == [0, 12, 23]
    assert config.is_global_layer(7) and not config.is_global_layer(4)
    assert config.tap_indices(24) == [0, 12, 24] and config.tap_indices(25) is None
    assert config.rope_base_local == 1024.0 and config.rope_n_pairs == 32
    assert config.softcap_logits == {"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"}
    assert config.lm_head_precision_mode == "oracle_exact"
    assert config.tie_word_embeddings


def test_config_parse(pinned_config_dir):
    config_cls = src_module("config").LimiteConfig
    path = os.path.join(pinned_config_dir, "config.json")
    neuron_config = NeuronConfig()
    config = config_cls.from_configs(path, neuron_config)
    _check_pinned_config(config)
    assert config.neuron_config is neuron_config
    with open(path) as f:
        _check_pinned_config(config_cls.from_configs(json.load(f)))

    # The RoPE settings: the Neuron loader builds the model under a meta
    # device context, so the settings must not read a tensor value.
    model = src_module("model")
    with torch.device("meta"):
        rope = model.limite_rope_frequency(config)
    expected_step = torch.linspace(0.0, 1.0, config.rope_n_pairs, dtype=torch.float32)
    assert rope.step == expected_step[1].item()
    assert (rope.n_pairs, rope.head_dim, rope.base) == (32, 128, 1024.0)


def test_config_parse_hf_config():
    """The HF config object of the checkpoint code gives the same config."""
    code_dir = hf_code_dir()
    configuration, _ = import_hf_limite(code_dir)
    hf_config = configuration.LimiteConfig.from_pretrained(code_dir)
    # The checkpoint code keeps the window span (sliding_window + 1).
    assert hf_config.sliding_window == 1025
    config = src_module("config").LimiteConfig.from_configs(hf_config, NeuronConfig())
    _check_pinned_config(config)
    src_package().LimiteForCausalLM._validate_config(hf_config, NeuronConfig())


# =============================================================================
# 3. Factory checks
# =============================================================================


def test_factory_accepts_pinned_config():
    src_package().LimiteForCausalLM._validate_config(PINNED_CONFIG, NeuronConfig())


@pytest.mark.parametrize(
    "override, message",
    [
        ({"torch_dtype": "float16", "dtype": "float16"}, "bfloat16 only"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
        ({"softcap_logits": {"a": 23.0, "kind": "tanh"}}, "softcap_logits"),
        ({"softcap_logits": {"a": 23.0, "b": 5.0, "kind": "sigmoid"}}, "softcap"),
        ({"lm_head_precision_mode": "fp32_accumulate"}, "lm_head_precision_mode"),
        ({"ve_dim": 256}, "ve_dim"),
        ({"attn_gate_channels": 2048}, "attn_gate_channels"),
        ({"ve_gate_channels": 2048}, "ve_gate_channels"),
        ({"mudd_mlp": False}, "mudd_mlp"),
        ({"mudd_tap_idx": {"24": [0, 30, 24]}}, "later layer"),
        ({"mudd_tap_idx": {"48": [0, 12, 47]}}, "not valid"),
        ({"mudd_tap_idx": {"24": [0, 6, 12, 24]}}, "not valid"),
    ],
    ids=[
        "dtype",
        "quantization",
        "softcap_kind",
        "softcap_fields",
        "lm_head_mode",
        "ve_dim",
        "attn_gate_channels",
        "ve_gate_channels",
        "mudd_mlp",
        "mudd_tap_later_layer",
        "mudd_layer_range",
        "mudd_tap_count",
    ],
)
def test_factory_refuses_unsupported_config(override, message):
    bad = {**PINNED_CONFIG, **override}
    with pytest.raises(ValueError, match=message):
        src_package().LimiteForCausalLM._validate_config(bad, NeuronConfig())


def test_factory_refuses_neuron_config_quantization():
    neuron_config = NeuronConfig()
    neuron_config.quantization = "fp8"
    with pytest.raises(ValueError, match="quantization"):
        src_package().LimiteForCausalLM._validate_config(PINNED_CONFIG, neuron_config)


@pytest.mark.parametrize(
    "segments, max_num_batched_tokens, max_model_len, refused",
    [
        (None, 4096, 9216, True),
        ([], 4096, 9216, True),
        ([4096], 4096, 9216, False),
        (None, 9216, 9216, False),
        (None, 256, 256, False),
    ],
)
def test_factory_refuses_chunked_prefill_without_segments(
    segments, max_num_batched_tokens: int, max_model_len: int, refused: bool
):
    factory_cls = src_package().LimiteForCausalLM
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


def _engine_config(cache_dtype: str = "auto"):
    """The parts of a vLLM engine config that the factory reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        model_config=SimpleNamespace(max_model_len=9216),
    )


def test_factory_reads_the_engine_config(monkeypatch):
    """Inside the engine config context, the factory checks the engine settings."""
    import vllm.config

    factory_cls = src_package().LimiteForCausalLM
    engine_config = _engine_config()
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none", lambda: engine_config
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        factory_cls.from_configs(PINNED_CONFIG, NeuronConfig())


@pytest.mark.parametrize(
    "cache_dtype, refused", [("auto", False), ("bfloat16", False), ("fp8", True)]
)
def test_factory_refuses_fp8_kv_cache(cache_dtype: str, refused: bool):
    factory_cls = src_package().LimiteForCausalLM
    neuron_config = NeuronConfig(kv_segment_size_buckets=[4096])
    engine_config = _engine_config(cache_dtype)
    if refused:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            factory_cls._validate_engine_config(neuron_config, engine_config)
    else:
        factory_cls._validate_engine_config(neuron_config, engine_config)


# =============================================================================
# 4. TP sizes
# =============================================================================


@pytest.mark.parametrize("tp_size", [1, 2])
def test_tp_size_checks(monkeypatch, pinned_config_dir, tp_size: int):
    """TP 1 and TP 2 build the full-size model with the expected shard shapes."""
    _patch_tp_group(monkeypatch, tp_size)
    config = src_config(pinned_config_dir)
    with torch.device("meta"):
        model = src_module("model").LimiteForCausalLM(config)
    attn = model.model.layers[1].self_attn
    assert attn.num_heads_per_rank == 10 // tp_size
    assert attn.num_kv_heads_per_rank == 2 // tp_size
    assert tuple(attn.qkv_proj_weight.shape) == (1280, (10 + 4) * 128 // tp_size)
    assert tuple(attn.o_proj_weight.shape) == (10 * 128 // tp_size, 1280)
    assert tuple(attn.ve_gate.shape) == (2 // tp_size, 12)
    assert tuple(model.model.layers[0].mlp.gate_proj_weight.shape) == (
        1280,
        3328 // tp_size,
    )
    assert tuple(model.model.value_embeds_weight.shape) == (151680, 256 // tp_size)
    # A local layer has the 1024-token window and RoPE, a global layer none.
    assert (attn.window, attn.applies_rope) == (1024, True)
    global_attn = model.model.layers[3].self_attn
    assert (global_attn.window, global_attn.applies_rope) == (None, False)
    spec = model.get_kv_spec()
    assert len(spec.layers) == 48
    assert all(layer.num_kv_heads == 2 // tp_size for layer in spec.layers)
    assert all(layer.sliding_window_size is None for layer in spec.layers)


@pytest.mark.parametrize("tp_size", [3, 4, 8])
def test_tp_size_refused(monkeypatch, pinned_config_dir, tp_size: int):
    _patch_tp_group(monkeypatch, tp_size)
    config = src_config(pinned_config_dir)
    with torch.device("meta"), pytest.raises(ValueError, match="num_key_value_heads"):
        src_module("model").LimiteForCausalLM(config)


# =============================================================================
# 5. Checkpoint mapping coverage
# =============================================================================


def _expected_layout(config) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return ``{tensor name: (shape, dtype)}`` of the Limite checkpoint layout."""
    h, d, i = config.hidden_size, config.head_dim, config.intermediate_size
    q, kv = config.num_attention_heads * d, config.num_key_value_heads * d
    n, taps, inner = config.num_hidden_layers, config.mudd_taps, config.mudd_inter
    layout = {
        "model.embed_tokens.weight": ((config.vocab_size, h), "BF16"),
        "model.value_embeds.weight": (
            (config.vocab_size, config.ve_stored_heads * config.ve_dim),
            "BF16",
        ),
        "model.mudd.dense1": ((inner, h), "F32"),
        "model.mudd.dense2": ((n, taps, inner), "F32"),
        "model.mudd.bias": ((n, taps), "F32"),
        "model.mudd.dense2_mlp": ((n, taps, inner), "F32"),
        "model.mudd.bias_mlp": ((n, taps), "F32"),
    }
    for layer in range(n):
        a = f"model.layers.{layer}.self_attn"
        layout[f"{a}.q_proj.weight"] = ((q, h), "BF16")
        layout[f"{a}.k_proj.weight"] = ((kv, h), "BF16")
        layout[f"{a}.v_proj.weight"] = ((kv, h), "BF16")
        layout[f"{a}.o_proj.weight"] = ((h, q), "BF16")
        layout[f"{a}.qkv_scale"] = ((), "F32")
        layout[f"{a}.o_scale"] = ((), "F32")
        layout[f"{a}.xsa_alpha"] = ((config.num_attention_heads,), "F32")
        layout[f"{a}.attn_gate"] = (
            (config.num_attention_heads, config.attn_gate_channels),
            "F32",
        )
        if layer in set(config.ve_layers):
            layout[f"{a}.ve_gate"] = (
                (config.ve_stored_heads, config.ve_gate_channels),
                "F32",
            )
        m = f"model.layers.{layer}.mlp"
        layout[f"{m}.gate_proj.weight"] = ((i, h), "BF16")
        layout[f"{m}.up_proj.weight"] = ((i, h), "BF16")
        layout[f"{m}.down_proj.weight"] = ((h, i), "BF16")
        for name in (
            "resid_lambda_attn",
            "post_lambda_attn",
            "resid_lambda_mlp",
            "post_lambda_mlp",
        ):
            layout[f"model.layers.{layer}.{name}"] = ((), "F32")
    return layout


def test_checkpoint_mapping_coverage(pinned_config_dir):
    """Each tensor of the pinned checkpoint is mapped, with its shape and dtype."""
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    header = {
        name: (tuple(info.shape), info.dtype)
        for file_metadata in metadata.files_metadata.values()
        for name, info in file_metadata.tensors.items()
    }
    config = src_config(pinned_config_dir)
    expected = _expected_layout(config)
    assert len(header) == 743
    missing = sorted(set(expected) - set(header))
    extra = sorted(set(header) - set(expected))
    wrong = {
        k: (header[k], v) for k, v in expected.items() if k in header and header[k] != v
    }
    assert not missing, f"Keys are not in the checkpoint: {missing[:10]}"
    assert not extra, f"Checkpoint keys are not in the layout: {extra[:10]}"
    assert not wrong, f"Shape or dtype differs (found, expected): {wrong}"

    mapped: set[str] = set()
    for keys in src_module("model").limite_weight_mappings(config).values():
        mapped.update([keys] if isinstance(keys, str) else keys)
    assert mapped == set(header), (
        f"Unmapped checkpoint keys: {sorted(set(header) - mapped)[:10]}. "
        f"Mapped keys that do not exist: {sorted(mapped - set(header))[:10]}"
    )


# =============================================================================
# 6. Full-model load of the tiny checkpoint
# =============================================================================


def _load_and_compare(checkpoint: str):
    """Load the tiny model on this rank. Return [checked, mismatched] counts."""
    from vllm.distributed.parallel_state import get_tp_group

    model_module = src_module("model")
    config = src_config(checkpoint)
    with torch.device("meta"):
        model = model_module.LimiteForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)

    tp = get_tp_group()
    rank, ws = tp.rank_in_group, tp.world_size
    d = config.head_dim
    qs = config.num_attention_heads // ws * d
    kvs = config.num_key_value_heads // ws * d
    hpr = config.num_attention_heads // ws
    kvpr = config.num_key_value_heads // ws
    ims = config.intermediate_size // ws
    vocab = config.vocab_size // ws

    names = []
    for i in range(config.num_hidden_layers):
        a = f"model.layers.{i}.self_attn"
        names += [
            f"{a}.{n}"
            for n in (
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "o_proj.weight",
                "qkv_scale",
                "o_scale",
                "xsa_alpha",
                "attn_gate",
            )
        ]
        if i in set(config.ve_layers):
            names.append(f"{a}.ve_gate")
        m = f"model.layers.{i}.mlp"
        names += [f"{m}.{n}_proj.weight" for n in ("gate", "up", "down")]
        names += [
            f"model.layers.{i}.{n}"
            for n in (
                "resid_lambda_attn",
                "post_lambda_attn",
                "resid_lambda_mlp",
                "post_lambda_mlp",
            )
        ]
    names += ["model.embed_tokens.weight", "model.value_embeds.weight"]
    names += [
        f"model.mudd.{n}"
        for n in ("dense1", "dense2", "bias", "dense2_mlp", "bias_mlp")
    ]
    raw = read_checkpoint_tensors(checkpoint, names)

    def fold(scale, weight):
        return (scale.to(torch.float32).view(()) * weight).to(torch.bfloat16)

    expected = {}
    for i in range(config.num_hidden_layers):
        a = f"model.layers.{i}.self_attn"
        q = raw[f"{a}.q_proj.weight"][rank * qs : (rank + 1) * qs]
        k = raw[f"{a}.k_proj.weight"][rank * kvs : (rank + 1) * kvs]
        v = raw[f"{a}.v_proj.weight"][rank * kvs : (rank + 1) * kvs]
        qkv = torch.cat([q, k, v], dim=0).t().to(torch.bfloat16)
        expected[f"{a}.qkv_proj_weight"] = fold(raw[f"{a}.qkv_scale"], qkv)
        o = raw[f"{a}.o_proj.weight"][:, rank * qs : (rank + 1) * qs]
        expected[f"{a}.o_proj_weight"] = fold(
            raw[f"{a}.o_scale"], o.t().to(torch.bfloat16)
        )
        for name, rows in (("xsa_alpha", hpr), ("attn_gate", hpr)):
            expected[f"{a}.{name}"] = raw[f"{a}.{name}"][
                rank * rows : (rank + 1) * rows
            ].float()
        if i in set(config.ve_layers):
            expected[f"{a}.ve_gate"] = raw[f"{a}.ve_gate"][
                rank * kvpr : (rank + 1) * kvpr
            ].float()
        m = f"model.layers.{i}.mlp"
        for name in ("gate", "up"):
            expected[f"{m}.{name}_proj_weight"] = (
                raw[f"{m}.{name}_proj.weight"][rank * ims : (rank + 1) * ims]
                .t()
                .to(torch.bfloat16)
            )
        expected[f"{m}.down_proj_weight"] = (
            raw[f"{m}.down_proj.weight"][:, rank * ims : (rank + 1) * ims]
            .t()
            .to(torch.bfloat16)
        )
        p = f"model.layers.{i}"
        expected[f"{p}.residual_lambdas"] = torch.stack(
            [
                raw[f"{p}.{n}"].float().reshape(())
                for n in (
                    "resid_lambda_attn",
                    "post_lambda_attn",
                    "resid_lambda_mlp",
                    "post_lambda_mlp",
                )
            ]
        )
    embed = raw["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab]
    expected["model.embed_tokens.weight"] = embed.to(torch.bfloat16)
    expected["lm_head.weight"] = embed.to(torch.bfloat16)
    expected["model.value_embeds_weight"] = raw["model.value_embeds.weight"][
        :, rank * kvpr * config.ve_dim : (rank + 1) * kvpr * config.ve_dim
    ].to(torch.bfloat16)
    for name in ("dense1", "dense2", "bias", "dense2_mlp", "bias_mlp"):
        expected[f"model.mudd.{name}"] = raw[f"model.mudd.{name}"].float()

    params = dict(model.named_parameters())
    assert set(params) == set(expected), (
        f"Rank {rank}: parameters {sorted(set(params) ^ set(expected))[:5]} "
        f"differ from the expected set."
    )
    mismatched = [
        name
        for name, want in expected.items()
        if params[name].dtype != want.dtype
        or params[name].shape != want.shape
        or not torch.equal(params[name].detach().cpu(), want)
    ]
    assert not mismatched, f"Rank {rank}: parameters differ: {mismatched[:5]}"
    return torch.tensor([len(expected), len(mismatched)], dtype=torch.int64)


class _LoadCheck(torch.nn.Module):
    def __init__(self, result: torch.Tensor):
        super().__init__()
        self.result = result

    def forward(self, marker):
        return self.result


def _load_check(checkpoint: str) -> torch.nn.Module:
    return _LoadCheck(_load_and_compare(checkpoint))


@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load(tiny_checkpoint):
    """TP 2 ``load_weights`` folds the scales and shards each tensor exactly."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_load_check, tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch(torch.zeros(1))
    outputs = executor.collect(timeout=COLLECT_TIMEOUT_S)
    assert len(outputs) == TINY_TP
    for rank, result in enumerate(outputs):
        checked, mismatched = (int(v) for v in torch.as_tensor(result))
        # 8 parameters in each of the 4 layers, 2 ve_gate parameters, the
        # embedding, the LM head, the VE table and 5 MUDD parameters.
        assert checked == 4 * 8 + 2 + 3 + 5, f"Rank {rank} checked {checked}."
        assert mismatched == 0


# =============================================================================
# 7. KV cache write with padding slots
# =============================================================================


def test_kv_write_maps_padding_slots_to_the_null_block(monkeypatch, tmp_path):
    """Padding slots (-1) write the null block 0. Other blocks keep their data."""
    _patch_tp_group(monkeypatch, 2)
    config = src_config(write_pinned_config(str(tmp_path)))
    attn = src_module("model").LimiteAttention(config, layer_idx=1)
    num_blocks, block_size = 8, 32
    shape = (num_blocks, attn.num_kv_heads_per_rank, block_size, attn.head_dim)
    attn.k_cache = torch.full(shape, 7.0, dtype=torch.bfloat16)
    attn.v_cache = torch.full(shape, 7.0, dtype=torch.bfloat16)

    # Three real tokens in block 3, then two padding tokens, then a slot past
    # the end of the cache.
    slots = torch.tensor([96, 97, 98, -1, -1, num_blocks * block_size + 5])
    tokens = slots.shape[0]
    k = torch.randn(tokens, attn.num_kv_heads_per_rank, attn.head_dim).to(
        torch.bfloat16
    )
    v = torch.randn_like(k)
    attn._write_kv_cache(k, v, slots, block_size)

    for cache, new in ((attn.k_cache, k), (attn.v_cache, v)):
        torch.testing.assert_close(cache[3, :, 0:3], new[:3].transpose(0, 1))
        # The last block and the unwritten slots of block 3 keep their data.
        assert torch.all(cache[num_blocks - 1] == 7.0)
        assert torch.all(cache[3, :, 3:] == 7.0)
        assert torch.all(cache[1:3] == 7.0) and torch.all(cache[4:] == 7.0)
        # The padding tokens and the slot past the end went to the null block.
        assert not torch.all(cache[0, :, 0] == 7.0)
