# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""facebook/opt-125m registration, config, loading and CPU full-model tests.

The tests check these items:
  - The registration contract: the checkpoint architecture, the factory that
    ``src/`` exports, vLLM's text-generation model protocol, and the
    ``vllm.general_plugins`` entry point in ``src/plugin.py``.
  - The rejection of unsupported OPT variants and of unsupported engine
    settings (model dtype, model length, FP8 KV cache, split prefill without
    segmented prefill), and the legal TP sizes.
  - The OPTConfig values against the raw config.json.
  - The prefill KV write of a padding slot (``-1``).
  - The ``.bin`` checkpoint reader (``src/checkpoints.py``) and the PyTorch
    ReLU MLP path (``src/mlp.py``).
  - The TP 2 weight shards against slices of the raw ``torch.load`` tensors.
    This covers the fused Q/K/V bias, the row-parallel bias scale (1/TP), the
    tied lm_head and the learned position embedding.
  - The TP 1 and TP 2 full-model logits (prefill, then a series of decode
    steps) against the HF transformers OPTForCausalLM in float32 and bfloat16.
  - The pinned revision in both READMEs, and the integration test constants.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/opt/test/unit/ -v \
        --timeout=1800 > /tmp/test_output.txt 2>&1
"""

import ast
import copy
import functools
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor

from _local_src import SRC_PACKAGE_NAME, src_module, src_package
from opt_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    build_attn_metadata,
    get_opt_checkpoint,
    load_raw_state_dict,
    paged_layout,
    read_raw_config,
)

_FOLDER = Path(__file__).resolve().parents[2]

BLOCK_SIZE = 32
MAX_BLOCKS_PER_SEQ = 4
PREFILL_LEN = 64
# One decode step gives one row of logits, and the error of a single row
# against the float32 reference is a small, noisy sample. So the decode check
# stacks the rows of a series of bs1 decode steps, as the component tests do.
# The thresholds of assert_close_three_way do not change.
DECODE_STEPS = 16


# =============================================================================
# Registration and config
# =============================================================================


def test_opt_registration_contract(monkeypatch):
    """The architecture string, the exported factory and the plugin entry point.

    A contrib model is not in ``vllm_neuron.model.registry.get_models()``, so
    this checks what a user registers instead: the checkpoint names the
    architecture, ``src/`` exports the factory under that name, the factory
    satisfies vLLM's text-generation model protocol, and the entry point in
    ``src/plugin.py`` registers the installed package's factory under the same
    name. vLLM ships its own GPU ``OPTForCausalLM``, so the test also checks
    that a registration of the factory replaces vLLM's class.
    """
    import vllm
    from vllm import ModelRegistry
    from vllm.model_executor.models.interfaces_base import (
        is_pooling_model,
        is_text_generation_model,
        is_vllm_model,
    )

    raw = read_raw_config(get_opt_checkpoint())
    assert raw["architectures"] == [ARCHITECTURE]

    factory = getattr(src_package(), ARCHITECTURE)
    assert factory is src_module("factory").OPTForCausalLM
    assert factory.__module__ == f"{SRC_PACKAGE_NAME}.factory"

    assert is_vllm_model(factory)
    assert is_text_generation_model(factory)
    assert not is_pooling_model(factory)

    calls = []
    monkeypatch.setattr(
        vllm.ModelRegistry,
        "register_model",
        lambda arch, model_cls: calls.append((arch, model_cls)),
    )
    src_module("plugin").register()
    assert calls == [(ARCHITECTURE, "opt_neuron.factory:OPTForCausalLM")]
    monkeypatch.undo()

    ModelRegistry.register_model(ARCHITECTURE, factory)
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory


@pytest.mark.parametrize(
    "override",
    [
        {"do_layer_norm_before": False},
        {"word_embed_proj_dim": 512},
        {"activation_function": "gelu"},
        {"enable_bias": False},
        {"layer_norm_elementwise_affine": False},
        {"tie_word_embeddings": False},
    ],
    ids=["post_ln", "project_in_out", "gelu", "no_bias", "no_ln_affine", "untied"],
)
def test_opt_factory_rejects_unsupported_variant(override):
    """The factory raises a ValueError for an OPT variant that it cannot run."""
    factory = src_module("factory").OPTForCausalLM

    hf_config = dict(read_raw_config(get_opt_checkpoint()))
    hf_config.update(override)
    with pytest.raises(ValueError):
        factory._validate_config(hf_config, None)


def test_opt_config_matches_checkpoint():
    """OPTConfig gets each geometry value from config.json and runs in bf16."""
    OPTConfig = src_module("config").OPTConfig
    factory = src_module("factory").OPTForCausalLM
    validate_tp_size = src_module("model").validate_tp_size

    checkpoint = get_opt_checkpoint()
    raw = read_raw_config(checkpoint)
    factory._validate_config(raw, None)

    cfg = OPTConfig.from_configs(read_raw_config(checkpoint), NeuronConfig())
    for name in (
        "vocab_size",
        "hidden_size",
        "ffn_dim",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
        "word_embed_proj_dim",
    ):
        assert getattr(cfg, name) == raw[name], name
    assert cfg.head_dim == raw["hidden_size"] // raw["num_attention_heads"]
    assert cfg.num_key_value_heads == raw["num_attention_heads"]
    assert cfg.torch_dtype == torch.bfloat16
    assert cfg.tie_word_embeddings is True
    assert cfg.neuron_config is not None

    # TP 1 and 2 are legal for 12 heads and a vocab of 50272. TP 3 does not
    # divide the vocab, TP 4 gives an odd head count (3) for each rank, and TP 8
    # does not divide the 12 heads.
    for tp in (1, 2):
        validate_tp_size(cfg, tp)
    for tp in (3, 4, 8):
        with pytest.raises(ValueError):
            validate_tp_size(cfg, tp)


# =============================================================================
# Engine settings and the prefill KV write
# =============================================================================


def _fake_vllm_config(
    cache_dtype: str = "auto",
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    neuron_config: dict | None = None,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len, dtype=dtype),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        additional_config={"neuron_config": neuron_config or {}},
    )


@pytest.mark.parametrize(
    "settings, match",
    [
        ({}, None),
        # A smaller token budget turns segmented prefill on by default.
        ({"max_num_batched_tokens": 512}, None),
        ({"max_model_len": 4096, "max_num_batched_tokens": 4096}, "position table"),
        ({"dtype": "bfloat16"}, None),
        ({"dtype": torch.float16}, "bfloat16"),
        ({"cache_dtype": "fp8_e4m3"}, "kv_cache_dtype"),
        ({"cache_dtype": "fp8"}, "kv_cache_dtype"),
    ],
    ids=["tested", "segmented", "too_long", "bf16_str", "fp16", "fp8_e4m3", "fp8"],
)
def test_opt_engine_config_check(settings, match):
    """The factory checks the model dtype, length and KV cache dtype."""
    check = src_module("factory").check_engine_config
    vllm_config = _fake_vllm_config(**settings)
    with patch("vllm.config.get_current_vllm_config_or_none", return_value=vllm_config):
        if match is None:
            check(2048)
        else:
            with pytest.raises(ValueError, match=match):
                check(2048)


def test_opt_prefill_must_fit_one_step_without_segmented_prefill():
    """A prompt that can span prefill steps needs segmented prefill."""
    check = src_module("factory").check_prefill_fits_one_step
    check(2048, 2048, segmented_prefill=False)
    check(512, 2048, segmented_prefill=True)
    with pytest.raises(ValueError, match="segmented prefill"):
        check(512, 2048, segmented_prefill=False)


def test_opt_prefill_kv_write_sends_padding_slot_to_null_block():
    """A -1 slot writes to the null block (block 0), never to the last block."""
    model_mod = src_module("model")
    config = src_module("config").OPTConfig(
        hidden_size=128, num_attention_heads=2, num_hidden_layers=1, ffn_dim=256
    )
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0, device_group=None)
    with patch(f"{SRC_PACKAGE_NAME}.model.get_tp_group", return_value=tp_group):
        attn = model_mod.OPTAttention(config, layer_idx=0)
    block_size, num_blocks, nkh, hd = 4, 3, 2, 64
    attn.k_cache = torch.full((num_blocks, nkh, block_size, hd), 7.0)
    attn.v_cache = torch.full((num_blocks, nkh, block_size, hd), 7.0)
    k = torch.arange(nkh * 3 * hd, dtype=torch.float32).view(nkh, 3, hd)
    v = -k
    attn.write_kv_cache(k, v, torch.tensor([4, 5, -1]), block_size)

    # The last block keeps its values: a -1 slot did not wrap around to it.
    assert torch.all(attn.k_cache[num_blocks - 1] == 7.0)
    assert torch.all(attn.v_cache[num_blocks - 1] == 7.0)
    # Slots 4 and 5 are block 1, positions 0 and 1, for each head.
    torch.testing.assert_close(attn.k_cache[1, :, :2], k[:, :2])
    torch.testing.assert_close(attn.v_cache[1, :, :2], v[:, :2])
    assert torch.all(attn.k_cache[1, :, 2:] == 7.0)
    # The padding token went to block 0, position 0.
    torch.testing.assert_close(attn.k_cache[0, :, 0], k[:, 2])


# =============================================================================
# The .bin checkpoint reader and the ReLU MLP
# =============================================================================


def test_torch_bin_checkpoint_reader():
    """``TorchBinCheckpoint`` reads the ``.bin`` file of the checkpoint.

    The pinned checkpoint has no safetensors file, so the model selects this
    reader. A missing key raises in strict mode and is reported otherwise.
    """
    import vllm_neuron.utils.checkpoints as plugin_checkpoints

    ckpt_mod = src_module("checkpoints")
    model_mod = src_module("model")

    # The installed plugin has no .bin reader, which is why src/ has one.
    assert not hasattr(plugin_checkpoints, "TorchBinCheckpoint")

    checkpoint = get_opt_checkpoint()
    assert not ckpt_mod.has_safetensors_files(checkpoint, None)

    reader = model_mod.OPTForCausalLM._open_checkpoint(checkpoint, None)
    assert isinstance(reader, ckpt_mod.TorchBinCheckpoint)
    assert reader.get_num_files() == 1

    names = reader.get_tensor_names()
    prefix = model_mod.OPTForCausalLM._checkpoint_prefix(names)
    raw = load_raw_state_dict(checkpoint)
    assert {prefix + k for k in raw} <= names
    torch.testing.assert_close(
        reader.get_tensor(f"{prefix}embed_tokens.weight"),
        raw["embed_tokens.weight"],
        rtol=0,
        atol=0,
    )

    probe = nn.Module()
    probe.weight = nn.Parameter(torch.empty(raw["final_layer_norm.weight"].shape))
    result = reader.load_sharded(
        0,
        1,
        probe,
        {"weight": f"{prefix}final_layer_norm.weight"},
        torch.device("cpu"),
    )
    assert result.missing_keys == []
    # The tensor gets the dtype of the parameter (float32 here).
    torch.testing.assert_close(
        result.state_dict["weight"],
        raw["final_layer_norm.weight"].float(),
        rtol=0,
        atol=0,
    )

    with pytest.raises(RuntimeError):
        reader.load_sharded(0, 1, probe, {"weight": "no.such.key"}, torch.device("cpu"))
    result = reader.load_sharded(
        0, 1, probe, {"weight": "no.such.key"}, torch.device("cpu"), strict=False
    )
    assert result.missing_keys == ["weight"]


def test_relu_mlp_torch_path():
    """``src/mlp.py`` runs ReLU on the PyTorch path in CPU mode.

    The OPT MLP passes fc1 in the gate and the up slots with ``skip_gate=True``,
    so the result must be ``relu(x @ fc1 + b1) @ fc2 + b2``.
    """
    from nkilib.core.utils.common_types import ActFnType

    mlp_mod = src_module("mlp")

    torch.manual_seed(0)
    x = torch.randn(16, 128, dtype=torch.bfloat16)
    w1 = torch.randn(128, 256, dtype=torch.bfloat16) / 16
    b1 = torch.randn(1, 256, dtype=torch.bfloat16)
    w2 = torch.randn(256, 128, dtype=torch.bfloat16) / 16
    b2 = torch.randn(1, 128, dtype=torch.bfloat16)

    out = mlp_mod.mlp(
        x,
        w1,
        w1,
        w2,
        skip_gate=True,
        act_fn=ActFnType.ReLU,
        gate_b=b1,
        up_b=b1,
        down_b=b2,
    )
    expected = torch.relu(x @ w1 + b1) @ w2 + b2
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    assert mlp_mod._get_activation_fn(ActFnType.ReLU) is torch.nn.functional.relu
    with pytest.raises(ValueError):
        mlp_mod._get_activation_fn(ActFnType.SquaredReLU)
    # The PyTorch fallback of the installed plugin has no ReLU branch, which is
    # why src/mlp.py has one.
    from vllm_neuron.functional.mlp import _get_activation_fn

    with pytest.raises(ValueError):
        _get_activation_fn(ActFnType.ReLU)


# =============================================================================
# Weight loading at TP 2
# =============================================================================


class _ShardProbe(nn.Module):
    """Return integrity counters and sample shards of a loaded model."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, _unused: torch.Tensor):
        m = self.model
        params = list(m.parameters())
        counters = torch.tensor(
            [
                len(params),
                sum(int(p.is_meta) for p in params),
                sum(int(not torch.isfinite(p.float()).all()) for p in params),
                sum(int(p.dtype != torch.bfloat16) for p in params),
            ],
            dtype=torch.int64,
        )
        attn0 = m.model.layers[0].self_attn
        mlp11 = m.model.layers[-1].mlp
        return (
            counters,
            attn0.qkv_proj_weight,
            attn0.qkv_proj_bias,
            attn0.o_proj_weight,
            attn0.o_proj_bias,
            mlp11.fc1_weight,
            mlp11.fc1_bias,
            mlp11.fc2_weight,
            mlp11.fc2_bias,
            m.model.embed_positions_weight,
            m.model.embed_tokens.weight[::64],
            m.lm_head.weight[::64],
            m.model.layers[5].self_attn_layer_norm.bias,
            m.model.final_layer_norm.weight,
        )


def _load_opt(checkpoint: str, device: str) -> nn.Module:
    """Build the OPT model and load the rank shards from the checkpoint."""
    OPTForCausalLM = src_module("model").OPTForCausalLM

    model = OPTForCausalLM.from_configs(
        read_raw_config(checkpoint), NeuronConfig(on_device_sampling_config=None)
    )
    model.load_weights(checkpoint, torch.device(device), None)
    return model


def _load_shard_probe(checkpoint: str, device: str) -> nn.Module:
    return _ShardProbe(_load_opt(checkpoint, device))


def _expected_shards(raw: dict, rank: int, tp: int) -> list[torch.Tensor]:
    """Slice the raw tensors the same way as a correct TP loader."""
    hidden = raw["embed_tokens.weight"].shape[1]
    qs = hidden // tp
    vocab_shard = raw["embed_tokens.weight"].shape[0] // tp
    ffn_shard = raw["layers.11.fc1.weight"].shape[0] // tp
    a = "layers.0.self_attn."

    def rows(t, size):
        return t[rank * size : (rank + 1) * size]

    qkv_w = torch.cat(
        [rows(raw[f"{a}{p}_proj.weight"], qs).t() for p in ("q", "k", "v")], dim=1
    )
    qkv_b = torch.cat([rows(raw[f"{a}{p}_proj.bias"], qs) for p in ("q", "k", "v")])
    return [
        qkv_w,
        qkv_b,
        raw[f"{a}out_proj.weight"][:, rank * qs : (rank + 1) * qs].t(),
        raw[f"{a}out_proj.bias"].float() / tp,
        rows(raw["layers.11.fc1.weight"], ffn_shard).t(),
        rows(raw["layers.11.fc1.bias"], ffn_shard),
        raw["layers.11.fc2.weight"][:, rank * ffn_shard : (rank + 1) * ffn_shard].t(),
        raw["layers.11.fc2.bias"].float() / tp,
        raw["embed_positions.weight"],
        rows(raw["embed_tokens.weight"], vocab_shard)[::64],
        rows(raw["embed_tokens.weight"], vocab_shard)[::64],
        raw["layers.5.self_attn_layer_norm.bias"],
        raw["final_layer_norm.weight"],
    ]


@pytest.mark.parametrize("world_size", [2])
def test_opt_weight_loading_tp2(world_size: int):
    """Each TP rank holds the correct shard of each checkpoint tensor."""
    torch.manual_seed(42)
    checkpoint = get_opt_checkpoint()
    raw = load_raw_state_dict(checkpoint)

    # This group runs in CPU mode. The loader output does not depend on the
    # device, so the probe loads to host memory.
    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(_load_shard_probe, checkpoint, "cpu"),
        device="cpu",
    )
    executor.dispatch(torch.zeros(1))
    outputs = executor.collect(timeout=1800)

    names = [
        "qkv_proj_weight",
        "qkv_proj_bias",
        "o_proj_weight",
        "o_proj_bias",
        "fc1_weight",
        "fc1_bias",
        "fc2_weight",
        "fc2_bias",
        "embed_positions",
        "embed_tokens",
        "lm_head",
        "self_attn_layer_norm.bias",
        "final_layer_norm.weight",
    ]
    for rank, out in enumerate(outputs):
        counters = out[0].tolist()
        assert counters[0] > 0
        assert counters[1] == 0, f"rank {rank}: {counters[1]} parameters on meta"
        assert counters[2] == 0, f"rank {rank}: {counters[2]} non-finite parameters"
        assert counters[3] == 0, f"rank {rank}: {counters[3]} non-bf16 parameters"

        expected = _expected_shards(raw, rank, world_size)
        assert len(expected) == len(out) - 1
        for name, actual, exp in zip(names, out[1:], expected):
            exp = exp.to(torch.bfloat16).float()
            assert actual.shape == exp.shape, (
                f"rank {rank} {name}: shape {tuple(actual.shape)} != {tuple(exp.shape)}"
            )
            # The loader divides a row-parallel bias in float32 and then casts
            # to bfloat16, the same as the expected value. Thus require equality.
            torch.testing.assert_close(
                actual.float(), exp, rtol=0, atol=0, msg=f"rank {rank} {name}"
            )


# =============================================================================
# Full model at TP 1 and TP 2 against HF transformers
# =============================================================================


class _FullModelRunner(nn.Module):
    """Call OPTForCausalLM with positional arguments from MPExecutor."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, positions, attn_metadata, sampling_positions):
        return self.model(input_ids, positions, None, attn_metadata, sampling_positions)


def _load_full_model(
    checkpoint: str, device: str, num_blocks: int, block_size: int
) -> nn.Module:
    model = _load_opt(checkpoint, device)
    caches = {}
    for layer in model.get_kv_spec().layers:
        shape = (num_blocks, layer.num_kv_heads, block_size, layer.head_size)
        caches[layer.name] = [
            torch.zeros(shape, dtype=layer.dtype, device=device),
            torch.zeros(shape, dtype=layer.dtype, device=device),
        ]
    model.bind_kv_cache(caches)
    return _FullModelRunner(model)


def _hf_reference_logits(checkpoint: str, input_ids: torch.Tensor):
    """Return the HF logits in float32 and bfloat16 for ``input_ids`` [T]."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    with torch.no_grad():
        fp32 = model(input_ids.unsqueeze(0)).logits[0]
        bf16 = model_bf16(input_ids.unsqueeze(0)).logits[0].float()
    return fp32, bf16


@pytest.mark.parametrize("world_size", [1, 2])
def test_opt_full_model_logits(world_size: int):
    """Prefill and a series of decode steps match the HF reference.

    Each decode step reads the KV cache that the prefill and the earlier
    decode steps wrote.
    """
    torch.manual_seed(42)
    checkpoint = get_opt_checkpoint()
    raw_cfg = read_raw_config(checkpoint)
    num_layers = raw_cfg["num_hidden_layers"]

    # Token 2 is the OPT BOS token. Random ids keep the input free of a
    # tokenizer dependency.
    total = PREFILL_LEN + DECODE_STEPS
    ids = torch.randint(4, 50000, (total,), dtype=torch.int64)
    ids[0] = raw_cfg.get("bos_token_id", 2)
    ref_fp32, ref_bf16 = _hf_reference_logits(checkpoint, ids)

    block_table, slot_mapping = paged_layout(total, BLOCK_SIZE, MAX_BLOCKS_PER_SEQ)
    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(
            _load_full_model, checkpoint, "cpu", MAX_BLOCKS_PER_SEQ + 1, BLOCK_SIZE
        ),
        device="cpu",
    )

    prefill_meta = build_attn_metadata(
        num_layers,
        max_query_len=PREFILL_LEN,
        slot_mapping=slot_mapping[:PREFILL_LEN],
        block_size=BLOCK_SIZE,
        block_table=block_table,
    )
    executor.dispatch(
        ids[:PREFILL_LEN],
        torch.arange(PREFILL_LEN, dtype=torch.int64),
        prefill_meta,
        torch.arange(PREFILL_LEN, dtype=torch.int64),
    )
    prefill_out = executor.collect(timeout=1800)

    # The lm_head gathers the full vocab, so each rank returns the same logits.
    for out in prefill_out[1:]:
        torch.testing.assert_close(out, prefill_out[0], rtol=0, atol=0)
    vocab = raw_cfg["vocab_size"]
    assert prefill_out[0].shape == (PREFILL_LEN, vocab)

    decode_rows = []
    for pos in range(PREFILL_LEN, total):
        decode_meta = build_attn_metadata(
            num_layers,
            max_query_len=1,
            slot_mapping=slot_mapping[pos : pos + 1],
            block_size=BLOCK_SIZE,
            block_table=block_table,
        )
        executor.dispatch(
            ids[pos : pos + 1],
            torch.tensor([pos], dtype=torch.int64),
            decode_meta,
            torch.tensor([0], dtype=torch.int64),
        )
        decode_out = executor.collect(timeout=1800)
        for out in decode_out[1:]:
            torch.testing.assert_close(out, decode_out[0], rtol=0, atol=0)
        assert decode_out[0].shape == (1, vocab)
        decode_rows.append(decode_out[0])
    decode = torch.cat(decode_rows, dim=0)

    assert_close_three_way(
        baseline=ref_fp32[:PREFILL_LEN],
        expected=ref_bf16[:PREFILL_LEN],
        actual=prefill_out[0].float(),
        name=f"{MODEL_ID}/cpu/tp{world_size}/prefill_logits",
    )
    assert_close_three_way(
        baseline=ref_fp32[PREFILL_LEN:],
        expected=ref_bf16[PREFILL_LEN:],
        actual=decode.float(),
        name=f"{MODEL_ID}/cpu/tp{world_size}/decode_logits",
    )


# =============================================================================
# README and integration test constants
# =============================================================================


def test_opt_readmes_pin_the_tested_revision():
    """Both READMEs give the Hub id and the 40-character revision of the tests."""
    assert re.fullmatch(r"[0-9a-f]{40}", HF_REVISION)
    for readme in (_FOLDER / "README.md", _FOLDER / "src" / "README.md"):
        text = readme.read_text()
        assert MODEL_ID in text, readme
        revisions = set(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert revisions == {HF_REVISION}, f"{readme}: {revisions}"


def _integration_constant(name: str):
    """Read a literal constant of the integration test without importing it."""
    tree = ast.parse((_FOLDER / "test" / "integration" / "test_model.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_opt_integration_test_constants():
    """The integration prompts are 25 and 12 tokens, as the READMEs say.

    The token counts include the BOS token that the OPT tokenizer prepends.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(get_opt_checkpoint())
    prompts = _integration_constant("PROMPTS")
    counts = [len(tokenizer(p)["input_ids"]) for p in prompts]
    assert counts == [25, 12]
    assert _integration_constant("OUTPUT_LENGTH") == 16
    assert _integration_constant("MAX_MODEL_LEN") == 2048
    assert _integration_constant("LOGICAL_NC_CONFIG") == 1
    tol_map = _integration_constant("TOL_MAP")
    assert set(tol_map) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in tol_map.values())
