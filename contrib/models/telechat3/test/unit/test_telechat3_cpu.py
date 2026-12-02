# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""TeleChat3 CPU tests: registration, config, RoPE and components.

These tests run in CPU mode (``VLLM_NEURON_CPU_MODE=1``) and need no Neuron
device, no weights and no remote code of the checkpoint.

Coverage:
  - The registration contract: the checkpoint's architecture string, the
    factory that ``src/`` exports, vLLM's model protocol, the plugin entry
    point in ``pyproject.toml``, and the replacement of vLLM's own mapping of
    the architecture (to its Llama class) by the Neuron factory.
  - The config parse from the raw dictionary, the ``config.json`` path, a
    transformers ``PretrainedConfig`` and the YaRN form that vLLM passes to
    the model, and the rejected options.
  - RoPE: the cos/sin tables against a transcription of the checkpoint's
    ``telechat3-yarn`` rule and against the transformers Llama YaRN RoPE of
    the reference config, at positions up to 32767 (a CPU table check only;
    the device test reaches 27 positions).
  - Decoder layer: a tiny randomly initialized TeleChat3 decoder layer at
    TP 2 (6 query heads and 1 KV head per rank, as the real model has at
    TP 8; prefill, then decode steps through the KV cache) agrees with the HF
    ``LlamaDecoderLayer`` with the TeleChat3 YaRN RoPE (FP32 and BF16
    references), once with the PyTorch functionals and once with the NKI
    kernels in the CPU simulator.
  - The prefill KV write sends pad slots (-1) to the null block.
  - The factory's engine checks: a chunked prefill without segmented
    prefill, and a TP degree that does not split the heads, are refused.
  - The integration test's constants and the token counts of its prompts.

The tests that read the checkpoint metadata download ``config.json``, the
weight index and the tokenizer files of the pinned revision (about 2.5 MB)
unless ``TELECHAT3_CHECKPOINT_PATH`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/telechat3/test/unit/test_telechat3_cpu.py -v
"""

import copy
import functools
import math
import os
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from telechat3_test_utils import (
    ARCHITECTURE,
    HEAD_DIM,
    HF_REVISION,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LAYER_IDX,
    MAX_POSITIONS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    ORIGINAL_MAX_POSITIONS,
    VOCAB_SIZE,
    integration_test_module,
    llama_reference_config,
    load_tiny_decoder_layer,
    metadata_path,
    read_raw_config,
    reference_rope_parameters,
    remote_yarn_cos_sin,
    sentencepiece_processor,
)

_FOLDER = Path(__file__).resolve().parents[2]
# 0.07 * ln(32768 / 8192) + 1
_ATTENTION_FACTOR = 0.07 * math.log(4.0) + 1.0


# =============================================================================
# Registration and vLLM model resolution
# =============================================================================


def test_registration_contract(monkeypatch):
    """The checkpoint's architecture must resolve to this folder's factory.

    A contrib model is not in the plugin's registry. The user registers the
    factory under the checkpoint's architecture string, either from a script
    or through the ``vllm.general_plugins`` entry point in ``src/plugin.py``.
    """
    from vllm.model_executor.models.interfaces_base import (
        is_text_generation_model,
        is_vllm_model,
    )

    assert read_raw_config(metadata_path())["architectures"] == [ARCHITECTURE]

    factory_cls = getattr(src_package(), ARCHITECTURE)
    assert factory_cls is src_module("factory").TeleChat3ForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    # The entry point registers the installed package name for the same
    # architecture string, with the lazy "module:Class" form.
    calls = []

    class _FakeRegistry:
        @staticmethod
        def register_model(arch, target):
            calls.append((arch, target))

    import vllm

    monkeypatch.setattr(vllm, "ModelRegistry", _FakeRegistry)
    plugin = src_module("plugin")
    plugin.register()
    plugin.register()
    target = "telechat3_neuron.factory:TeleChat3ForCausalLM"
    assert calls == [(ARCHITECTURE, target)] * 2
    assert plugin.ARCHITECTURE == ARCHITECTURE

    # pyproject.toml maps the telechat3_neuron package to src/ and names the
    # entry point after it.
    with open(_FOLDER / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    entry_points = project["project"]["entry-points"]["vllm.general_plugins"]
    assert entry_points == {"telechat3_neuron": "telechat3_neuron.plugin:register"}
    assert project["tool"]["setuptools"]["package-dir"] == {"telechat3_neuron": "src"}
    assert project["project"]["name"] == "vllm-neuron-contrib-telechat3"


def test_registration_replaces_vllm_llama_mapping():
    """vLLM maps the architecture to its Llama class until the factory is registered.

    The README states that the install replaces vLLM's class. This test
    checks both halves: vLLM's own entry, and the factory after the
    registration.
    """
    from vllm import ModelRegistry

    original = ModelRegistry.models[ARCHITECTURE]
    assert (original.module_name, original.class_name) == (
        "vllm.model_executor.models.llama",
        "LlamaForCausalLM",
    )
    factory_cls = getattr(src_package(), ARCHITECTURE)
    try:
        ModelRegistry.register_model(ARCHITECTURE, factory_cls)
        assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is factory_cls
    finally:
        ModelRegistry.models[ARCHITECTURE] = original


# =============================================================================
# Config
# =============================================================================


def _check_config(config) -> None:
    assert config.vocab_size == VOCAB_SIZE
    assert config.hidden_size == HIDDEN_SIZE
    assert config.intermediate_size == INTERMEDIATE_SIZE
    assert config.num_hidden_layers == NUM_LAYERS
    assert config.num_attention_heads == NUM_Q_HEADS
    assert config.num_key_value_heads == NUM_KV_HEADS
    assert config.head_dim == HEAD_DIM
    assert config.max_position_embeddings == MAX_POSITIONS
    assert config.rms_norm_eps == 1e-5
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16
    rope = config.rope_parameters
    assert rope == {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 4.0,
        "original_max_position_embeddings": ORIGINAL_MAX_POSITIONS,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "attention_factor": pytest.approx(_ATTENTION_FACTOR, abs=1e-12),
    }


def _vllm_form(raw: dict) -> dict:
    """The config dictionary in the form that vLLM passes to the model.

    vLLM's ``patch_legacy_rope_type`` rewrites ``telechat3-yarn`` to ``yarn``
    with a precomputed attention factor, and transformers moves ``rope_theta``
    into ``rope_parameters``.
    """
    from vllm.transformers_utils.config import patch_legacy_rope_type

    rope = copy.deepcopy(raw["rope_scaling"])
    patch_legacy_rope_type(rope)
    assert rope["rope_type"] == "yarn" and "type" not in rope
    rope["rope_theta"] = raw["rope_theta"]
    out = {k: v for k, v in raw.items() if k not in ("rope_scaling", "rope_theta")}
    out["rope_parameters"] = rope
    return out


def test_config_from_checkpoint_forms():
    """Each form of the checkpoint config gives the same 36B config."""
    from transformers import PretrainedConfig

    config_cls = src_module("config").TeleChat3Config
    checkpoint = metadata_path()
    raw = read_raw_config(checkpoint)
    assert raw["rope_scaling"]["rope_type"] == "telechat3-yarn"
    assert raw["max_position_embeddings"] == MAX_POSITIONS
    sources = {
        "dict": raw,
        "path": os.path.join(checkpoint, "config.json"),
        "pretrained_config": PretrainedConfig(**copy.deepcopy(raw)),
        "vllm": _vllm_form(raw),
    }
    for name, source in sources.items():
        config = config_cls.from_configs(source, None)
        _check_config(config)
        assert config.rope_parameters == pytest.approx(
            reference_rope_parameters(raw)
        ), name


def test_attention_factor_is_the_telechat3_rule():
    """The attention factor is 0.07 * ln(4) + 1, not the 0.1 of standard YaRN."""
    rope = src_module("config").telechat3_rope_parameters(
        read_raw_config(metadata_path())
    )
    assert rope["attention_factor"] == pytest.approx(1.0970406, abs=1e-7)
    assert rope["attention_factor"] != pytest.approx(0.1 * math.log(4.0) + 1.0)


_BAD_OVERRIDES = [
    ({"attention_bias": True}, "attention_bias"),
    ({"mlp_bias": True}, "mlp_bias"),
    ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"pretraining_tp": 2}, "pretraining_tp"),
    ({"rope_scaling": None}, "rope_type"),
    ({"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, "rope_type"),
    ({"torch_dtype": "float16"}, "dtype"),
    ({"num_key_value_heads": 7}, "num_key_value_heads"),
    ({"head_dim": 64}, "head_dim"),
    ({"max_position_embeddings": 65536}, "factor"),
    ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
]


@pytest.mark.parametrize(
    "override, message", _BAD_OVERRIDES, ids=[m for _, m in _BAD_OVERRIDES]
)
def test_config_rejects_unsupported(override, message):
    """The config stops at construction for an option the model does not implement."""
    raw = read_raw_config(metadata_path())
    raw.update(override)
    with pytest.raises(ValueError, match=message):
        src_module("config").TeleChat3Config.from_configs(raw, None)


# =============================================================================
# RoPE
# =============================================================================


def test_rope_matches_remote_rule_and_hf():
    """The cos/sin tables equal the remote telechat3-yarn rule and the HF YaRN RoPE.

    The transformers Llama RoPE of the reference config is what the golden
    reference of the integration test uses. Both are checked against a
    transcription of the checkpoint's own rule.
    """
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    raw = read_raw_config(metadata_path())
    config = src_module("config").TeleChat3Config.from_configs(raw, None)
    ours = src_module("model").TeleChat3RotaryEmbedding(config)
    hf = LlamaRotaryEmbedding(config=llama_reference_config(raw))
    assert hf.attention_scaling == pytest.approx(_ATTENTION_FACTOR)

    # Positions up to 32767, past the 8192 original positions and the
    # 2048-token model length of the integration test. A CPU table check.
    positions = torch.tensor(
        [0, 1, 2, 3, 26] + list(range(64, MAX_POSITIONS, 997)) + [8191, 8192, 32767],
        dtype=torch.int64,
    )
    cos, sin = ours(positions, torch.device("cpu"), torch.float32)
    remote_cos, remote_sin = remote_yarn_cos_sin(raw, positions)
    x = torch.zeros(1, positions.shape[0], HEAD_DIM, dtype=torch.float32)
    hf_cos, hf_sin = hf(x, positions[None])
    assert cos.shape == (positions.shape[0], HEAD_DIM)
    for name, (c, s) in {
        "remote": (remote_cos, remote_sin),
        "hf": (hf_cos[0], hf_sin[0]),
    }.items():
        torch.testing.assert_close(cos, c, atol=1e-5, rtol=1e-5, msg=name)
        torch.testing.assert_close(sin, s, atol=1e-5, rtol=1e-5, msg=name)
    # The tables carry the attention factor: cos^2 + sin^2 = factor^2.
    torch.testing.assert_close(
        cos**2 + sin**2,
        torch.full_like(cos, _ATTENTION_FACTOR**2),
        atol=1e-5,
        rtol=1e-5,
    )


def test_rope_rejects_other_types():
    config_cls = src_module("config").TeleChat3Config
    rotary_cls = src_module("model").TeleChat3RotaryEmbedding
    config = config_cls(rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    with pytest.raises(NotImplementedError, match="default"):
        rotary_cls(config)
    config = config_cls(
        rope_parameters={"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}
    )
    with pytest.raises(ValueError, match="attention_factor"):
        rotary_cls(config)


# =============================================================================
# Tiny decoder layer against HF (TP 2, prefill and decode)
# =============================================================================

# Tiny geometry with the per-rank head layout of the real model at TP 8:
# at TP 2, each rank has 6 query heads and 1 KV head of head_dim 128.
_TINY = dict(
    vocab_size=1024,
    hidden_size=12 * 128,
    intermediate_size=1024,
    num_hidden_layers=1,
    num_attention_heads=12,
    num_key_value_heads=2,
    head_dim=128,
)
PREFILL_LEN = 64
# The BC gate needs enough error values; 64 decode steps give 64 x 1536.
DECODE_STEPS = 64
# Number of decode steps in each input of the three-way gate.
DECODE_INPUT_STEPS = 4
BLOCK_SIZE = 32
# 4 blocks hold the 64 prefill tokens and the 64 decode tokens.
NUM_BLOCKS = 4
assert NUM_BLOCKS * BLOCK_SIZE >= PREFILL_LEN + DECODE_STEPS


def _tiny_config_dict() -> dict:
    raw = read_raw_config(metadata_path())
    raw.update(_TINY)
    return raw


def _hf_layer_outputs(hf_config, hf_layer, hidden: torch.Tensor) -> torch.Tensor:
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    tokens = hidden.shape[0]
    positions = torch.arange(tokens, dtype=torch.int64)[None]
    x = hidden[None]
    cos, sin = LlamaRotaryEmbedding(hf_config)(x, positions)
    mask = torch.triu(
        torch.full((tokens, tokens), torch.finfo(x.dtype).min, dtype=x.dtype),
        diagonal=1,
    )[None, None]
    with torch.no_grad():
        out = hf_layer(
            x,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=(cos, sin),
        )
    if isinstance(out, tuple):
        out = out[0]
    return out[0]


@pytest.mark.parametrize("world_size", [2])
@pytest.mark.parametrize("kernels", ["torch", "nki_simulator"])
def test_tiny_decoder_layer_matches_hf(kernels: str, world_size: int):
    """Prefill and decode of a tiny TeleChat3 decoder layer agree with HF.

    ``torch`` runs the PyTorch implementations of the functionals, and
    ``nki_simulator`` runs the NKI kernels (QKV projection with RoPE, flash
    attention, output projection, MLP and the fused decode attention kernel)
    in the CPU simulator, with the per-rank head layout of the real model.
    The YaRN tables, with the attention factor, go into the kernels.
    """
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    from vllm_neuron.accuracy.testing import assert_close_three_way
    from vllm_neuron.utils.executor import MPExecutor

    torch.manual_seed(42)
    config_dict = _tiny_config_dict()
    hf_config = llama_reference_config(config_dict)
    hf_config._attn_implementation = "eager"
    hf_fp32 = LlamaDecoderLayer(hf_config, LAYER_IDX).eval()
    with torch.no_grad():
        # Give the norms a weight other than 1, so a norm in the wrong place
        # fails. Larger Q/K weights make the scores position sensitive, so a
        # RoPE or attention-factor error is visible.
        for name, param in hf_fp32.named_parameters():
            if name.endswith("layernorm.weight"):
                param.copy_(1.0 + 0.2 * torch.randn_like(param))
            elif name.endswith(("q_proj.weight", "k_proj.weight")):
                param.mul_(4.0)
    hf_bf16 = copy.deepcopy(hf_fp32).to(torch.bfloat16)
    hf_state = {k: v.detach().clone() for k, v in hf_bf16.state_dict().items()}

    total = PREFILL_LEN + DECODE_STEPS
    hidden = torch.randn(total, _TINY["hidden_size"], dtype=torch.bfloat16)
    ref_fp32 = _hf_layer_outputs(hf_config, hf_fp32, hidden.float())
    ref_bf16 = _hf_layer_outputs(hf_config, hf_bf16, hidden)

    config = src_module("config").TeleChat3Config.from_configs(config_dict, None)
    rotary = src_module("model").TeleChat3RotaryEmbedding(config)
    layer_name = f"layers.{LAYER_IDX}.self_attn"
    block_table = torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(0)

    def metadata(query_len: int, slots: torch.Tensor) -> dict:
        return {
            layer_name: {
                "max_query_len": query_len,
                "decode_token_threshold": 1,
                "slot_mapping": slots,
                "block_size": BLOCK_SIZE,
                "block_table_tensor": block_table,
                "max_blocks_per_seq": NUM_BLOCKS,
                "cached_seq_len": None,
                "kv_segment_size": None,
            }
        }

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(
            load_tiny_decoder_layer,
            config_dict,
            hf_state,
            NUM_BLOCKS,
            BLOCK_SIZE,
            "cpu",
            kernels == "nki_simulator",
        ),
        device="cpu",
    )

    positions = torch.arange(PREFILL_LEN, dtype=torch.int64)
    cos, sin = rotary(positions, torch.device("cpu"), torch.bfloat16)
    executor.dispatch(
        hidden[:PREFILL_LEN],
        positions,
        (cos, sin),
        metadata(PREFILL_LEN, torch.arange(PREFILL_LEN, dtype=torch.int64)),
    )
    prefill_out = torch.cat(executor.collect(timeout=600), dim=0)
    assert_close_three_way(
        baseline=ref_fp32[:PREFILL_LEN],
        expected=ref_bf16[:PREFILL_LEN],
        actual=prefill_out.reshape(PREFILL_LEN, -1),
        name=f"tiny_decoder_layer/{kernels}/prefill{PREFILL_LEN}/tp{world_size}",
    )

    decode_rows = []
    for step in range(DECODE_STEPS):
        pos = PREFILL_LEN + step
        positions = torch.tensor([pos], dtype=torch.int64)
        cos, sin = rotary(positions, torch.device("cpu"), torch.bfloat16)
        executor.dispatch(
            hidden[pos : pos + 1], positions, (cos, sin), metadata(1, positions.clone())
        )
        outputs = executor.collect(timeout=600)
        # Decode ends with an all-reduce, so each rank holds the full row.
        for rank_out in outputs[1:]:
            torch.testing.assert_close(rank_out, outputs[0])
        decode_rows.append(outputs[0].reshape(1, -1))
    # Give each group of 4 steps to the gate as one input. The L-inf and L2
    # guards then apply to each group. The BC gate uses the errors of all the
    # groups.
    chunk = DECODE_INPUT_STEPS
    actual = torch.cat(decode_rows, dim=0)
    assert_close_three_way(
        baseline=list(ref_fp32[PREFILL_LEN:].split(chunk)),
        expected=list(ref_bf16[PREFILL_LEN:].split(chunk)),
        actual=list(actual.split(chunk)),
        name=f"tiny_decoder_layer/{kernels}/decode{DECODE_STEPS}/tp{world_size}",
    )


# =============================================================================
# Prefill KV write: pad slots
# =============================================================================


def test_prefill_kv_write_sends_pad_slots_to_the_null_block():
    """A slot of -1 (and an out-of-range slot) writes into block 0, the null block.

    ``slot_mapping // block_size`` would give block -1 for a pad slot, which
    on CPU overwrites the last block and on Neuron is an out-of-bounds access.
    """
    attention_cls = src_module("model").TeleChat3Attention
    num_blocks, block_size, kv_heads, head_dim = 4, 8, 1, 16
    shape = (num_blocks, kv_heads, block_size, head_dim)
    fake = SimpleNamespace(
        k_cache=torch.full(shape, 7.0, dtype=torch.bfloat16),
        v_cache=torch.full(shape, 7.0, dtype=torch.bfloat16),
        head_dim=head_dim,
        num_key_value_heads_per_rank=kv_heads,
        fp8_packed=False,
        k_scale=None,
        v_scale=None,
    )
    # Two real tokens in block 2 (slots 16 and 17), two pad slots and one
    # slot past the cache.
    slots = torch.tensor([16, 17, -1, -1, num_blocks * block_size + 3])
    k = torch.arange(5 * head_dim, dtype=torch.bfloat16).reshape(kv_heads, 5, head_dim)
    v = -k
    attention_cls._write_paged_kv_cache(fake, k, v, slots, block_size)

    torch.testing.assert_close(fake.k_cache[2, 0, :2], k[0, :2])
    torch.testing.assert_close(fake.v_cache[2, 0, :2], v[0, :2])
    # The last block and block 1 are untouched.
    for cache in (fake.k_cache, fake.v_cache):
        assert torch.all(cache[num_blocks - 1] == 7.0)
        assert torch.all(cache[1] == 7.0)
        assert torch.all(cache[2, 0, 2:] == 7.0)
    # The three invalid slots landed in the null block.
    assert not torch.all(fake.k_cache[0] == 7.0)


# =============================================================================
# Factory engine checks
# =============================================================================


def test_factory_refuses_chunked_prefill_without_segments():
    """A prompt that would prefill in several steps needs segmented prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_package().TeleChat3ForCausalLM
    # One prefill step covers the whole model length: accepted.
    factory._validate_prefill_config(None, 2048, 2048)
    factory._validate_prefill_config(NeuronConfig(), 2048, 2048)
    # Several prefill steps without segmented prefill: refused.
    with pytest.raises(ValueError, match="segmented prefill"):
        factory._validate_prefill_config(None, 1024, 2048)
    with pytest.raises(ValueError, match="segmented prefill"):
        factory._validate_prefill_config(NeuronConfig(), 1024, 2048)
    # Several prefill steps with segmented prefill: accepted.
    segmented = NeuronConfig()
    segmented.kv_segment_size_buckets = [1024]
    factory._validate_prefill_config(segmented, 1024, 2048)


@pytest.mark.parametrize(
    "tp, ok",
    [(1, True), (2, True), (4, True), (8, True), (16, True), (3, False)]
    + [(6, False), (32, False)],
)
def test_factory_checks_the_tp_head_split(tp: int, ok: bool):
    """TP must divide the 48 query heads and divide or be a multiple of the 8 KV heads."""
    factory = src_package().TeleChat3ForCausalLM
    if ok:
        factory._validate_tensor_parallel_size(NUM_Q_HEADS, NUM_KV_HEADS, tp)
    else:
        with pytest.raises(ValueError, match="cannot split"):
            factory._validate_tensor_parallel_size(NUM_Q_HEADS, NUM_KV_HEADS, tp)


# =============================================================================
# The integration test's constants and prompts
# =============================================================================


def test_integration_test_constants():
    """The integration test pins the revision and uses the documented setup."""
    module = integration_test_module()
    assert re.fullmatch(r"[0-9a-f]{40}", module.REVISION)
    assert module.REVISION == HF_REVISION
    assert module.PROMPTS == [
        "The color of the sky is",
        "A short summary of the history of the printing press:",
    ]
    assert module.OUTPUT_LENGTH == 16
    assert set(module.TOL_MAP) == {"5", "50", "1000", "all"}
    assert all(atol == 1e-5 for atol, _ in module.TOL_MAP.values())
    assert module.TOL_MAP == {
        "5": (1e-5, 0.03),
        "50": (1e-5, 0.05),
        "1000": (1e-5, 0.08),
        "all": (1e-5, 0.09),
    }
    assert module.TENSOR_PARALLEL_SIZE == 8
    assert module.LOGICAL_NC_CONFIG == 2
    assert NUM_Q_HEADS // module.TENSOR_PARALLEL_SIZE == 6
    assert NUM_KV_HEADS // module.TENSOR_PARALLEL_SIZE == 1
    marks = module.test_model_accuracy.pytestmark
    params = [m for m in marks if m.name == "parametrize"][0].args[1]
    assert params == [(1, 2048), (4, 2048)]


def test_prompts_fit_the_model_length():
    """The two prompts are short and fit the model length with their outputs.

    The SentencePiece model of the checkpoint has the same 131072 ids as the
    model, so the tokenizer and the LM head have the same vocabulary.
    """
    module = integration_test_module()
    processor = sentencepiece_processor(metadata_path())
    assert processor.get_piece_size() == VOCAB_SIZE
    counts = [len(processor.encode(prompt)) for prompt in module.PROMPTS]
    assert counts == [6, 11]
    for count in counts:
        assert count + module.OUTPUT_LENGTH <= module.MAX_MODEL_LEN
