# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""IQuestCoder CPU tests: registration, config, reference and components.

These tests run in CPU mode (``VLLM_NEURON_CPU_MODE=1``) and need no Neuron
device and no weights.

Coverage:
  - The registration contract: the checkpoint's architecture string, the
    factory that ``src/`` exports, vLLM's model protocol, the plugin entry
    point, and the vLLM model resolution of the checkpoint config (the Neuron
    factory, not the generic Transformers backend).
  - The config parse from the remote config class, the raw dictionary and
    the ``config.json`` path, and the rejected options.
  - The HF reference: the transformers ``LlamaForCausalLM`` that the
    integration test uses gives the logits of the checkpoint's remote
    modeling code (FP32, a tiny random config, prefill and cached decode).
  - RoPE: the cos/sin tables against the transformers Llama RoPE of the
    checkpoint config at positions up to 9215 (beyond the 2048-token model
    length of the integration test; this is a CPU table check only).
  - Decoder layer: a tiny randomly initialized IQuestCoder decoder layer at
    TP 2 (5 query heads and 1 KV head per rank, as the real model has at
    TP 8; prefill, then decode steps through the KV cache) agrees with the HF
    ``LlamaDecoderLayer`` (FP32 and BF16 references), once with the PyTorch
    functionals and once with the NKI kernels in the CPU simulator.
  - The tokenizer: the padding ids past the tokenizer, and the token counts
    of the two prompts of the integration test.
  - The factory's prefill check: a chunked prefill without segmented prefill
    is refused.
  - The full-vocabulary ``generate_fn`` of the integration test, with a fake
    ``LLM``.

The tests that read the checkpoint metadata download ``config.json``, the
weight index, the tokenizer and the remote code of the pinned revision (about
1.5 MB) unless ``IQUESTCODER_CHECKPOINT_PATH`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/iquestcoder/test/unit/test_iquestcoder_cpu.py -v
"""

import copy
import functools
import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module, src_package
from iquestcoder_test_utils import (
    ARCHITECTURE,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LAYER_IDX,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    TOKENIZER_SIZE,
    VOCAB_SIZE,
    default_rope_for_remote_code,
    integration_test_module,
    llama_reference_config,
    load_llama_reference_config,
    load_tiny_decoder_layer,
    load_tokenizer,
    metadata_path,
    read_raw_config,
)


def _remote_hf_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(metadata_path(), trust_remote_code=True)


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
    assert factory_cls is src_module("factory").IQuestCoderForCausalLM
    assert is_vllm_model(factory_cls)
    assert is_text_generation_model(factory_cls)

    # The entry point registers the installed package name for the same
    # architecture string.
    calls = []

    class _FakeRegistry:
        @staticmethod
        def register_model(arch, target):
            calls.append((arch, target))

    import vllm

    monkeypatch.setattr(vllm, "ModelRegistry", _FakeRegistry)
    plugin = src_module("plugin")
    plugin.register()
    assert calls == [
        (ARCHITECTURE, "iquestcoder_neuron.factory:IQuestCoderForCausalLM")
    ]
    assert plugin.ARCHITECTURE == ARCHITECTURE


def test_vllm_resolves_the_neuron_factory():
    """vLLM resolves the pinned config to this factory after registration.

    The checkpoint config has ``auto_map`` and vLLM has no class of its own
    for the architecture. Without the registration, vLLM picks its generic
    Transformers backend.
    """
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    factory_cls = getattr(src_package(), ARCHITECTURE)
    ModelRegistry.register_model(ARCHITECTURE, factory_cls)
    model_config = ModelConfig(
        model=metadata_path(), trust_remote_code=True, dtype="bfloat16"
    )
    assert model_config.architecture == ARCHITECTURE
    assert not model_config.using_transformers_backend()
    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    assert arch == ARCHITECTURE
    assert model_cls is factory_cls
    assert model_config.max_model_len == 131072
    assert model_config.get_vocab_size() == VOCAB_SIZE


# =============================================================================
# Config
# =============================================================================


def _check_geometry(config, raw: dict) -> None:
    assert config.vocab_size == VOCAB_SIZE
    assert config.hidden_size == HIDDEN_SIZE
    assert config.intermediate_size == INTERMEDIATE_SIZE
    assert config.num_hidden_layers == NUM_LAYERS
    assert config.num_attention_heads == NUM_Q_HEADS
    assert config.num_key_value_heads == NUM_KV_HEADS
    assert config.head_dim == HEAD_DIM
    assert config.max_position_embeddings == raw["max_position_embeddings"]
    assert config.rms_norm_eps == raw["rms_norm_eps"]
    assert config.rope_parameters == {
        "rope_type": "default",
        "rope_theta": float(raw["rope_theta"]),
    }
    assert config.tie_word_embeddings is False
    assert config.torch_dtype == torch.bfloat16


def test_config_from_checkpoint():
    """The config reads the 40B geometry from each form of the checkpoint config."""
    config_cls = src_module("config").IQuestCoderConfig
    checkpoint = metadata_path()
    raw = read_raw_config(checkpoint)
    assert raw["rope_scaling"] is None
    assert raw["max_position_embeddings"] >= 9216
    for source in (
        _remote_hf_config(),
        raw,
        os.path.join(checkpoint, "config.json"),
    ):
        _check_geometry(config_cls.from_configs(source, None), raw)


def test_config_matches_llama_reference_config():
    """The model config agrees with the config of the Llama reference."""
    config = src_module("config").IQuestCoderConfig.from_configs(
        read_raw_config(metadata_path()), None
    )
    ref = load_llama_reference_config(metadata_path())
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rms_norm_eps",
        "tie_word_embeddings",
    ):
        assert getattr(config, key) == getattr(ref, key), key
    ref_rope = getattr(ref, "rope_parameters", None) or {}
    assert ref_rope.get("rope_type", "default") == "default"
    assert float(ref_rope["rope_theta"]) == config.rope_parameters["rope_theta"]
    assert ref.hidden_act == "silu"
    assert not ref.attention_bias and not ref.mlp_bias
    assert ref.architectures == ["LlamaForCausalLM"]


_BAD_OVERRIDES = [
    ({"attention_bias": True}, "attention_bias"),
    ({"mlp_bias": True}, "mlp_bias"),
    ({"clip_qkv": 8.0}, "clip_qkv"),
    ({"use_sliding_window": True, "sliding_window": 4096}, "use_sliding_window"),
    ({"quantization_config": {"quant_method": "fp8"}}, "quantization_config"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"pretraining_tp": 2}, "pretraining_tp"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_type"),
    ({"torch_dtype": "float16"}, "dtype"),
    ({"num_key_value_heads": 7}, "num_key_value_heads"),
]


@pytest.mark.parametrize("override, message", _BAD_OVERRIDES)
def test_config_rejects_unsupported(override, message):
    """The config stops at construction for an option the model does not implement."""
    raw = read_raw_config(metadata_path())
    raw.update(override)
    raw.pop("dtype", None)
    with pytest.raises(ValueError, match=message):
        src_module("config").IQuestCoderConfig.from_configs(raw, None)


# =============================================================================
# HF reference against the checkpoint's remote modeling code
# =============================================================================

# A tiny config with the layout rules of the real model (GQA, head_dim set
# explicitly, untied LM head). The other keys come from the checkpoint config.
_TINY_REMOTE = dict(
    vocab_size=512,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
)


def test_llama_reference_matches_remote_code():
    """The transformers Llama reference gives the logits of the remote code.

    The integration test computes its goldens with the transformers
    ``LlamaForCausalLM``, because the remote modeling code does not run with
    transformers 5.17 (``ROPE_INIT_FUNCTIONS`` has no ``"default"`` entry).
    This test runs the remote code with the transformers 4 default RoPE, gives
    it random weights, loads the same weights into the Llama reference
    (``strict=True``, so the weight names are the same), and compares the
    FP32 logits of a prefill and of 4 cached decode steps.
    """
    from transformers import AutoConfig, LlamaForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    checkpoint = metadata_path()
    remote_config = AutoConfig.from_pretrained(
        checkpoint, trust_remote_code=True, **_TINY_REMOTE
    )
    remote_config._attn_implementation = "sdpa"
    remote_cls = get_class_from_dynamic_module(
        "modeling_iquestcoder.IQuestCoderForCausalLM", checkpoint
    )

    raw = read_raw_config(checkpoint)
    raw.update(_TINY_REMOTE)
    ref_config = llama_reference_config(raw)
    ref_config._attn_implementation = "sdpa"

    torch.manual_seed(42)
    with default_rope_for_remote_code():
        remote = remote_cls(remote_config).eval()
    with torch.no_grad():
        # Norm weights other than 1 and larger Q/K weights make a norm or RoPE
        # difference visible in the logits.
        for name, param in remote.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.2 * torch.randn_like(param))
            elif name.endswith(("q_proj.weight", "k_proj.weight")):
                param.mul_(4.0)
    reference = LlamaForCausalLM(ref_config).eval()
    reference.load_state_dict(remote.state_dict(), strict=True)

    prompt = torch.randint(0, _TINY_REMOTE["vocab_size"], (1, 24))

    def run(model) -> torch.Tensor:
        logits = []
        with torch.inference_mode():
            out = model(prompt, use_cache=True, return_dict=True)
            logits.append(out.logits[0, -1])
            past = out.past_key_values
            token = out.logits[:, -1:].argmax(-1)
            for step in range(4):
                pos = prompt.shape[1] + step
                out = model(
                    token,
                    past_key_values=past,
                    cache_position=torch.tensor([pos]),
                    use_cache=True,
                    return_dict=True,
                )
                logits.append(out.logits[0, -1])
                past = out.past_key_values
                token = out.logits[:, -1:].argmax(-1)
        return torch.stack(logits)

    expected = run(reference)
    actual = run(remote)
    assert torch.isfinite(actual).all(), "The remote logits are not finite."
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


# =============================================================================
# RoPE
# =============================================================================


def test_rope_matches_hf():
    """The cos/sin tables equal the transformers Llama RoPE of the checkpoint."""
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    raw = read_raw_config(metadata_path())
    config = src_module("config").IQuestCoderConfig.from_configs(raw, None)
    ours = src_module("model").IQuestCoderRotaryEmbedding(config)
    hf = LlamaRotaryEmbedding(config=llama_reference_config(raw))

    # Positions up to 9215, past the 2048-token model length of the
    # integration test and the serve example.
    positions = torch.tensor(
        [0, 1, 2, 3] + list(range(64, 9216, 97)) + [8191, 9215], dtype=torch.int64
    )
    cos, sin = ours(positions, torch.device("cpu"), torch.float32)
    x = torch.zeros(1, positions.shape[0], HEAD_DIM, dtype=torch.float32)
    hf_cos, hf_sin = hf(x, positions[None])
    assert cos.shape == (positions.shape[0], HEAD_DIM)
    torch.testing.assert_close(cos, hf_cos[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sin, hf_sin[0], atol=1e-5, rtol=1e-5)


def test_rope_rejects_other_types():
    config_cls = src_module("config").IQuestCoderConfig
    config = config_cls(
        rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0}
    )
    with pytest.raises(NotImplementedError, match="llama3"):
        src_module("model").IQuestCoderRotaryEmbedding(config)


# =============================================================================
# Tiny decoder layer against HF (TP 2, prefill and decode)
# =============================================================================

# Tiny geometry with the per-rank head layout of the real model at TP 8:
# at TP 2, each rank has 5 query heads and 1 KV head of head_dim 128.
_TINY = dict(
    vocab_size=1024,
    hidden_size=1280,
    intermediate_size=1024,
    num_hidden_layers=1,
    num_attention_heads=10,
    num_key_value_heads=2,
    head_dim=128,
    rms_norm_eps=1e-5,
    max_position_embeddings=4096,
)
PREFILL_LEN = 64
# The BC gate needs enough error values; 64 decode steps give 64 x 1280.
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
    """Prefill and decode of a tiny IQuestCoder decoder layer agree with HF.

    ``torch`` runs the PyTorch implementations of the functionals, and
    ``nki_simulator`` runs the NKI kernels (QKV projection with RoPE, flash
    attention, output projection, MLP and the fused decode attention kernel)
    in the CPU simulator, with the per-rank head layout of the real model.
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
        # Give the norms a weight other than 1, so a norm in the wrong place fails.
        for name, param in hf_fp32.named_parameters():
            if name.endswith("layernorm.weight"):
                param.copy_(1.0 + 0.2 * torch.randn_like(param))
    hf_bf16 = copy.deepcopy(hf_fp32).to(torch.bfloat16)
    hf_state = {k: v.detach().clone() for k, v in hf_bf16.state_dict().items()}

    total = PREFILL_LEN + DECODE_STEPS
    hidden = torch.randn(total, _TINY["hidden_size"], dtype=torch.bfloat16)
    ref_fp32 = _hf_layer_outputs(hf_config, hf_fp32, hidden.float())
    ref_bf16 = _hf_layer_outputs(hf_config, hf_bf16, hidden)

    config = src_module("config").IQuestCoderConfig.from_configs(config_dict, None)
    rotary = src_module("model").IQuestCoderRotaryEmbedding(config)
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
# Tokenizer and the long prompts of the integration test
# =============================================================================


def test_tokenizer_and_padding_ids():
    """The tokenizer decodes fewer ids than the model scores.

    The ids from TOKENIZER_SIZE to VOCAB_SIZE - 1 are padding rows. The
    checkpoint tokenizer raises for them, so the integration test asks vLLM
    not to detokenize the full-vocabulary logprobs (``detokenize=False``).
    """
    tokenizer = load_tokenizer(metadata_path())
    assert len(tokenizer) == TOKENIZER_SIZE
    assert TOKENIZER_SIZE < VOCAB_SIZE
    assert tokenizer.eos_token == "<|im_end|>"
    ids = tokenizer("def add(a, b):\n    return a + b\n").input_ids
    assert ids and max(ids) < TOKENIZER_SIZE
    assert tokenizer.decode(ids) == "def add(a, b):\n    return a + b\n"
    assert tokenizer.decode([TOKENIZER_SIZE - 1])
    for padding_id in (TOKENIZER_SIZE, VOCAB_SIZE - 1):
        with pytest.raises(IndexError, match="out of range"):
            tokenizer.decode([padding_id])


def test_prompts_fit_the_model_length():
    """The two integration-test prompts and their outputs fit the model length."""
    module = integration_test_module()
    tokenizer = load_tokenizer(metadata_path())
    assert len(module.PROMPTS) == 2 and module.PROMPTS[0] != module.PROMPTS[1]
    assert module.OUTPUT_LENGTH == 16
    for prompt in module.PROMPTS:
        ids = tokenizer([prompt], padding=True, truncation=True)["input_ids"][0]
        assert 0 < len(ids) < 64
        assert max(ids) < TOKENIZER_SIZE
        assert len(ids) + module.OUTPUT_LENGTH <= module.MAX_MODEL_LEN


def test_factory_refuses_chunked_prefill_without_segments():
    """A prompt that would prefill in several steps needs segmented prefill."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_package().IQuestCoderForCausalLM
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


def test_full_vocab_generate_fn_packs_every_id():
    """The integration test's generate_fn returns dense rows of the full vocabulary."""
    module = integration_test_module()
    output_length, vocab = 3, 40

    class _FakeLLM:
        def __init__(self):
            self.calls = []

        def generate(self, prompts, sampling_params):
            self.calls.append((prompts, sampling_params))
            outputs = []
            for p, _ in enumerate(prompts):
                steps = [
                    {
                        i: SimpleNamespace(logprob=float(100 * p + 10 * s + i))
                        for i in range(vocab)
                    }
                    for s in range(output_length)
                ]
                completion = SimpleNamespace(
                    token_ids=[p + s for s in range(output_length)], logprobs=steps
                )
                outputs.append(SimpleNamespace(outputs=[completion]))
            return outputs

    llm = _FakeLLM()
    generate_fn = module._full_vocab_generate_fn(llm, output_length, vocab)
    logits, tokens = generate_fn([[1, 2, 3], [4, 5]])
    params = llm.calls[0][1]
    assert params.logprobs == vocab
    assert params.ignore_eos is True
    assert params.detokenize is False
    assert params.max_tokens == output_length
    assert params.temperature == 0
    assert logits.shape == (output_length, 2, vocab)
    assert tokens.tolist() == [[0, 1, 2], [1, 2, 3]]
    assert logits[2, 1, 7].item() == 100 + 20 + 7
