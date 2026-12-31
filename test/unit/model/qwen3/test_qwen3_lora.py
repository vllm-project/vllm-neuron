# SPDX-License-Identifier: Apache-2.0
"""Multi-LoRA tests of Qwen3ForCausalLM in CPU mode.

1. ``test_lora_plan``: ``get_lora_layout()``, the weight loaders and
   ``packed_modules_mapping`` give the same LoRA weights as on Llama, at TP 1
   and TP 2, and the loader self-test passes.
2. ``test_factory_rejects_unsupported_lora`` and
   ``test_factory_accepts_bf16_lora``: the factory checks of the Qwen3 LoRA
   path.
3. ``test_tiny_lora_matches_merged_weights``: a random-weight tiny Qwen3
   checkpoint with two random PEFT adapters on all seven projections, with
   2 KV heads (the GQA decode branch) and with 1 KV head (the one-KV-head
   decode branch), at TP 1. One
   batch holds a base request and one request for each adapter, so the decode
   steps mix the slots. The vLLM raw logits of each request match the HF
   Qwen3 reference with the adapter merged into the base weights (FP32 and
   BF16, teacher forcing on the vLLM tokens). The error of vLLM against FP32
   must be at most 5x the BF16 reference error, with a floor of 1% of the
   largest FP32 logit. The adapters must also move the logits by much more
   than that bound, so a path that drops the LoRA weights fails.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest test/unit/model/qwen3/test_qwen3_lora.py -v
"""

import contextlib
import json
import os
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.qwen3 import factory as qwen3_factory
from vllm_neuron.model.qwen3 import model as qwen3_model
from vllm_neuron.model.qwen3.config import Qwen3Config
from vllm_neuron.vllm.lora.model import check_lora_sharding, lora_plan
from vllm_neuron.vllm.lora.validation import (
    check_model_supports_lora,
    resolve_lora_target_modules,
)

VOCAB_SIZE = 1024
NUM_LAYERS = 2
TINY_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "vocab_size": VOCAB_SIZE,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": NUM_LAYERS,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "use_sliding_window": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "dtype": "bfloat16",
}
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_RANK = 8
LORA_ALPHA = 16


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def _build_model(monkeypatch, world_size: int, rank: int = 0):
    monkeypatch.setattr(
        qwen3_model, "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )
    config = Qwen3Config.from_configs(dict(TINY_CONFIG, torch_dtype="bfloat16"))
    with torch.device("meta"):
        return qwen3_model.Qwen3ForCausalLM(config)


@pytest.mark.parametrize("world_size", [1, 2])
def test_lora_plan(monkeypatch, world_size):
    """The LoRA plan of Qwen3 has the Llama LoRA weights, per layer."""
    model = _build_model(monkeypatch, world_size)
    check_model_supports_lora(model)
    plan = lora_plan(model)

    attn = plan["model.layers.0.self_attn"]
    assert [w.base_weight for w in attn] == ["qkv_proj_weight", "o_proj_weight"]
    qkv, o_proj = attn
    assert (qkv.parallel, qkv.lora_b) == ("column", "lora_qkv_B")
    assert [p.lora_a for p in qkv.projections] == ["lora_q_A", "lora_k_A", "lora_v_A"]
    assert (o_proj.parallel, o_proj.lora_b) == ("row", "lora_o_B")

    mlp = plan["model.layers.0.mlp"]
    assert [(w.base_weight, w.parallel, w.lora_b) for w in mlp] == [
        ("gate_proj_weight", "column", "lora_gate_B"),
        ("up_proj_weight", "column", "lora_up_B"),
        ("down_proj_weight", "row", "lora_down_B"),
    ]
    assert len(plan) == 2 * NUM_LAYERS
    assert resolve_lora_target_modules(None, model) == TARGET_MODULES
    check_lora_sharding(model, tp_rank=world_size - 1, world_size=world_size)


def _vllm_config(lora_dtype=torch.bfloat16, dtype=torch.bfloat16, lora=True):
    lora_config = SimpleNamespace(lora_dtype=lora_dtype) if lora else None
    return SimpleNamespace(
        lora_config=lora_config, model_config=SimpleNamespace(dtype=dtype)
    )


@pytest.mark.parametrize(
    "vllm_config, quantization, quant_cfg, problem",
    [
        (_vllm_config(), "mxfp8", None, "neuron_config.quantization is 'mxfp8'"),
        (
            _vllm_config(),
            None,
            {"quant_method": "compressed-tensors"},
            "the checkpoint has a quantization_config",
        ),
        (_vllm_config(dtype=torch.float16), None, None, "the model dtype is"),
        (
            _vllm_config(lora_dtype=torch.float32),
            None,
            None,
            "the LoRA dtype is torch.float32",
        ),
    ],
)
def test_factory_rejects_unsupported_lora(
    monkeypatch, vllm_config, quantization, quant_cfg, problem
):
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: vllm_config)
    hf_config = SimpleNamespace(quantization_config=quant_cfg)
    neuron_config = SimpleNamespace(quantization=quantization)
    with pytest.raises(ValueError, match="Multi-LoRA on Qwen3") as err:
        qwen3_factory.Qwen3ForCausalLM._validate_lora(hf_config, neuron_config)
    assert problem in str(err.value)


@pytest.mark.parametrize(
    "vllm_config, quantization",
    [
        (_vllm_config(), None),
        (_vllm_config(), "bf16"),
        (_vllm_config(dtype=torch.float16, lora=False), "mxfp8"),
    ],
)
def test_factory_accepts_bf16_lora(monkeypatch, vllm_config, quantization):
    """A BF16 model passes; without LoRA, the check does nothing."""
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: vllm_config)
    hf_config = SimpleNamespace(quantization_config=None)
    neuron_config = SimpleNamespace(quantization=quantization)
    qwen3_factory.Qwen3ForCausalLM._validate_lora(hf_config, neuron_config)


# ── Tiny end-to-end test ─────────────────────────────────────────────────

# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
# - NKI_SIMULATOR=1: run the NKI kernels on the simulator. LoRA needs the
#   kernels, and their PyTorch fallbacks raise for LoRA weights.
_ENV_OVERRIDES = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "NKI_SIMULATOR": "1",
}
_LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"
BLOCK_SIZE = 32
MAX_MODEL_LEN = 256
PROMPT_LEN = 96
MAX_TOKENS = 4
TOP_LOGPROBS = 5
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01
# The adapters must move the logits by this multiple of the error bound.
MIN_LORA_EFFECT_RATIO = 4.0


@pytest.fixture
def _tiny_e2e_env():
    old = {k: os.environ.get(k) for k in (*_ENV_OVERRIDES, _LNC_ENV)}
    os.environ.update(_ENV_OVERRIDES)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _hf_model(config: dict, state: dict, dtype: torch.dtype):
    from transformers import Qwen3Config as HFQwen3Config
    from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

    model = HFQwen3ForCausalLM(HFQwen3Config(**config)).eval()
    model.load_state_dict(
        {k: v.to(torch.float32) for k, v in state.items()}, strict=False
    )
    model.tie_weights()
    return model.to(dtype)


def _write_checkpoint(model_dir: str, config: dict, seed: int) -> dict:
    """Write a random-weight tiny BF16 Qwen3 checkpoint and return its state."""
    from safetensors.torch import save_file

    model = _hf_model(config, {}, torch.float32)
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for name, param in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        noise = torch.randn(param.shape, generator=gen)
        value = 1.0 + 0.1 * noise if "norm" in name else 0.05 * noise
        state[name] = value.to(torch.bfloat16).contiguous()
    os.makedirs(model_dir, exist_ok=True)
    save_file(state, os.path.join(model_dir, "model.safetensors"))
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f)
    return state


def _write_adapter(adapter_dir: str, base_state: dict, seed: int) -> dict:
    """Write a random PEFT adapter and return the merged BF16 base state.

    The adapter covers the seven projections of every layer. Its delta has
    about the size of the base weights, so it changes the logits clearly.
    """
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(seed)
    scaling = LORA_ALPHA / LORA_RANK
    tensors, merged = {}, dict(base_state)
    for name, weight in base_state.items():
        module = name.rsplit(".", 2)[-2]
        if module not in TARGET_MODULES:
            continue
        out_features, in_features = weight.shape
        lora_a = 0.1 * torch.randn(LORA_RANK, in_features, generator=gen)
        lora_b = 0.1 * torch.randn(out_features, LORA_RANK, generator=gen)
        lora_a, lora_b = lora_a.to(torch.bfloat16), lora_b.to(torch.bfloat16)
        prefix = "base_model.model." + name[: -len(".weight")]
        tensors[f"{prefix}.lora_A.weight"] = lora_a
        tensors[f"{prefix}.lora_B.weight"] = lora_b
        merged[name] = weight.float() + scaling * (lora_b.float() @ lora_a.float())
    os.makedirs(adapter_dir, exist_ok=True)
    save_file(tensors, os.path.join(adapter_dir, "adapter_model.safetensors"))
    with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
        json.dump(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": LORA_RANK,
                "lora_alpha": LORA_ALPHA,
                "target_modules": TARGET_MODULES,
                "lora_dropout": 0.0,
                "bias": "none",
                "fan_in_fan_out": False,
                "use_rslora": False,
                "use_dora": False,
            },
            f,
        )
    return merged


@contextlib.contextmanager
def _llm(model_dir: str, max_num_seqs: int):
    """Yield an LLM with LoRA. Shut down its engine core at exit."""
    from vllm import LLM

    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_num_seqs=max_num_seqs,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=BLOCK_SIZE,
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=TOP_LOGPROBS,
        logprobs_mode="raw_logits",
        # The async sampler output has no logprobs. Use sync scheduling.
        async_scheduling=False,
        enable_lora=True,
        max_loras=2,
        max_lora_rank=LORA_RANK,
        additional_config={
            "logical_nc_config": 1,
            "neuron_config": {
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [max_num_seqs],
                "on_device_sampling_config": {"all_greedy": True},
            },
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _teacher_forced_logits(
    config: dict, state: dict, prompt, tokens, dtype
) -> torch.Tensor:
    model = _hf_model(config, state, dtype)
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    # Row i gives the logits that select generated token i.
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


def _check_against_merged(config, state, base_state, prompt, completion, name) -> None:
    tokens = list(completion.token_ids)
    assert len(tokens) == MAX_TOKENS
    assert completion.logprobs is not None and len(completion.logprobs) == MAX_TOKENS
    ref_fp32 = _teacher_forced_logits(config, state, prompt, tokens, torch.float32)
    ref_bf16 = _teacher_forced_logits(config, state, prompt, tokens, torch.bfloat16)
    base_floor = BASE_FLOOR_FRACTION * ref_fp32.abs().max().item()
    if state is not base_state:
        base_fp32 = _teacher_forced_logits(
            config, base_state, prompt, tokens, torch.float32
        )
    for step, step_logprobs in enumerate(completion.logprobs):
        ids = sorted(step_logprobs)
        assert tokens[step] in ids
        got = torch.tensor([step_logprobs[i].logprob for i in ids])
        tgt_err = (got - ref_fp32[step, ids]).abs().max().item()
        bound = LINF_RATIO * max(
            (ref_bf16[step, ids] - ref_fp32[step, ids]).abs().max().item(),
            base_floor,
        )
        print(f"{name} step {step}: tgt_linf={tgt_err:.5f} bound={bound:.5f}")
        assert tgt_err <= bound, (
            f"{name}, step {step}: the vLLM logit error {tgt_err:.5f} is more "
            f"than the bound {bound:.5f} against the merged-weight reference."
        )
        if state is not base_state:
            effect = (base_fp32[step, ids] - ref_fp32[step, ids]).abs().max().item()
            assert effect >= MIN_LORA_EFFECT_RATIO * bound, (
                f"{name}, step {step}: the adapter moves the logits by only "
                f"{effect:.5f}, so the test cannot tell LoRA from the base model."
            )


# Each case builds its own engine. A second engine in one process fails its
# model config check, with or without LoRA, so each case runs in a fork.
@pytest.mark.forked
@pytest.mark.parametrize("num_key_value_heads", [2, 1], ids=["gqa", "one_kv_head"])
def test_tiny_lora_matches_merged_weights(tmp_path, _tiny_e2e_env, num_key_value_heads):
    """One mixed batch: base, adapter 1 and adapter 2 match their merged models."""
    config = dict(TINY_CONFIG, num_key_value_heads=num_key_value_heads)
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    model_dir = str(tmp_path / "model")
    base_state = _write_checkpoint(model_dir, config, seed=42)
    merged = {
        lora_id: _write_adapter(str(tmp_path / f"adapter{lora_id}"), base_state, seed)
        for lora_id, seed in ((1, 7), (2, 8))
    }
    gen = torch.Generator().manual_seed(0)
    prompts = [
        torch.randint(2, VOCAB_SIZE, (PROMPT_LEN,), generator=gen).tolist()
        for _ in range(3)
    ]
    requests = [None] + [
        LoRARequest(f"adapter{i}", i, str(tmp_path / f"adapter{i}")) for i in (1, 2)
    ]
    with _llm(model_dir, max_num_seqs=4) as llm:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=TOP_LOGPROBS,
            ),
            lora_request=requests,
        )
    states = [base_state, merged[1], merged[2]]
    for name, state, prompt, output in zip(
        ("base", "adapter1", "adapter2"), states, prompts, outputs
    ):
        assert list(output.prompt_token_ids) == prompt
        _check_against_merged(
            config, state, base_state, prompt, output.outputs[0], name
        )
