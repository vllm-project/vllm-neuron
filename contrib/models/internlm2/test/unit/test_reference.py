# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of the golden reference of the integration test (CPU).

1. ``test_reference_matches_remote_code``: the pure-torch reference in
   ``internlm2_reference.py`` and the remote ``modeling_internlm2.py`` of the
   pinned revision give the same logits for the same random weights, in FP32
   and in BF16. The remote code builds on transformers 5.17 only with a config
   that reports ``rope_scaling=None`` (see the test).
2. ``test_split_weights_match_reference``: a standard Llama GQA forward on the
   Q, K and V weights of ``split_wqkv`` is equal to the reference on the
   grouped weights, and a naive ``[Q | K | V]`` split is not.
3. ``test_reference_kv_cache_matches_full_forward``: the KV-cache path of the
   reference is equal to a full forward.
4. ``test_reference_runs_the_golden_flow``: the plugin's FP32 greedy and BF16
   teacher-forced golden passes run on the reference loader of a tiny ``.bin``
   checkpoint.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/internlm2/test/unit/test_reference.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from _local_src import src_module
from internlm2_reference import (
    InternLM2RefConfig,
    InternLM2Reference,
    load_internlm2_reference,
)
from internlm2_test_utils import (
    load_remote_config,
    make_tiny_checkpoint,
    metadata_path,
    random_internlm2_state,
    tiny_config_dict,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


@pytest.fixture(scope="module")
def metadata_dir() -> str:
    return metadata_path()


def _tiny_reference(dtype: torch.dtype) -> tuple[InternLM2Reference, dict]:
    config = tiny_config_dict()
    state = {k: v.to(dtype) for k, v in random_internlm2_state(config).items()}
    return InternLM2Reference(InternLM2RefConfig.from_dict(config), state), state


# =============================================================================
# 1. Remote modeling code
# =============================================================================


def _remote_model(metadata_dir: str, dtype: torch.dtype):
    """Build the remote InternLM2ForCausalLM with the tiny geometry."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    hf_cfg = load_remote_config(metadata_dir)
    # transformers 5 makes rope_scaling an alias of rope_parameters
    # ({"rope_type": "default", "rope_theta": ...}). The remote _init_rope then
    # reads rope_scaling["type"] and raises KeyError. The checkpoint has no
    # RoPE scaling (rope_scaling is null in config.json), so the remote code
    # gets a config that reports rope_scaling=None.
    hf_cfg.__class__ = type(
        "_NoRopeScaling" + type(hf_cfg).__name__,
        (type(hf_cfg),),
        {"rope_scaling": property(lambda self: None, lambda self, value: None)},
    )
    assert hf_cfg.rope_scaling is None
    tiny = tiny_config_dict()
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        setattr(hf_cfg, key, tiny[key])
    assert hf_cfg.rope_theta == tiny["rope_theta"]
    hf_cfg.attn_implementation = "eager"
    hf_cfg._attn_implementation = "eager"
    # Build the remote class directly. The auto-class registry refuses the
    # config subclass above. Build it with ``dtype`` as the default dtype, as
    # ``from_pretrained(dtype=...)`` does: the weights are in ``dtype``, and the
    # RoPE ``inv_freq`` buffer, which the remote code makes with ``.float()``,
    # stays in FP32.
    model_cls = get_class_from_dynamic_module(
        hf_cfg.auto_map["AutoModelForCausalLM"], metadata_dir
    )
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = model_cls(hf_cfg).eval()
    finally:
        torch.set_default_dtype(default_dtype)
    assert model.model.layers[0].attention.rotary_emb.inv_freq.dtype == torch.float32
    state = {k: v.to(dtype) for k, v in random_internlm2_state(tiny).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected keys in the remote model: {unexpected}"
    assert all("rotary_emb" in k for k in missing), f"Missing keys: {missing}"
    return model


@pytest.mark.parametrize(
    "dtype, tol",
    [(torch.float32, 1e-4), (torch.bfloat16, 0.0)],
    ids=["fp32", "bf16"],
)
def test_reference_matches_remote_code(metadata_dir, dtype, tol):
    hf_model = _remote_model(metadata_dir, dtype)
    ref, _ = _tiny_reference(dtype)
    input_ids = torch.randint(3, tiny_config_dict()["vocab_size"], (1, 24))
    with torch.no_grad():
        hf_logits = hf_model(input_ids, use_cache=False).logits.float()
    ref_logits = ref(input_ids).logits
    assert ref_logits.std() > 0.5, "The tiny logits are too flat for the check."
    torch.testing.assert_close(ref_logits, hf_logits, rtol=tol, atol=tol)


# =============================================================================
# 2. split_wqkv against the reference
# =============================================================================


def _llama_forward(w: dict, cfg: InternLM2RefConfig, input_ids: torch.Tensor):
    """Standard Llama GQA forward on separate Q, K and V weights (FP32)."""
    heads, kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    s = input_ids.shape[1]

    def norm(x, weight):
        return weight * (
            x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
        )

    def rope(x):
        inv = 1.0 / cfg.rope_theta ** (torch.arange(0, d, 2).float() / d)
        ang = torch.outer(torch.arange(s).float(), inv)
        cos, sin = torch.cat((ang, ang), -1).cos(), torch.cat((ang, ang), -1).sin()
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return x * cos + torch.cat((-x2, x1), -1) * sin

    h = F.embedding(input_ids, w["model.tok_embeddings.weight"])
    mask = torch.full((s, s), float("-inf")).triu(1)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        x = norm(h, w[p + "attention_norm.weight"])
        q = F.linear(x, w[p + "q"]).view(1, s, heads, d).transpose(1, 2)
        k = F.linear(x, w[p + "k"]).view(1, s, kv, d).transpose(1, 2)
        v = F.linear(x, w[p + "v"]).view(1, s, kv, d).transpose(1, 2)
        q, k = rope(q), rope(k)
        # Llama GQA: query head j reads KV head j // groups.
        k = k.repeat_interleave(heads // kv, dim=1)
        v = v.repeat_interleave(heads // kv, dim=1)
        a = torch.softmax(q @ k.transpose(2, 3) / d**0.5 + mask, -1) @ v
        h = h + F.linear(
            a.transpose(1, 2).reshape(1, s, -1), w[p + "attention.wo.weight"]
        )
        x = norm(h, w[p + "ffn_norm.weight"])
        gate = F.linear(x, w[p + "feed_forward.w1.weight"])
        up = F.linear(x, w[p + "feed_forward.w3.weight"])
        h = h + F.linear(F.silu(gate) * up, w[p + "feed_forward.w2.weight"])
    return F.linear(norm(h, w["model.norm.weight"]), w["output.weight"])


def test_split_weights_match_reference():
    split_wqkv = src_module("checkpoint").split_wqkv
    ref, state = _tiny_reference(torch.float32)
    cfg = ref.config
    input_ids = torch.randint(3, cfg.vocab_size, (1, 24))
    ref_logits = ref(input_ids).logits
    assert ref_logits.std() > 0.5, "The tiny logits are too flat for the check."

    qd = cfg.num_attention_heads * cfg.head_dim
    kd = cfg.num_key_value_heads * cfg.head_dim
    split, naive = dict(state), dict(state)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        wqkv = state[p + "attention.wqkv.weight"]
        q, k, v = split_wqkv(
            wqkv, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        )
        split.update({p + "q": q, p + "k": k, p + "v": v})
        naive.update(
            {p + "q": wqkv[:qd], p + "k": wqkv[qd : qd + kd], p + "v": wqkv[qd + kd :]}
        )
    torch.testing.assert_close(
        _llama_forward(split, cfg, input_ids), ref_logits, rtol=1e-4, atol=1e-4
    )
    assert (_llama_forward(naive, cfg, input_ids) - ref_logits).abs().max() > 0.1


# =============================================================================
# 3. KV cache path of the reference
# =============================================================================


def test_reference_kv_cache_matches_full_forward():
    ref, _ = _tiny_reference(torch.float32)
    input_ids = torch.randint(3, ref.config.vocab_size, (1, 20))
    full = ref(input_ids).logits
    out = ref(input_ids[:, :16], cache_position=torch.arange(16))
    past = out.past_key_values
    steps = [out.logits[:, -1]]
    for pos in range(16, 20):
        out = ref(
            input_ids[:, pos : pos + 1],
            cache_position=torch.tensor([pos]),
            past_key_values=past,
        )
        past = out.past_key_values
        steps.append(out.logits[:, -1])
    torch.testing.assert_close(
        torch.stack(steps[:-1], 1), full[:, 15:19], rtol=1e-4, atol=1e-4
    )


# =============================================================================
# 4. Golden flow on the reference loader
# =============================================================================


class _IdTokenizer:
    """Tokenizer stand-in for the tiny vocabulary: one id per character."""

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        del return_tensors, padding, truncation
        ids = [[1] + [3 + ord(c) % 100 for c in t] for t in texts]
        return {"input_ids": torch.tensor(ids)}

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_reference_runs_the_golden_flow(tmp_path):
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_three_way_reference_logits,
    )

    checkpoint = make_tiny_checkpoint(str(tmp_path / "tiny"))
    model = load_internlm2_reference(checkpoint, torch.float32)
    assert model.config.head_dim == 128
    assert all(t.dtype == torch.float32 for t in model.w.values())

    goldens = generate_three_way_reference_logits(
        checkpoint,
        torch.bfloat16,
        4,
        ["abc", "hello"],
        _IdTokenizer(),
        model_loader=load_internlm2_reference,
    )
    vocab = tiny_config_dict()["vocab_size"]
    for fp32, bf16 in zip(goldens["fp32_logits"], goldens["dtype_logits"]):
        assert fp32.shape == bf16.shape == (4, 1, vocab)
        # Same greedy sequence, BF16 logits within the BF16 rounding of FP32.
        err = (bf16 - fp32).abs().max().item()
        assert 0 < err < 0.1 * fp32.abs().max().item()
