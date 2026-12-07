# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checks of the torch reference that gives the integration-test goldens.

``test/chatglm_reference.py`` transcribes the checkpoint's remote modeling
code, which the tests do not run. These tests check the transcription in
CPU mode on the tiny random checkpoint of ``chatglm_test_utils``:
  1. In FP32 it gives the logits of transformers' own ``GlmForCausalLM``
     (no remote code) with the same weights. That class implements the same
     decoder: QKV bias, GQA, partial RoPE on the interleaved pairs of half of
     each head, a fused gate/up MLP with SiLU on the first half, RMSNorm and
     an untied output layer. Its RMSNorm casts before the weight multiply,
     so the comparison is in FP32, where the order does not matter.
  2. A prefill followed by KV-cached decode steps gives the logits of one
     call over the whole sequence, in FP32 and in BF16, and the BF16 logits
     stay close to the FP32 logits.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/chatglm/test/unit/test_reference.py -v
"""

import pytest
import torch

import chatglm_reference as R
import chatglm_test_utils as U

SEQ_LEN = 80
DECODE_STEPS = 4


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("chatglm_tiny_reference"))
    return path, U.write_tiny_checkpoint(path, seed=3)


def _token_ids(vocab_size: int, count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(4, vocab_size, (1, count), generator=generator)


def _glm_model(checkpoint: str, config: dict):
    """Build transformers' GlmForCausalLM in FP32 with the tiny checkpoint."""
    from transformers import GlmConfig, GlmForCausalLM

    heads, groups = config["num_attention_heads"], config["multi_query_group_num"]
    d = config["kv_channels"]
    glm_config = GlmConfig(
        vocab_size=config["padded_vocab_size"],
        hidden_size=config["hidden_size"],
        intermediate_size=config["ffn_hidden_size"],
        num_hidden_layers=config["num_layers"],
        num_attention_heads=heads,
        num_key_value_heads=groups,
        head_dim=d,
        partial_rotary_factor=0.5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        rms_norm_eps=config["layernorm_epsilon"],
        max_position_embeddings=config["seq_length"],
        attention_bias=True,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
    )
    raw = {k: v.float() for k, v in U.read_checkpoint_tensors(checkpoint).items()}
    state = {
        "model.embed_tokens.weight": raw[
            "transformer.embedding.word_embeddings.weight"
        ],
        "model.norm.weight": raw["transformer.encoder.final_layernorm.weight"],
        "lm_head.weight": raw["transformer.output_layer.weight"],
    }
    q_rows, kv_rows = heads * d, groups * d
    for i in range(config["num_layers"]):
        c, p = f"transformer.encoder.layers.{i}", f"model.layers.{i}"
        for kind in ("weight", "bias"):
            qkv = raw[f"{c}.self_attention.query_key_value.{kind}"]
            state[f"{p}.self_attn.q_proj.{kind}"] = qkv[:q_rows]
            state[f"{p}.self_attn.k_proj.{kind}"] = qkv[q_rows : q_rows + kv_rows]
            state[f"{p}.self_attn.v_proj.{kind}"] = qkv[q_rows + kv_rows :]
        state[f"{p}.self_attn.o_proj.weight"] = raw[f"{c}.self_attention.dense.weight"]
        state[f"{p}.mlp.gate_up_proj.weight"] = raw[f"{c}.mlp.dense_h_to_4h.weight"]
        state[f"{p}.mlp.down_proj.weight"] = raw[f"{c}.mlp.dense_4h_to_h.weight"]
        for norm in ("input_layernorm", "post_attention_layernorm"):
            state[f"{p}.{norm}.weight"] = raw[f"{c}.{norm}.weight"]
    model = GlmForCausalLM(glm_config).float().eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert all("rotary_emb" in key for key in missing), missing
    return model


@torch.no_grad()
def test_reference_matches_transformers_glm_fp32(tiny_checkpoint):
    """The FP32 reference gives the logits of transformers' GlmForCausalLM."""
    checkpoint, config = tiny_checkpoint
    ids = _token_ids(config["padded_vocab_size"], SEQ_LEN, seed=11)
    expected = _glm_model(checkpoint, config)(ids).logits[0]
    actual = R.load_chatglm_reference(checkpoint, torch.float32)(ids).logits[0]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_reference_kv_cache_matches_full_sequence(tiny_checkpoint, dtype):
    """Prefill plus KV-cached decode steps equals one call over the sequence."""
    checkpoint, config = tiny_checkpoint
    ids = _token_ids(config["padded_vocab_size"], SEQ_LEN + DECODE_STEPS, seed=12)
    ref = R.load_chatglm_reference(checkpoint, dtype)
    full = ref(ids).logits[0].float()

    out = ref(ids[:, :SEQ_LEN], use_cache=True)
    steps = [out.logits[0]]
    past = out.past_key_values
    for s in range(DECODE_STEPS):
        out = ref(ids[:, SEQ_LEN + s : SEQ_LEN + s + 1], past_key_values=past)
        steps.append(out.logits[0])
        past = out.past_key_values
    cached = torch.cat(steps).float()
    assert cached.shape == full.shape

    # One call and the cached steps run the same operations, except for the
    # attention of a decode token (no causal mask over a one-row query).
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(cached, full, rtol=0, atol=tol)

    if dtype == torch.bfloat16:
        fp32 = R.load_chatglm_reference(checkpoint, torch.float32)(ids).logits[0]
        err = (full - fp32).abs().max().item()
        assert err < 0.1, f"BF16 reference is {err} from FP32 (L-inf)"
