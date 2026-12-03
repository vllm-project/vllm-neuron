# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU checks of the HuggingFace reference that the integration test uses.

The integration test takes its goldens from the transformers
``LlamaForCausalLM`` with the Solar block skip connections added as forward
pre-hooks (``solar_test_utils.solar_reference_loader``), because the remote
modeling code of the checkpoint does not run with transformers 5 as it is.
These tests run the remote modeling code with stand-ins for the two
transformers 4 behaviours it needs (the ``SlidingWindowCache`` import, and a
``rope_scaling`` of None for the default RoPE; see
``solar_test_utils.remote_model``), on a random-weight tiny checkpoint, and
compare it with that reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar/test/unit/test_reference.py -v
"""

import pytest
import torch

from solar_test_utils import (
    PINNED_CONFIG,
    TINY_OVERRIDES,
    hf_teacher_forced_logits,
    llama_reference_config,
    make_tiny_checkpoint,
    remote_model,
    solar_reference_loader,
)

# Prompt plus continuation of 40 tokens: long enough to reach every layer's
# block skip connection with a nontrivial state, short of the 2047 window.
_TOKENS = [(7 * i + 3) % TINY_OVERRIDES["vocab_size"] for i in range(40)]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_solar_reference")))


def _remote_logits(model, tokens: list[int]) -> torch.Tensor:
    with torch.no_grad():
        ids = torch.tensor([tokens], dtype=torch.long)
        out = model(
            input_ids=ids,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
    return out.logits[0].float()


def test_reference_matches_remote_code(tiny_checkpoint):
    """FP32: the Llama + bskcn reference gives the logits of the remote code."""
    remote = remote_model(tiny_checkpoint, torch.float32)
    assert type(remote).__name__ == "SolarForCausalLM"
    reference = solar_reference_loader(tiny_checkpoint, torch.float32)

    expected = _remote_logits(remote, _TOKENS)
    got = hf_teacher_forced_logits(reference, _TOKENS[:1], _TOKENS[1:])
    # Row i of ``got`` is the logit row after token i, as row i of expected.
    torch.testing.assert_close(got, expected[: len(_TOKENS) - 1], rtol=1e-4, atol=1e-4)
    assert torch.equal(got.argmax(-1), expected[: len(_TOKENS) - 1].argmax(-1))


def test_reference_depends_on_block_skip_connections(tiny_checkpoint):
    """The same weights without the bskcn hooks give clearly different logits.

    This shows that the tiny checkpoint makes the comparison above sensitive
    to the block skip connections.
    """
    from transformers import LlamaForCausalLM

    from solar_test_utils import read_raw_config

    reference = solar_reference_loader(tiny_checkpoint, torch.float32)
    plain = LlamaForCausalLM.from_pretrained(
        tiny_checkpoint,
        config=llama_reference_config(read_raw_config(tiny_checkpoint)),
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    with_hooks = hf_teacher_forced_logits(reference, _TOKENS[:1], _TOKENS[1:])
    without = hf_teacher_forced_logits(plain, _TOKENS[:1], _TOKENS[1:])
    assert (with_hooks - without).abs().max().item() > 0.1


def test_llama_reference_config_of_pinned_config():
    """The Llama reference config has the Solar geometry and the default RoPE."""
    config = llama_reference_config(PINNED_CONFIG)
    assert config.architectures == ["LlamaForCausalLM"]
    assert config.hidden_size == 5120
    assert config.num_attention_heads == 40
    assert config.num_key_value_heads == 10
    assert config.head_dim == 128
    assert config.intermediate_size == 17920
    assert config.num_hidden_layers == 64
    assert config.vocab_size == 32128
    assert config.rms_norm_eps == 1e-5
    assert config.tie_word_embeddings is False
    assert config.attention_bias is False
    assert config.mlp_bias is False
    assert config.rope_parameters["rope_type"] == "default"
    assert config.rope_parameters["rope_theta"] == 10000.0
    with pytest.raises(ValueError, match="rope_scaling"):
        llama_reference_config(
            {**PINNED_CONFIG, "rope_scaling": {"type": "linear", "factor": 2.0}}
        )
