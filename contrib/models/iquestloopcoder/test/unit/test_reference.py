# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the golden reference in ``test/loopcoder_reference.py``.

Coverage:
  - The reference gives the logits of the checkpoint's remote modeling code
    (FP32, a tiny random checkpoint, 24 tokens with an 8-token window) when
    the remote code runs one token at a time.
  - A multi-token call of the reference (a prefill) gives the logits of the
    same tokens run one at a time, so the prefill and the cached steps of
    the reference agree.
  - The reference has the ``model_loader`` contract of the plugin's golden
    generator: ``generate_three_way_reference_logits`` runs it in FP32 and in
    BF16 and returns logits of the expected shape, and the FP32 pass is the
    greedy decode of the reference.

Why one token at a time for the remote code: for a call with more than one
new token, the remote code reshapes the mixed loop-1 output without a head
transpose, and its loop-1 window keeps only the last ``loop_window_size``
prompt tokens. A call with one new token reaches neither, and is what the
vLLM model computes. The remote code also needs two changes to run with
transformers 5.17 (the version of the vLLM Neuron 0.32.0.1.3.0 image), which
this test makes only inside the test:

- Its rotary embedding reads ``ROPE_INIT_FUNCTIONS["default"]``, which
  transformers 5 does not have. ``default_rope_for_remote_code`` adds the
  transformers 4 definition while the model is built, and the test computes
  the non-persistent ``inv_freq`` buffer again after the load.
- Its model calls ``create_causal_mask`` with keyword names that
  transformers 5 renamed. The test passes the mask itself (the forward
  accepts a prepared mask dictionary), so that call does not run.

The tests read the remote code of the pinned revision through the checkpoint
metadata (about 1.5 MB), unless ``IQUESTLOOPCODER_CHECKPOINT_PATH`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/iquestloopcoder/test/unit/test_reference.py -v
"""

import contextlib
import json
import os
import shutil

import pytest
import torch

import loopcoder_reference as ref
from iquestloopcoder_test_utils import (
    metadata_path,
    read_raw_config,
    tiny_config,
    write_tiny_checkpoint,
)

NUM_TOKENS = 24

_REMOTE_MODEL_FILES = (
    "__init__.py",
    "configuration_iquestloopcoder.py",
    "modeling_iquestloopcoder.py",
)


def _default_rope_parameters(config, device=None, seq_len=None):
    """The default RoPE of transformers 4 (``_compute_default_rope_parameters``)."""
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    base = rope_parameters.get("rope_theta", getattr(config, "rope_theta", None))
    dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(
        device=device, dtype=torch.float
    )
    return 1.0 / (base ** (exponent / dim)), 1.0


@contextlib.contextmanager
def default_rope_for_remote_code():
    """Give ``ROPE_INIT_FUNCTIONS`` a ``"default"`` entry inside the context."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    added = "default" not in ROPE_INIT_FUNCTIONS
    if added:
        ROPE_INIT_FUNCTIONS["default"] = _default_rope_parameters
    try:
        yield
    finally:
        if added:
            ROPE_INIT_FUNCTIONS.pop("default", None)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    """A tiny random checkpoint with the remote config and modeling code."""
    source = metadata_path()
    model_dir = str(tmp_path_factory.mktemp("iquestloopcoder_reference"))
    write_tiny_checkpoint(model_dir, tiny_config())
    for name in _REMOTE_MODEL_FILES:
        shutil.copy(os.path.join(source, name), os.path.join(model_dir, name))
    config = read_raw_config(model_dir)
    config["auto_map"] = read_raw_config(source)["auto_map"]
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return model_dir


def _prompt() -> torch.Tensor:
    gen = torch.Generator().manual_seed(7)
    return torch.randint(3, tiny_config()["vocab_size"], (1, NUM_TOKENS), generator=gen)


def _reference_token_by_token(model, ids: torch.Tensor) -> torch.Tensor:
    cache = ref.LoopCoderCache()
    rows = []
    for t in range(ids.shape[1]):
        out = model(
            ids[:, t : t + 1], past_key_values=cache, cache_position=torch.tensor([t])
        )
        rows.append(out.logits[0, -1])
    return torch.stack(rows)


def test_reference_matches_remote_code_token_by_token(tiny_checkpoint):
    """The reference gives the logits of the remote code, one token at a time.

    The 24 tokens pass the 8-token window of the tiny checkpoint, so the
    window of the local cache is in effect for the later tokens.
    """
    from transformers import AutoModelForCausalLM

    with default_rope_for_remote_code():
        hf = AutoModelForCausalLM.from_pretrained(
            tiny_checkpoint,
            trust_remote_code=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        inv_freq, _ = _default_rope_parameters(hf.config)
    rotary = hf.model.rotary_emb
    rotary.inv_freq = inv_freq
    rotary.original_inv_freq = inv_freq

    ids = _prompt()
    past = None
    hf_rows = []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            # A mask of zeros: the new token sees every cached key. The remote
            # code cuts the local keys to its window itself.
            mask = {"full_attention": torch.zeros(1, 1, 1, t + 1)}
            out = hf(
                ids[:, t : t + 1],
                past_key_values=past,
                use_cache=True,
                cache_position=torch.tensor([t]),
                attention_mask=mask,
            )
            past = out.past_key_values
            hf_rows.append(out.logits[0, -1])
    hf_logits = torch.stack(hf_rows)

    model = ref.loopcoder_reference_loader(tiny_checkpoint, torch.float32)
    ref_logits = _reference_token_by_token(model, ids)
    assert hf_logits.abs().max() > 0.5
    torch.testing.assert_close(ref_logits, hf_logits, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_prefill_matches_token_by_token(tiny_checkpoint, dtype):
    """A prefill of the reference equals the same tokens run one at a time."""
    model = ref.loopcoder_reference_loader(tiny_checkpoint, dtype)
    ids = _prompt()
    prefill = model(ids, cache_position=torch.arange(ids.shape[1]), all_positions=True)
    assert prefill.logits.shape == (1, NUM_TOKENS, tiny_config()["vocab_size"])
    assert prefill.past_key_values.length == NUM_TOKENS
    stepwise = _reference_token_by_token(model, ids)
    if dtype == torch.float32:
        torch.testing.assert_close(prefill.logits[0], stepwise, rtol=1e-5, atol=1e-5)
    else:
        # BF16 rounds the two orders of the same sums differently.
        err = (prefill.logits[0].float() - stepwise.float()).abs().max()
        assert err <= 0.05 * stepwise.float().abs().max(), err


class _StubTokenizer:
    """The tokenizer calls of the golden generator, on fixed token ids."""

    def __init__(self, ids: torch.Tensor):
        self.ids = ids

    def __call__(self, prompts, return_tensors=None, padding=False, truncation=False):
        assert len(prompts) == 1
        return {"input_ids": self.ids}

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)


def test_reference_is_a_golden_model_loader(tiny_checkpoint):
    """The golden generator runs the reference as its ``model_loader``."""
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_three_way_reference_logits,
    )

    output_length = 6
    ids = _prompt()
    config = ref.ReferenceConfig.from_checkpoint(tiny_checkpoint)
    assert config.torch_dtype == torch.bfloat16
    goldens = generate_three_way_reference_logits(
        tiny_checkpoint,
        torch.bfloat16,
        output_length,
        ["the prompt"],
        _StubTokenizer(ids),
        config=config,
        model_loader=ref.loopcoder_reference_loader,
    )
    vocab = config.vocab_size
    assert goldens["input_ids"] == [ids.tolist()]
    fp32, bf16 = goldens["fp32_logits"][0], goldens["dtype_logits"][0]
    assert fp32.shape == bf16.shape == (output_length, 1, vocab)
    assert fp32.dtype == bf16.dtype == torch.float32
    assert torch.isfinite(bf16).all()

    # The FP32 pass is the greedy decode of the reference.
    model = ref.loopcoder_reference_loader(tiny_checkpoint, torch.float32)
    cache = ref.LoopCoderCache()
    out = model(ids, past_key_values=cache)
    for step in range(output_length):
        torch.testing.assert_close(fp32[step, 0], out.logits[0, -1], rtol=0, atol=0)
        token = out.logits[0, -1].argmax().view(1, 1)
        out = model(token, past_key_values=cache)
