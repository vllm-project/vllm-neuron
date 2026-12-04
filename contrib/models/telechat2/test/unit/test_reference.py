# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The torch reference of the tests against the checkpoint's remote code.

``test/telechat2_reference.py`` gives the goldens of the integration test. It
is a plain torch transcription of ``modeling_telechat2.py``, because the
remote code cannot run as a CPU reference as it is (see the docstring of the
reference). This test runs the remote code of the pinned revision in float32
on CPU, on a tiny random config, and checks:
  1. The full-sequence logits of the reference equal those of the remote code.
  2. The reference gives the same last-token logits through its KV cache
     (a prefill, then one decode step).
  3. The ``key_value`` split of the reference is the split of the remote code.

The remote code builds ``RotaryEmbedding`` with ``.cuda()`` and builds
``FlashSelfAttention``, whose constructor asserts that ``flash_attn`` and
``einops`` are installed. The test makes ``.cuda()`` a no-op and puts
sentinels in place of the two imports during construction only. With
``flash_attn=False`` the forward uses the eager attention path, and a sentinel
raises an error if it is called.

The remote code comes from ``TELECHAT2_35B_CHECKPOINT_PATH`` when it is set,
and otherwise from the Hugging Face Hub at the pinned revision (small files
only, no weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/telechat2/test/unit/test_reference.py -v
"""

import sys
from unittest.mock import patch

import pytest
import torch

import telechat2_reference as ref
import telechat2_test_utils as U

SEQ_LEN = 37


def _flash_unavailable(*args, **kwargs):
    raise AssertionError(
        "The remote code called the flash-attn path. Set flash_attn to False."
    )


@pytest.fixture(scope="module")
def remote_tiny_model():
    """Build the remote-code model on the tiny config, in float32 on CPU."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    source = U.get_small_files_dir()
    config_cls = get_class_from_dynamic_module(
        "configuration_telechat2.Telechat2Config", source
    )
    model_cls = get_class_from_dynamic_module(
        "modeling_telechat2.Telechat2ForCausalLM", source
    )
    raw = U.tiny_config_dict()
    for key in ("architectures", "auto_map", "transformers_version", "model_type"):
        raw.pop(key, None)
    config = config_cls(**raw)
    assert config.flash_attn is False, "The test needs the eager attention path"

    remote_module = sys.modules[model_cls.__module__]
    with (
        patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self),
        patch.object(remote_module, "flash_attn_unpadded_func", _flash_unavailable),
        patch.object(
            remote_module,
            "rearrange",
            getattr(remote_module, "rearrange", None) or _flash_unavailable,
        ),
    ):
        model = model_cls(config)
    model = model.float().eval()

    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            noise = torch.randn(param.shape, generator=generator)
            if name.endswith("layernorm.weight") or name.endswith("ln_f.weight"):
                param.copy_(1.0 + 0.1 * noise)
            else:
                param.copy_(0.05 * noise)
    return model


def _reference_of(model) -> ref.TeleChat2Reference:
    state = {k: v.detach() for k, v in model.state_dict().items()}
    cfg = ref.normalize_config(U.tiny_config_dict())
    return ref.TeleChat2Reference(cfg, state, torch.float32)


def _input_ids() -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    vocab = U.TINY_OVERRIDES["vocab_size"]
    return torch.randint(4, vocab, (1, SEQ_LEN), generator=generator)


def test_reference_matches_remote_code(remote_tiny_model):
    """Full-sequence float32 logits of the reference and the remote code."""
    input_ids = _input_ids()
    with torch.no_grad():
        expected = remote_tiny_model(
            input_ids, use_cache=False, return_dict=True
        ).logits.float()
    actual = _reference_of(remote_tiny_model)(input_ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_reference_kv_cache_matches_full_sequence(remote_tiny_model):
    """A prefill and one decode step give the remote code's last logits."""
    input_ids = _input_ids()
    with torch.no_grad():
        expected = remote_tiny_model(
            input_ids, use_cache=False, return_dict=True
        ).logits.float()
    reference = _reference_of(remote_tiny_model)
    prefix = reference(input_ids[:, :-1], use_cache=True)
    step = reference(
        input_ids[:, -1:],
        past_key_values=prefix.past_key_values,
        cache_position=torch.tensor([SEQ_LEN - 1]),
    )
    torch.testing.assert_close(
        step.logits[0, -1], expected[0, -1], rtol=1e-4, atol=1e-4
    )


def test_key_value_split_matches_remote_code(remote_tiny_model):
    """``split_key_value`` takes K, then V, from the rows of each KV head."""
    attn = remote_tiny_model.transformer.h[0].self_attention
    cfg = ref.normalize_config(U.tiny_config_dict())
    hidden = torch.randn(1, 5, cfg["hidden_size"])
    with torch.no_grad():
        mixed = attn.key_value(hidden.transpose(1, 0))  # [T, 1, kv * 2 * hd]
        mixed = mixed.view(5, 1, cfg["num_kv_heads"], 2 * cfg["head_dim"])
        k_remote, v_remote = attn.split_tensor_along_last_dim(mixed, 2)
        k_ref, v_ref = ref.split_key_value(
            mixed.reshape(5, -1), cfg["num_kv_heads"], cfg["head_dim"]
        )
    torch.testing.assert_close(k_ref, k_remote[:, 0].transpose(0, 1))
    torch.testing.assert_close(v_ref, v_remote[:, 0].transpose(0, 1))
