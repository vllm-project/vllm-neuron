# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""StableLM CPU component tests.

The references come from the HF transformers StableLM modules. The code under
``src/`` does not make a reference.

- Partial RoPE: the model rotates the Q and K channels of each head in the
  permuted kernel layout. The test compares the attention scores ``Q.K`` with
  the HF partial RoPE, for the prefill RoPE of ``src/model.py`` and for the
  decode RoPE of ``src/decode_attention.py``.
- LayerNorm: the LayerNorm of ``src/`` (weight and bias, fp32 statistics)
  against ``nn.LayerNorm``, on inputs with the large offset of a real
  residual stream.
- Attention prefill, attention prefill to decode, and the MLP in prefill and
  decode: three-way comparison (FP32 HF, BF16 HF, BF16 implementation) in CPU
  mode on random-weight checkpoints with head_dim 80 and rotary dim 20. The
  ``wide`` cases keep the widths of the real model and run at TP 1, so the
  prefill QKV projection, O projection and MLP run on 2 chunks each, as on
  device at TP 1. The ``tiny`` cases run at TP 2. In CPU mode every NKI op
  runs its torch fallback, and decode attention runs
  ``torch_attention_decode``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/stablelm/test/unit/test_components.py -v
"""

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from stablelm_test_utils import (
    HEAD_DIM,
    KERNEL_ROTARY_DIM,
    TINY_OVERRIDES,
    TINY_TP,
    WIDE_OVERRIDES,
    WIDE_TP,
    hf_rotary,
    load_hf_config,
    make_tiny_checkpoint,
    run_attention_prefill,
    run_attention_prefill_to_decode,
    run_mlp,
    src_module,
    write_pinned_config,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

SEED = 42

# name: (checkpoint overrides, TP size)
CHECKPOINTS = {
    "wide": (WIDE_OVERRIDES, WIDE_TP),
    "tiny": (TINY_OVERRIDES, TINY_TP),
}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict:
    """Make each random-weight checkpoint one time."""
    return {
        name: make_tiny_checkpoint(str(tmp_path_factory.mktemp(name)), overrides)
        for name, (overrides, _) in CHECKPOINTS.items()
    }


def _scores_with_hf_rope(checkpoint, q, k, positions, rotary_dim):
    """Return ``Q.K`` after the HF partial RoPE."""
    from transformers.models.stablelm.modeling_stablelm import (
        apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
    )

    cos_hf, sin_hf = hf_rotary(checkpoint)(q, positions.unsqueeze(0))
    q_rot, k_rot = hf_apply_rotary_pos_emb(
        q[..., :rotary_dim], k[..., :rotary_dim], cos_hf, sin_hf
    )
    q_hf = torch.cat((q_rot, q[..., rotary_dim:]), dim=-1)
    k_hf = torch.cat((k_rot, k[..., rotary_dim:]), dim=-1)
    return q_hf @ k_hf.transpose(-1, -2)


def test_permuted_rope_matches_hf_partial_rope(tmp_path):
    """Q.K with the permuted kernel-layout RoPE equals Q.K with the HF partial RoPE.

    Prefill applies ``apply_partial_rotary_pos_emb`` to ``[heads, T, d]``, and
    decode applies ``apply_rope_decode`` to ``[B, heads, S, d]`` with
    ``cos``/``sin`` in the kernel layout ``[rotary_half, B, S]``.
    """
    model_module = src_module("model")
    decode_module = src_module("decode_attention")
    checkpoint = write_pinned_config(str(tmp_path))
    cfg = src_module("config").StableLmConfig.from_configs(
        load_hf_config(checkpoint), NeuronConfig()
    )
    rotary_dim = cfg.rotary_dim

    torch.manual_seed(SEED)
    num_heads, seq_len = 4, 64
    # Positions far from 0 make a wrong frequency show up.
    positions = torch.arange(seq_len, dtype=torch.int64) * 61
    q = torch.randn(1, num_heads, seq_len, HEAD_DIM, dtype=torch.float32)
    k = torch.randn(1, num_heads, seq_len, HEAD_DIM, dtype=torch.float32)
    scores_hf = _scores_with_hf_rope(checkpoint, q, k, positions, rotary_dim)[0]

    perm = model_module.rotary_channel_permutation(
        HEAD_DIM, rotary_dim, KERNEL_ROTARY_DIM
    )
    cos, sin = model_module.StableLmRotaryEmbedding(cfg, KERNEL_ROTARY_DIM)(
        positions, device=torch.device("cpu"), dtype=torch.float32
    )
    assert cos.shape == (seq_len, KERNEL_ROTARY_DIM // 2)

    # Prefill RoPE, [heads, T, d].
    q_pre, k_pre = model_module.apply_partial_rotary_pos_emb(
        q[0][..., perm], k[0][..., perm], cos, sin
    )
    torch.testing.assert_close(
        q_pre @ k_pre.transpose(-1, -2), scores_hf, rtol=1e-4, atol=1e-4
    )

    # Decode RoPE: one token per request, B = seq_len requests.
    q_dec = q[0][..., perm].transpose(0, 1).unsqueeze(2)  # [B, heads, 1, d]
    k_dec = k[0][..., perm].transpose(0, 1).unsqueeze(2)
    cos_kernel = cos.t().unsqueeze(-1)  # [rotary_half, B, 1]
    sin_kernel = sin.t().unsqueeze(-1)
    q_dec, k_dec = decode_module.apply_rope_decode(q_dec, k_dec, cos_kernel, sin_kernel)
    q_dec = q_dec.squeeze(2).transpose(0, 1)  # [heads, B, d]
    k_dec = k_dec.squeeze(2).transpose(0, 1)
    torch.testing.assert_close(
        q_dec @ k_dec.transpose(-1, -2), scores_hf, rtol=1e-4, atol=1e-4
    )


def test_layer_norm_matches_torch():
    """The LayerNorm uses its weight, its bias and the eps, in fp32 statistics."""
    norm_cls = src_module("model").StableLmLayerNorm

    torch.manual_seed(SEED)
    hidden = 640
    ref = torch.nn.LayerNorm(hidden, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(1.0 + 0.1 * torch.randn(hidden))
        ref.bias.copy_(0.1 * torch.randn(hidden))
    norm = norm_cls(hidden, 1e-5, torch.float32)
    norm.load_state_dict(ref.state_dict())
    # A large common offset, as in the residual stream of the real model.
    x = 300.0 + 2.0 * torch.randn(16, hidden)
    torch.testing.assert_close(norm(x), ref(x), rtol=1e-4, atol=1e-4)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("name", list(CHECKPOINTS))
def test_attention_prefill(checkpoints, name: str):
    """Three-way: attention prefill of 256 tokens against HF."""
    tp_size = CHECKPOINTS[name][1]
    baseline, expected, actual = run_attention_prefill(
        checkpoints[name], tp_size, 256, SEED
    )
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"stablelm/attn_prefill_cpu/{name}/tp{tp_size}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("name", list(CHECKPOINTS))
def test_attention_prefill_to_decode(checkpoints, name: str):
    """Three-way: one decode step after a 256-token prefill, against HF."""
    tp_size = CHECKPOINTS[name][1]
    baseline, expected, actual = run_attention_prefill_to_decode(
        checkpoints[name], tp_size, 256, SEED
    )
    assert_close_three_way(
        baseline=[baseline],
        expected=[expected],
        actual=[actual],
        name=f"stablelm/attn_prefill_to_decode_cpu/{name}/tp{tp_size}",
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("name", list(CHECKPOINTS))
@pytest.mark.parametrize(
    "phase, num_tokens",
    [
        pytest.param("prefill", 256, id="prefill-256"),
        pytest.param("decode", 4, id="decode-bs4"),
    ],
)
def test_mlp(checkpoints, name: str, phase: str, num_tokens: int):
    """Three-way: the SwiGLU MLP for the prefill and the decode shape."""
    tp_size = CHECKPOINTS[name][1]
    baseline, expected, actual = run_mlp(
        checkpoints[name], tp_size, phase, num_tokens, SEED
    )
    assert_close_three_way(
        baseline=baseline,
        expected=expected,
        actual=actual,
        name=f"stablelm/mlp_cpu/{name}/{phase}{num_tokens}/tp{tp_size}",
    )
