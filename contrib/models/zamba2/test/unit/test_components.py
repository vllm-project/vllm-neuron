# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The Zamba2 Mamba2 mixer against the HF ``Zamba2MambaMixer`` (CPU, FP32).

One mixer of the tiny geometry at TP 1, built in FP32 so that the test checks
the logic (projection layout, the conv and its state, the time step, the SSD
scan, the gated norm, the state blocks) to FP32 rounding. The weights come
from an HF mixer through the loaders of ``src/``. The HF mixer runs with its
own cache: a prefill, then one decode step at a time.

- Two right-padded prefills (37 and 61 real tokens in a 128-token bucket),
  each with its own state block.
- Three batched decode steps of both requests and a padding row.
- A decode token at position 0 on a block with a stale state gives the same
  output as on a zero block.
- The time-step softplus against an FP64 softplus over time steps from 1e-6
  to 30, and its BF16 rounding against the BF16 softplus of torch, which is
  the rounding of the HF reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zamba2/test/unit/test_components.py -v
"""

import pytest
import torch

from _local_src import src_module
from zamba2_test_utils import BLOCK_SIZE, layer_metadata, prefill_slots, tiny_hf_config

BUCKET = 128
PROMPTS = {"a": (37, 3), "b": (61, 5)}  # name: (real tokens, state block)
DECODE_STEPS = 3


class _FakeTPGroup:
    world_size = 1
    rank_in_group = 0
    device_group = None


@pytest.fixture(scope="module")
def mixers():
    """Return the HF mixer and the src mixer with the same FP32 weights."""
    from transformers.models.zamba2.modeling_zamba2 import Zamba2MambaMixer

    from vllm_neuron.utils.weight_loader import get_weight_loader

    model_mod = src_module("model")
    hf_config = tiny_hf_config()
    torch.manual_seed(0)
    hf = Zamba2MambaMixer(hf_config, layer_idx=0).float().eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name == "norm.weight" or name == "D":
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name == "dt_bias":
                dt = torch.exp(torch.rand_like(p) * (-2.3 + 6.9) - 6.9)
                p.copy_(dt + torch.log(-torch.expm1(-dt)))
            elif name != "A_log":
                p.normal_(0.0, 0.1)

    config = src_module("config").Zamba2Config.from_configs(hf_config)
    config.torch_dtype = torch.float32
    original = model_mod.get_tp_group
    model_mod.get_tp_group = _FakeTPGroup
    try:
        mixer = model_mod.Zamba2Mamba2Mixer(config, layer_idx=0)
    finally:
        model_mod.get_tp_group = original
    keys = {
        "in_proj_weight": "in_proj.weight",
        "conv_weight": "conv1d.weight",
        "conv_bias": "conv1d.bias",
        "A_log": "A_log",
        "D": "D",
        "dt_bias": "dt_bias",
        "norm_weight": "norm.weight",
        "out_proj_weight": "out_proj.weight",
    }
    hf_params = dict(hf.named_parameters())

    class _Slice:
        def __init__(self, t):
            self.t = t

        def __getitem__(self, key):
            return self.t[key]

        def get_shape(self):
            return self.t.shape

    with torch.no_grad():
        for name, key in keys.items():
            param = getattr(mixer, name)
            value = get_weight_loader(param).load([_Slice(hf_params[key].detach())], 0)
            param.data = value.to(param.dtype).contiguous()
    heads = config.num_key_value_heads
    mixer.k_cache = torch.zeros(8, heads, BLOCK_SIZE, 256)
    mixer.v_cache = torch.zeros(8, heads, BLOCK_SIZE, 256)
    return hf, mixer, hf_config


def _meta(mixer, max_query_len, slots, table):
    return {mixer.cache_name: layer_metadata(max_query_len, slots, table)}


def _close(got, want, name):
    err = (got - want).abs().max().item()
    bound = 1e-4 * want.abs().max().item()
    assert err <= bound, f"{name}: max error {err:.3e} > {bound:.3e}"


@torch.no_grad()
def test_mixer_matches_hf_prefill_and_decode(mixers):
    from transformers import DynamicCache

    hf, mixer, hf_config = mixers
    hidden = hf_config.hidden_size
    gen = torch.Generator().manual_seed(1)
    inputs = {
        k: torch.randn(n + DECODE_STEPS, hidden, generator=gen)
        for k, (n, _) in PROMPTS.items()
    }

    hf_out, caches = {}, {}
    for key, (n, _) in PROMPTS.items():
        caches[key] = DynamicCache(config=hf_config)
        steps = [hf(inputs[key][None, :n], cache_params=caches[key])[0]]
        for s in range(DECODE_STEPS):
            row = inputs[key][None, n + s : n + s + 1]
            steps.append(hf(row, cache_params=caches[key])[0])
        hf_out[key] = steps

    # Prefill: one request per step, right-padded to the bucket.
    for key, (n, block) in PROMPTS.items():
        x = torch.randn(BUCKET, hidden, generator=gen)
        x[:n] = inputs[key][:n]
        slots = prefill_slots([block], n, BUCKET)
        table = torch.tensor([[block, -1]])
        positions = torch.arange(BUCKET, dtype=torch.int32)
        out = mixer(x, positions, _meta(mixer, BUCKET, slots, table), True)
        _close(out[:n], hf_out[key][0], f"prefill {key}")

    # Decode: both requests and a padding row in one batch.
    (na, ba), (nb, bb) = PROMPTS["a"], PROMPTS["b"]
    table = torch.tensor([[ba, -1], [bb, -1], [-1, -1]])
    for s in range(DECODE_STEPS):
        x = torch.randn(3, hidden, generator=gen)
        x[0] = inputs["a"][na + s]
        x[1] = inputs["b"][nb + s]
        positions = torch.tensor([na + s, nb + s, 0], dtype=torch.int32)
        slots = torch.tensor([ba * BLOCK_SIZE + na + s, bb * BLOCK_SIZE + nb + s, -1])
        out = mixer(x, positions, _meta(mixer, 1, slots, table), False)
        _close(out[0], hf_out["a"][s + 1][0], f"decode a step {s}")
        _close(out[1], hf_out["b"][s + 1][0], f"decode b step {s}")


@torch.no_grad()
def test_decode_at_position_zero_starts_from_zero(mixers):
    """A new request on a block with a stale state does not read that state."""
    _, mixer, hf_config = mixers
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(1, hf_config.hidden_size, generator=gen)
    stale_block, fresh_block = 3, 6
    mixer.k_cache[stale_block].normal_()
    mixer.v_cache[stale_block].normal_()
    mixer.k_cache[fresh_block].zero_()
    mixer.v_cache[fresh_block].zero_()
    positions = torch.tensor([0], dtype=torch.int32)
    outs = []
    for block in (stale_block, fresh_block):
        table = torch.tensor([[block, -1]])
        slots = torch.tensor([block * BLOCK_SIZE])
        outs.append(mixer(x, positions, _meta(mixer, 1, slots, table), False))
    # Both start from zero: the same output, and the same state written.
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(mixer.k_cache[stale_block], mixer.k_cache[fresh_block])
    assert torch.equal(mixer.v_cache[stale_block], mixer.v_cache[fresh_block])


def test_time_step_softplus():
    """The time-step softplus keeps FP32 accuracy for a small time step.

    The inputs span time steps from 1e-6 to 30, and the Zamba2 range 1e-3 to
    0.1 in the BF16 inputs of the mixer. Rounded to BF16, the result is the
    BF16 softplus of torch (the HF reference) to within one BF16 ULP.
    """
    ssm = src_module("mamba2_ssm")
    dt = torch.logspace(-6, 0, 2001, dtype=torch.float64)
    x = torch.cat(
        [torch.log(torch.expm1(dt)), torch.linspace(-20.0, 30.0, 501).double()]
    )
    want = torch.nn.functional.softplus(x)
    got = ssm.time_step_softplus(x.float())
    assert got.dtype == torch.float32
    rel = ((got.double() - want).abs() / want).max().item()
    assert rel <= 4e-6, f"relative error {rel:.3e} > 4e-6"

    gen = torch.Generator().manual_seed(3)
    dt_bf16 = torch.exp(torch.rand(4096, generator=gen) * (-2.3 + 6.9) - 6.9)
    xb = torch.log(torch.expm1(dt_bf16)).to(torch.bfloat16)
    xb = xb + (0.1 * torch.randn(4096, generator=gen)).to(torch.bfloat16)
    got_bf16 = ssm.time_step_softplus(xb).to(torch.bfloat16).float()
    want_bf16 = torch.nn.functional.softplus(xb).float()
    ulp = ((got_bf16 - want_bf16).abs() / want_bf16).max().item()
    assert ulp <= 2.0**-7, f"BF16 time step differs by {ulp:.3e} > one BF16 ULP"


def test_golden_generator_runs_hf_zamba2(tmp_path):
    """The golden generator of the integration test runs HF Zamba2 as it is.

    ``get_cached_reference_goldens`` loads the reference with ``init_hf_model``
    (SDPA attention) and steps it with ``past_key_values``. On the tiny
    checkpoint, its FP32 greedy logits match the cached-decode reference of
    ``zamba2_test_utils`` (eager attention), and its BF16 teacher-forced
    logits match the same reference stepped on the same BF16 model.
    """
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_reference_logits,
        generate_teacher_forced_logits,
    )
    from vllm_neuron.accuracy.goldens.reference_model import init_hf_model

    from zamba2_test_utils import (
        hf_teacher_forced_logits,
        load_reference_model,
        make_tiny_checkpoint,
    )

    checkpoint = make_tiny_checkpoint(str(tmp_path / "tiny"))
    prompt = [1, 17, 99, 250, 301, 44, 7, 400, 12]
    ids = torch.tensor([prompt])
    fp32 = generate_reference_logits(
        init_hf_model(checkpoint, torch.float32), ids, 6
    )  # [6, 1, vocab]
    tokens = fp32.argmax(dim=2)  # [6, 1]
    bf16 = generate_teacher_forced_logits(
        init_hf_model(checkpoint, torch.bfloat16), ids, tokens
    )
    teacher = tokens[:, 0].tolist()
    want_fp32 = hf_teacher_forced_logits(
        load_reference_model(checkpoint, torch.float32), prompt, teacher
    )
    # The same BF16 model, stepped by the test helper: SDPA and eager
    # attention round differently in BF16, so the loaders must be the same.
    want_bf16 = hf_teacher_forced_logits(
        init_hf_model(checkpoint, torch.bfloat16), prompt, teacher
    )
    torch.testing.assert_close(fp32[:, 0].float(), want_fp32, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(bf16[:, 0].float(), want_bf16, rtol=0, atol=0)
