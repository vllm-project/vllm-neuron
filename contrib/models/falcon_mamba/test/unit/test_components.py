# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FalconMamba mixer, scan and numerics tests (CPU).

1. ``test_mixer_prefill_decode_matches_hf``: one mixer of the tiny checkpoint
   at TP 2, driven with the paged-cache metadata of the model runner. Two
   requests prefill in their own steps (right-padded, with pad slot -1), then
   decode three steps in one batch with a padding row. The HF
   ``FalconMambaMixer`` runs the same steps through its cache (one prefill,
   then one decode step for each token). The output of each real token must
   be at least as close to the HF BF16 mixer as the HF BF16 mixer is to the
   HF FP32 mixer, and must pass the three-way check against both; the output
   of each padding token is 0.
2. ``test_chunked_prefill_continues_the_state``: a prompt that prefills in two
   chunks gives the same outputs and the same stored state as one prefill.
3. ``test_linear_scan_kernel_simulator``: the nkilib linear scan kernel in the
   NKI simulator, against a float64 recurrence and the torch loop of
   ``src/mamba_ops.py``. The torch loop is replaced with a function that
   raises in the kernel call, so the test fails if the kernel does not run.
4. ``test_exp_nonpositive`` and ``test_time_step_softplus``: the float32
   decay and softplus of ``src/mamba_ops.py`` against float64 references.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/falcon_mamba/test/unit/test_components.py -v
"""

from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from falcon_mamba_test_utils import (
    BLOCK_SIZE,
    COLLECT_TIMEOUT_S,
    TINY_OVERRIDES,
    TINY_TP,
    layer_metadata,
    load_reference_model,
    make_tiny_checkpoint,
    prefill_positions,
    prefill_slots,
)

LAYER = 1
NUM_BLOCKS = 16
HIDDEN = TINY_OVERRIDES["hidden_size"]


def _mixer_mappings(layer_idx: int) -> dict[str, str]:
    p = f"backbone.layers.{layer_idx}.mixer"
    return {
        "mixer.in_proj_weight": f"{p}.in_proj.weight",
        "mixer.conv1d_weight": f"{p}.conv1d.weight",
        "mixer.conv1d_bias": f"{p}.conv1d.bias",
        "mixer.x_proj.weight": f"{p}.x_proj.weight",
        "mixer.dt_proj_weight": f"{p}.dt_proj.weight",
        "mixer.dt_proj_bias": f"{p}.dt_proj.bias",
        "mixer.A": f"{p}.A_log",
        "mixer.D": f"{p}.D",
        "mixer.out_proj.weight": f"{p}.out_proj.weight",
    }


class _MixerHarness(nn.Module):
    """Own the paged state cache of one mixer and run one runner step."""

    def __init__(self, mixer: nn.Module):
        super().__init__()
        sc = src_module("state_cache")
        self.mixer = mixer
        shape = (NUM_BLOCKS, mixer.cache_heads, BLOCK_SIZE, sc.STATE_HEAD_SIZE)
        mixer.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
        mixer.v_cache = torch.zeros(shape, dtype=torch.bfloat16)

    def forward(self, hidden, positions, slot_mapping, block_table, max_query_len):
        sc = src_module("state_cache")
        meta = layer_metadata(max_query_len, slot_mapping, block_table)
        out = self.mixer(
            hidden.to(torch.bfloat16),
            positions,
            {self.mixer.layer_name: meta},
            max_query_len > 1,
        )
        blocks = sc.state_block_ids(block_table, NUM_BLOCKS)
        m = self.mixer
        ssm, conv = sc.read_state(
            m.k_cache,
            m.v_cache,
            blocks,
            m.channels_per_rank,
            m.state_size,
            m.conv_kernel,
        )
        return out, ssm, conv


def _load_mixer(checkpoint: str) -> nn.Module:
    """MPExecutor ``model_load``: one mixer of the tiny checkpoint, loaded on CPU."""
    import torch.distributed as dist
    from transformers import AutoConfig

    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    config = src_module("config").FalconMambaConfig.from_configs(
        AutoConfig.from_pretrained(checkpoint),
        NeuronConfig(on_device_sampling_config=None),
        torch_dtype=torch.bfloat16,
    )
    holder = nn.Module()
    holder.mixer = src_module("model").FalconMambaMixer(config, LAYER)
    result = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        dist.get_rank(), dist.get_world_size(), holder, _mixer_mappings(LAYER), "cpu"
    )
    params = dict(holder.named_parameters())
    state = {k: v.to(params[k].dtype) for k, v in result.state_dict.items()}
    missing, unexpected = holder.load_state_dict(state, strict=False, assign=True)
    assert not missing and not unexpected, (missing, unexpected)
    return _MixerHarness(holder.mixer)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_falcon_mixer")))


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    from vllm_neuron.utils.executor import MPExecutor

    return MPExecutor(
        world_size=TINY_TP,
        model_load=partial(_load_mixer, checkpoint=tiny_checkpoint),
        device="cpu",
    )


def _step(executor, *args) -> dict:
    """Run one step on every rank, check that the ranks agree, return rank 0."""
    executor.dispatch(*args)
    outputs = executor.collect(timeout=COLLECT_TIMEOUT_S)
    first = dict(zip(("out", "ssm", "conv"), outputs[0], strict=True))
    for other in outputs[1:]:
        # The all-reduces give each rank the same mixer output.
        torch.testing.assert_close(other[0], first["out"], rtol=0, atol=0)
    return first


def _prefill(executor, hidden, blocks, start, num_real, bucket):
    padded = torch.zeros(bucket, HIDDEN)
    padded[:num_real] = hidden[start : start + num_real]
    table = torch.tensor([blocks], dtype=torch.int32)
    return _step(
        executor,
        padded,
        prefill_positions(start, num_real, bucket),
        prefill_slots(blocks, start, num_real, bucket),
        table,
        bucket,
    )


@torch.no_grad()
def _hf_mixer(model, hidden: torch.Tensor, num_prefill: int) -> torch.Tensor:
    """Return the HF mixer output [T, H] as float32, through the HF cache.

    The first ``num_prefill`` tokens run as one prefill. Each later token runs
    as one decode step.
    """
    from transformers import DynamicCache

    mixer = model.backbone.layers[LAYER].mixer
    dtype = next(mixer.parameters()).dtype
    cache = DynamicCache(config=model.config)
    x = hidden.to(dtype).unsqueeze(0)
    outs = [mixer(x[:, :num_prefill], cache_params=cache)]
    for t in range(num_prefill, hidden.shape[0]):
        outs.append(mixer(x[:, t : t + 1], cache_params=cache))
    return torch.cat(outs, dim=1)[0].float()


@pytest.mark.usefixtures("dist_cleanup")
def test_mixer_prefill_decode_matches_hf(executor, tiny_checkpoint):
    torch.manual_seed(0)
    prefill_lens, num_decode, bucket = [40, 23], 3, 64
    # Inputs in BF16 values, as the norm before the mixer gives them.
    hidden = [
        torch.randn(n + num_decode, HIDDEN).bfloat16().float() for n in prefill_lens
    ]
    blocks = [[2, 3, 4], [6, 7, 8]]

    got = [[], []]
    for i, n in enumerate(prefill_lens):
        out = _prefill(executor, hidden[i], blocks[i], 0, n, bucket)["out"]
        assert out.dtype == torch.bfloat16
        assert out[n:].abs().max() == 0, "a padding token has a nonzero output"
        got[i].append(out[:n])
    # Decode rows: request 0, a padding row, request 1.
    table = torch.tensor([blocks[0], [-1, -1, -1], blocks[1]], dtype=torch.int32)
    for step in range(num_decode):
        pos = [prefill_lens[0] + step, 0, prefill_lens[1] + step]
        slots = [
            blocks[0][pos[0] // BLOCK_SIZE] * BLOCK_SIZE + pos[0] % BLOCK_SIZE,
            -1,
            blocks[1][pos[2] // BLOCK_SIZE] * BLOCK_SIZE + pos[2] % BLOCK_SIZE,
        ]
        x = torch.stack(
            [
                hidden[0][pos[0]],
                torch.randn(HIDDEN),
                hidden[1][pos[2]],
            ]
        )
        out = _step(
            executor,
            x,
            torch.tensor(pos, dtype=torch.int32),
            torch.tensor(slots, dtype=torch.int64),
            table,
            1,
        )["out"]
        got[0].append(out[0:1])
        got[1].append(out[2:3])

    ref32 = load_reference_model(tiny_checkpoint, torch.float32)
    ref16 = load_reference_model(tiny_checkpoint, torch.bfloat16)
    for i, n in enumerate(prefill_lens):
        actual = torch.cat(got[i]).float()
        fp32 = _hf_mixer(ref32, hidden[i], n)
        bf16 = _hf_mixer(ref16, hidden[i], n)
        assert_close_three_way(fp32, bf16, actual, name=f"mixer.request{i}")
        # The mixer rounds where the HF BF16 mixer rounds, so it is at least as
        # close to the HF BF16 mixer as the HF BF16 mixer is to FP32.
        to_bf16 = (actual - bf16).abs().max().item()
        bf16_to_fp32 = (bf16 - fp32).abs().max().item()
        print(f"request {i}: |mixer - hf_bf16| {to_bf16:.5f}, ", end="")
        print(f"|hf_bf16 - hf_fp32| {bf16_to_fp32:.5f}")
        assert to_bf16 <= bf16_to_fp32, (
            f"request {i}: the mixer is {to_bf16:.5f} from the HF BF16 mixer, "
            f"more than the HF BF16 error {bf16_to_fp32:.5f}."
        )


@pytest.mark.usefixtures("dist_cleanup")
def test_chunked_prefill_continues_the_state(executor):
    torch.manual_seed(1)
    total, first, bucket = 90, 48, 64
    hidden = torch.randn(total, HIDDEN).bfloat16().float()

    whole = _prefill(executor, hidden, [9, 10, 11], 0, total, 96)
    part1 = _prefill(executor, hidden, [12, 13, 14], 0, first, bucket)
    part2 = _prefill(executor, hidden, [12, 13, 14], first, total - first, bucket)

    out = torch.cat([part1["out"][:first], part2["out"][: total - first]]).float()
    torch.testing.assert_close(out, whole["out"][:total].float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(part2["ssm"], whole["ssm"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(part2["conv"], whole["conv"], rtol=0, atol=0)


def _forbidden_torch_recurrence(*args, **kwargs):
    raise RuntimeError(
        "The torch recurrence ran. With NKI_SIMULATOR=1 the kernel must run."
    )


@pytest.mark.parametrize("length", [2, 40])
def test_linear_scan_kernel_simulator(monkeypatch, length: int):
    ops = src_module("mamba_ops")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

    torch.manual_seed(42)
    batch, rows = 1, 16 * 128
    x = torch.randn(batch, 128, length).bfloat16()
    dt = torch.nn.functional.softplus(torch.randn(batch, 128, length) - 4.0)
    A = -torch.arange(1, 17, dtype=torch.float32).expand(128, 16).contiguous()
    B = torch.randn(batch, 16, length).bfloat16()
    decay, data = ops.scan_operands(x, dt, A, B)
    decay = decay.reshape(batch, rows, length)
    data = data.reshape(batch, rows, length)
    initial = torch.randn(batch, rows, 1) * 0.1

    torch_states, torch_final = ops.linear_recurrence_torch(decay, data, initial)
    assert ops.can_use_kernel(decay)
    monkeypatch.setattr(ops, "linear_recurrence_torch", _forbidden_torch_recurrence)
    states, final = ops.linear_recurrence(decay, data, initial)
    assert states.shape == decay.shape and states.dtype == torch.float32
    assert final.shape == initial.shape and final.dtype == torch.float32

    state = initial[..., 0].double()
    ref = []
    for t in range(length):
        state = decay[..., t].double() * state + data[..., t].double()
        ref.append(state)
    ref = torch.stack(ref, dim=-1)
    for got in (states, torch_states):
        torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        final[..., 0].double(), ref[..., -1], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(torch_final, final, rtol=1e-6, atol=1e-7)


def test_exp_nonpositive():
    ops = src_module("mamba_ops")
    z = -torch.logspace(-8, 1.5, 4000, dtype=torch.float64)
    got = ops.exp_nonpositive(z.float()).double()
    # The absolute error stays at float32 rounding over the whole range.
    assert (got - torch.exp(z)).abs().max().item() < 2e-7
    assert ops.exp_nonpositive(torch.zeros(3)).tolist() == [1.0, 1.0, 1.0]


def test_time_step_softplus():
    ops = src_module("mamba_ops")
    x = torch.linspace(-20.0, 30.0, 5001, dtype=torch.float64)
    want = torch.nn.functional.softplus(x)
    got = ops.time_step_softplus(x.float())
    assert got.dtype == torch.float32
    rel = ((got.double() - want).abs() / want).max().item()
    assert rel < 2e-6, f"relative softplus error {rel:.3e}"
