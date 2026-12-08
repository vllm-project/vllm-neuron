# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mamba-1 mixer and selective scan tests (CPU).

1. ``test_mixer_prefill_decode_matches_hf``: one mixer of the tiny checkpoint
   at TP 2, driven with the paged-cache metadata of the model runner. Two
   requests prefill in their own steps (right-padded, with pad slot -1), then
   decode three steps in one batch with a padding row. The output of each real
   token is checked three ways against the HF ``MambaMixer`` in FP32 and BF16;
   the output of each padding token is 0.
2. ``test_chunked_prefill_continues_the_state``: a prompt that prefills in two
   chunks gives the same outputs and the same stored state as one prefill.
3. ``test_selective_scan_kernel_simulator``: the nkilib selective scan kernel
   in the NKI simulator, with the dtypes that the mixer passes (BF16 ``x``,
   ``B`` and ``C``; FP32 ``dt``, ``A``, ``D`` and start state), against a
   float64 recurrence and the nkilib torch reference. The torch loop of
   ``src/selective_scan.py`` is replaced with a function that raises, so the
   test fails if the kernel does not run.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mamba/test/unit/test_components.py -v
"""

from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from mamba_test_utils import (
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
        "mixer.A_log": f"{p}.A_log",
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
            hidden, positions, {self.mixer.layer_name: meta}, max_query_len > 1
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

    config = src_module("config").MambaConfig.from_configs(
        AutoConfig.from_pretrained(checkpoint),
        NeuronConfig(on_device_sampling_config=None),
        torch_dtype=torch.bfloat16,
    )
    holder = nn.Module()
    holder.mixer = src_module("model").MambaMixer(config, LAYER)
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
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_mamba_mixer")))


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
def _hf_mixer(model, hidden: torch.Tensor) -> torch.Tensor:
    """Return the HF mixer output of one full sequence [T, H] as float32."""
    mixer = model.backbone.layers[LAYER].mixer
    dtype = next(mixer.parameters()).dtype
    return mixer(hidden.to(dtype).unsqueeze(0), cache_params=None)[0].float()


@pytest.mark.usefixtures("dist_cleanup")
def test_mixer_prefill_decode_matches_hf(executor, tiny_checkpoint):
    torch.manual_seed(0)
    prefill_lens, num_decode, bucket = [40, 23], 3, 64
    hidden = [torch.randn(n + num_decode, HIDDEN) for n in prefill_lens]
    blocks = [[2, 3, 4], [6, 7, 8]]

    got = [[], []]
    for i, n in enumerate(prefill_lens):
        out = _prefill(executor, hidden[i], blocks[i], 0, n, bucket)["out"]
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
    for i in range(2):
        actual = torch.cat(got[i]).float()
        assert_close_three_way(
            _hf_mixer(ref32, hidden[i]),
            _hf_mixer(ref16, hidden[i]),
            actual,
            name=f"mixer.request{i}",
        )


@pytest.mark.usefixtures("dist_cleanup")
def test_chunked_prefill_continues_the_state(executor):
    torch.manual_seed(1)
    total, first, bucket = 90, 48, 64
    hidden = torch.randn(total, HIDDEN)

    whole = _prefill(executor, hidden, [9, 10, 11], 0, total, 96)
    part1 = _prefill(executor, hidden, [12, 13, 14], 0, first, bucket)
    part2 = _prefill(executor, hidden, [12, 13, 14], first, total - first, bucket)

    out = torch.cat([part1["out"][:first], part2["out"][: total - first]])
    torch.testing.assert_close(out, whole["out"][:total], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(part2["ssm"], whole["ssm"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(part2["conv"], whole["conv"], rtol=1e-4, atol=1e-5)


def _forbidden_torch_scan(*args, **kwargs):
    raise RuntimeError(
        "The torch selective scan ran. With NKI_SIMULATOR=1 the kernel must run."
    )


def _scan_float64(x, dt, A, B, C, D, h0):
    x, dt, A, B, C, D, h0 = (t.double() for t in (x, dt, A, B, C, D, h0))
    state, ys = h0, []
    for t in range(x.shape[-1]):
        decay = torch.exp(dt[:, :, t, None] * A[None])
        state = (
            decay * state + (dt[:, :, t] * x[:, :, t])[:, :, None] * B[:, None, :, t]
        )
        ys.append(torch.einsum("bcn,bn->bc", state, C[:, :, t]))
    return torch.stack(ys, dim=-1) + D[None, :, None] * x, state


@pytest.mark.parametrize("length", [1, 32])
def test_selective_scan_kernel_simulator(monkeypatch, length: int):
    from nkilib.experimental.scan.selective_scan_torch import selective_scan_torch_ref

    scan = src_module("selective_scan")
    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(scan, "selective_scan_torch", _forbidden_torch_scan)

    torch.manual_seed(42)
    batch, channels, state_size = 2, 256, 16
    x = torch.randn(batch, channels, length).bfloat16()
    dt = torch.nn.functional.softplus(torch.randn(batch, channels, length) - 2.0)
    A = -torch.exp(torch.randn(channels, state_size) * 0.5)
    B = torch.randn(batch, state_size, length).bfloat16()
    C = torch.randn(batch, state_size, length).bfloat16()
    D = torch.randn(channels)
    h0 = torch.randn(batch, channels, state_size) * 0.1

    assert scan.can_use_kernel(x, A, B)
    y, final_state = scan.selective_scan(x, dt, A, B, C, D=D, initial_state=h0)
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    assert final_state.shape == h0.shape and final_state.dtype == torch.float32

    base_y, base_state = _scan_float64(x, dt, A, B, C, D, h0)
    ref = selective_scan_torch_ref(x, dt, A, B, C, D, h0)
    assert_close_three_way(
        base_y.float(), ref["y"].bfloat16().float(), y.float(), name="scan.y"
    )
    assert_close_three_way(
        base_state.float(),
        ref["final_state"].float(),
        final_state,
        name="scan.final_state",
    )
