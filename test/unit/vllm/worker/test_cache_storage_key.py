# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the runner tells cache allocations apart on every device.

In CPU compile mode the KV cache is on the meta device, where ``data_ptr()``
is 0 for every storage. No test here needs a Neuron device or a model.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_neuron.vllm.worker.neuron_cache_page_copy import cache_storage_key
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

NUM_BLOCKS = 4
PAGE_BYTES = 64
DEVICES = ["cpu", "meta"]


def _attention_spec(dtype: torch.dtype = torch.bfloat16) -> FullAttentionSpec:
    head_size = PAGE_BYTES // (2 * 4 * torch.empty((), dtype=dtype).element_size())
    return FullAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=head_size, dtype=dtype
    )


def _recurrent_spec() -> MambaSpec:
    return MambaSpec(
        block_size=4,
        shapes=((PAGE_BYTES // 2,),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
    )


def _buffer(device: str) -> torch.Tensor:
    return torch.zeros(NUM_BLOCKS * PAGE_BYTES, dtype=torch.int8, device=device)


def _runner(specs: dict, raw: dict) -> SimpleNamespace:
    """Return the part of a runner that the page-copy layout code reads."""
    kv_caches = {}
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            kv_caches[name] = [raw[name].view(torch.bfloat16)]
        else:
            shape = (2, NUM_BLOCKS, 1, spec.block_size, spec.head_size)
            typed = raw[name].view(spec.dtype).view(shape)
            kv_caches[name] = [typed[0], typed[1]]
    groups = [
        SimpleNamespace(layer_names=[name], kv_cache_spec=spec)
        for name, spec in specs.items()
    ]
    return SimpleNamespace(
        _kv_cache_config=SimpleNamespace(num_blocks=NUM_BLOCKS, kv_cache_groups=groups),
        _kv_cache_raw_tensors=raw,
        kv_caches=kv_caches,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_two_allocations_of_one_size_are_two_carriers(device):
    """A K/V tensor and a recurrent tensor of the same size have two layouts."""
    specs = {"attention": _attention_spec(), "recurrent": _recurrent_spec()}
    raw = {name: _buffer(device) for name in specs}

    layouts = NeuronModelRunnerV2._kv_cache_page_copy_layouts(_runner(specs, raw))

    assert [block_axis for _, block_axis, _ in layouts] == [1, 0]


@pytest.mark.parametrize("device", DEVICES)
def test_layers_of_one_allocation_share_one_carrier(device):
    """Two recurrent layers on one buffer stay one carrier with one span."""
    shared = _buffer(device)
    specs = {"first": _recurrent_spec(), "second": _recurrent_spec()}

    layouts = NeuronModelRunnerV2._kv_cache_page_copy_layouts(
        _runner(specs, dict.fromkeys(specs, shared))
    )

    assert [spans for _, _, spans in layouts] == [((0, NUM_BLOCKS * PAGE_BYTES),)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shared", [False, True])
def test_only_a_buffer_that_two_dtypes_share_needs_zeroing(device, shared):
    """Two separate buffers with one dtype each never need zeroing."""
    specs = {
        "bf16": _attention_spec(torch.bfloat16),
        "fp32": _attention_spec(torch.float32),
    }
    raw = {name: _buffer(device) for name in specs}
    if shared:
        raw["fp32"] = raw["bf16"]

    carriers = NeuronModelRunnerV2._zeroed_cache_carriers(specs, raw, {}, {})

    assert len(carriers) == int(shared)


class _CopyStarted(Exception):
    """The step found a carrier to zero and went on to the copy."""


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("zero_listed", [False, True])
def test_a_zero_only_step_mutates_only_the_listed_carriers(device, zero_listed):
    """A zero-only step skips a carrier that is not in the zero set."""
    carrier, other = _buffer(device), _buffer(device)

    def start_copy():
        raise _CopyStarted

    runner = SimpleNamespace(
        _kv_cache_config=SimpleNamespace(num_blocks=NUM_BLOCKS),
        _kv_cache_zero_storages={cache_storage_key(carrier if zero_listed else other)},
        _cached_kv_cache_page_copy_layouts=lambda: [(carrier, 0, ((0, 1),))],
        _drain_async_output_before_kv_copy=start_copy,
    )
    step = SimpleNamespace(kv_cache_block_copies=None, new_block_ids_to_zero=[1])

    expected = pytest.raises(_CopyStarted) if zero_listed else nullcontext()
    with expected:
        NeuronModelRunnerV2._apply_kv_cache_block_copies(runner, step)
