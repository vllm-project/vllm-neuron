# SPDX-License-Identifier: Apache-2.0
"""CPU checks of bucket_check (the prefill buckets of vllm-project/vllm-neuron#338). No device.
Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

import logging
from types import SimpleNamespace

import pytest

from qwen4_exp_neuron import ARCHITECTURES, MOE_ARCHITECTURES
from qwen4_exp_neuron import bucket_check as BC

OURS = ARCHITECTURES + MOE_ARCHITECTURES
BUGGY = "    f_len = min(128, total_tokens // 16)\n    row_offsets = cumulative_blocks_per_expert * (block_size // f_len)\n"


def _kernel_flow_with_inexact_offset(t: int) -> bool:
    """The rule written from vllm-neuron's code (#338): the kernel flow runs when T % f_len == 0 and
    (T // f_len) % 16 == 0 (``_can_use_indexed_flatten_kernel``), and its offsets are exact only when f_len divides
    the block size 128."""
    f = min(128, t // 16)
    if f == 0:
        return False
    return t % f == 0 and (t // f) % 16 == 0 and 128 % f != 0


def test_bad_buckets_match_the_kernel_rule():
    ts = list(range(16, 8193))
    assert BC.bad_buckets(ts) == [t for t in ts if _kernel_flow_with_inexact_offset(t)]


def test_bad_buckets_examples():
    assert BC.bad_buckets([128, 256, 512, 1024, 2048, 4096, 8192, 3072, 2560, 1000]) == []
    assert BC.bad_buckets([384, 768, 1024, 1536, 1792, 2048]) == [384, 768, 1536, 1792]


def test_installed_vllm_neuron_is_affected():
    assert BC.affected()


@pytest.mark.parametrize("arch", OURS)
@pytest.mark.parametrize("buckets", [[128, 256, 512, 1024, 1536, 2048], [1792], [128, 768]])
def test_refuses_bad_bucket_for_this_model(arch, buckets):
    with pytest.raises(ValueError, match="issues/338") as e:
        BC.check(buckets, [arch], OURS, source=BUGGY)
    assert str(BC.bad_buckets(buckets)) in str(e.value)


@pytest.mark.parametrize("buckets", [[128, 256, 512, 1024, 2048], [1024], [256, 1024], [2048, 4096, 6144]])
def test_accepts_good_buckets(buckets):
    BC.check(buckets, ["Qwen4ExpForCausalLM"], OURS, source=BUGGY)


def test_other_models_not_checked():
    BC.check([1536], ["LlamaForCausalLM"], OURS, source=BUGGY)
    BC.check([1536], None, OURS, source=BUGGY)


def test_changed_vllm_neuron_turns_the_check_off(caplog):
    fixed = BUGGY.replace("min(128, total_tokens // 16)", "min(128, q & -q)")
    with caplog.at_level(logging.WARNING, logger=BC.__name__):
        BC.check([1536], ["Qwen4ExpForCausalLM"], OURS, source=fixed)
    assert "not refused" in caplog.text


def _runner_cls():
    calls = []

    class Runner:
        def __init__(self, buckets, arch):
            self.num_batched_tokens_buckets = buckets
            self.vllm_config = SimpleNamespace(model_config=SimpleNamespace(architectures=[arch]))

        def load_model(self):
            calls.append(True)
            return "loaded"

    return Runner, calls


def test_wrapped_load_model_refuses_before_loading(monkeypatch):
    monkeypatch.setattr(BC, "affected", lambda source=None: True)
    Runner, calls = _runner_cls()
    BC._wrap(Runner, OURS)
    BC._wrap(Runner, OURS)  # wraps once
    with pytest.raises(ValueError, match="1536"):
        Runner([128, 1024, 1536, 2048], "Qwen4MoeForCausalLM").load_model()
    assert calls == []
    assert Runner([128, 256, 512, 1024, 2048], "Qwen4MoeForCausalLM").load_model() == "loaded"
    assert Runner([1536], "LlamaForCausalLM").load_model() == "loaded"
    assert calls == [True, True]


def test_buckets_from_neuron_config():
    r = SimpleNamespace(neuron_config=SimpleNamespace(num_batched_tokens_buckets=(512, 1536)))
    assert BC._buckets_of(r) == [512, 1536]


def test_install_wraps_the_v2_runner(monkeypatch):
    from vllm_neuron.vllm.worker import neuron_model_runner_v2 as R

    monkeypatch.setattr(R.NeuronModelRunnerV2, "load_model", R.NeuronModelRunnerV2.load_model)
    monkeypatch.setattr(BC, "_INSTALLED", [])
    BC.install(OURS)
    assert getattr(R.NeuronModelRunnerV2.load_model, "_qwen4_exp_bucket_check", False)
