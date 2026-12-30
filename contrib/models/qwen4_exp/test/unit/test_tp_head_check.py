# SPDX-License-Identifier: Apache-2.0
"""CPU checks of platform_compat change 10 (vLLM's head-count check at TP 32; any TP size that the heads do not divide). No device.
Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0."""

from types import SimpleNamespace

import pytest
from vllm.config.model import ModelConfig

from qwen4_exp_neuron import platform_compat as PC


def _config(arch, heads):
    return SimpleNamespace(architectures=[arch], model_arch_config=SimpleNamespace(total_num_attention_heads=heads))


@pytest.fixture
def seen(monkeypatch):
    """Replace the original check by a stub that records the head count it sees, then apply the change."""
    heads = []

    def stub(self, parallel_config):
        heads.append(self.model_arch_config.total_num_attention_heads)

    monkeypatch.setattr(ModelConfig, "verify_with_parallel_config", stub)
    PC._patch_tp_head_check()
    return heads


def _verify(cfg, tp):
    ModelConfig.verify_with_parallel_config(cfg, SimpleNamespace(tensor_parallel_size=tp))


@pytest.mark.parametrize("arch", ["Qwen4ExpForCausalLM", "Qwen4ExpMTP", "Qwen4MoeForCausalLM"])
def test_pads_heads_for_this_model(seen, arch):
    cfg = _config(arch, 24)
    _verify(cfg, 16)
    _verify(cfg, 32)
    assert seen == [32, 32]
    assert cfg.model_arch_config.total_num_attention_heads == 24  # the real config is not changed


def test_divisible_heads_pass_unchanged(seen):
    cfg = _config("Qwen4ExpForCausalLM", 32)
    _verify(cfg, 8)
    _verify(cfg, 32)
    assert seen == [32, 32]


def test_other_models_are_not_changed(seen):
    _verify(_config("LlamaForCausalLM", 24), 16)
    assert seen == [24]


def test_applies_once(seen):
    first = ModelConfig.verify_with_parallel_config
    PC._patch_tp_head_check()
    assert ModelConfig.verify_with_parallel_config is first
    _verify(_config("Qwen4ExpForCausalLM", 24), 16)
    assert seen == [32]


def test_check_passes_on_installed_vllm():
    PC._check_tp_head_check()


def test_check_fails_when_the_source_changes(monkeypatch):
    def other(self, parallel_config):
        return self.hf_text_config.num_attention_heads

    monkeypatch.setattr(ModelConfig, "verify_with_parallel_config", other)
    with pytest.raises(RuntimeError, match="reads"):
        PC._check_tp_head_check()


def test_check_follows_the_vllm_neuron_wrapper(monkeypatch):
    # In a server, vllm-neuron's DCP wrapper is installed before this package registers.
    from vllm_neuron.vllm import platform as NP

    monkeypatch.setattr(ModelConfig, "verify_with_parallel_config", ModelConfig.verify_with_parallel_config)
    NP._apply_dcp_patch(ModelConfig)
    assert getattr(ModelConfig.verify_with_parallel_config, "_neuron_dcp_patched", False)
    PC._check_tp_head_check()
