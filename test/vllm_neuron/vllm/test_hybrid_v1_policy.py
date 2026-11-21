# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 keeps its recurrent state in Model Runner V1, so the runner policy
selects V1 for it. Every other hybrid model keeps V2. CPU only."""

from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.model_runner_v2_policy import (
    _raise_if_v2_only,
    get_neuron_model_runner_v2_policy,
    resolve_neuron_model_runner,
)


def _config(architecture, multimodal=False):
    model = SimpleNamespace(
        runner_type="generate",
        is_moe=False,
        is_hybrid=True,
        is_attention_free=False,
        is_encoder_decoder=False,
        multimodal_config=SimpleNamespace(mm_encoder_only=False)
        if multimodal
        else None,
        enable_prompt_embeds=False,
        enforce_eager=False,
        get_sliding_window=lambda: None,
        architectures=[architecture],
        hf_config=SimpleNamespace(architectures=[architecture]),
    )
    return SimpleNamespace(
        model_config=model,
        parallel_config=None,
        cache_config=None,
        scheduler_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={"neuron_config": {}},
    )


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize(
    "architecture", ["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"]
)
def test_qwen3_5_selects_the_v1_runner(monkeypatch, architecture, multimodal):
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    cfg = _config(architecture, multimodal)
    policy = get_neuron_model_runner_v2_policy(cfg)
    assert not policy.default_enabled
    assert "hybrid model with V1 recurrent state" in policy.unsupported_features
    assert resolve_neuron_model_runner(cfg) is False


def test_qwen3_5_accepts_an_explicit_v1_runner(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    assert (
        resolve_neuron_model_runner(_config("Qwen3_5ForConditionalGeneration")) is False
    )


def test_another_hybrid_model_keeps_the_v2_runner():
    cfg = _config("SyntheticHybridNeuronModel")
    policy = get_neuron_model_runner_v2_policy(cfg)
    assert policy.default_enabled
    assert "hybrid model with V1 recurrent state" not in policy.unsupported_features
    with pytest.raises(ValueError, match="Only Neuron Model Runner V2 serves a hybrid"):
        _raise_if_v2_only(cfg, None)
