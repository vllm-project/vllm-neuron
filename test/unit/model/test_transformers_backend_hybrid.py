"""CPU checks of the Transformers backend on a tiny LFM2-MoE.

Run:  VLLM_NEURON_CPU_MODE=1 pytest -q test/unit/model/test_transformers_backend_hybrid.py
"""

import copy
import threading

import pytest
import torch
from test_transformers_backend_tp import _ThreadGroup
from transformers import AutoModelForCausalLM, Lfm2MoeConfig

from vllm_neuron.model.transformers.model import (
    _shard_for_tensor_parallel,
    neuron_experts_forward,
)


def tiny_config() -> Lfm2MoeConfig:
    return Lfm2MoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        num_dense_layers=1,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        conv_L_cache=3,
        dtype=torch.float32,
    )


def reference_model(config: Lfm2MoeConfig) -> torch.nn.Module:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="eager"
    ).eval()
    with torch.no_grad():  # the expert bias is zero-initialized: make it matter
        for module in model.modules():
            if hasattr(module, "expert_bias"):
                module.expert_bias.normal_()
    return model


# Gathered (2*2*2 <= 8) and dense experts.
@pytest.mark.parametrize("num_tokens", [2, 12])
@torch.no_grad()
def test_experts_paths_match_eager(num_tokens):
    reference = reference_model(tiny_config())
    experts = reference.model.layers[1].feed_forward.experts
    hidden = torch.randn(num_tokens, 64)
    top_k_index = torch.stack([torch.randperm(8)[:2] for _ in range(num_tokens)])
    top_k_weights = torch.rand(num_tokens, 2)
    expected = type(experts).forward.__wrapped__(
        experts, hidden, top_k_index, top_k_weights
    )
    out = neuron_experts_forward(experts, hidden, top_k_index, top_k_weights)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tp_size", [2, 4])
@torch.no_grad()
def test_sharded_experts_logits_match(tp_size):
    """Experts sharded with the packed_colwise/rowwise/moe_tp_experts plan."""
    if not Lfm2MoeConfig.base_model_tp_plan:
        pytest.skip(
            "this transformers release has no tensor-parallel plan for LFM2-MoE"
        )
    config = tiny_config()
    reference = reference_model(config)
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="neuron"
    ).eval()
    model.load_state_dict(reference.state_dict())
    input_ids = torch.arange(12).unsqueeze(0)
    expected = reference(input_ids).logits

    group = _ThreadGroup(tp_size)
    outputs, errors = [None] * tp_size, []

    def rank_main(rank: int) -> None:
        try:
            shard = copy.deepcopy(model)
            _shard_for_tensor_parallel(shard, group.rank_view(rank))
            outputs[rank] = shard(input_ids).logits
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            group._barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    for out in outputs:
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_sharded_experts_refuse_an_uneven_split():
    if not Lfm2MoeConfig.base_model_tp_plan:
        pytest.skip(
            "this transformers release has no tensor-parallel plan for LFM2-MoE"
        )
    config = tiny_config()
    config.moe_intermediate_size = 33
    model = AutoModelForCausalLM.from_config(
        config, experts_implementation="neuron"
    ).eval()
    with pytest.raises(NotImplementedError, match="not a multiple of"):
        _shard_for_tensor_parallel(model, _ThreadGroup(2).rank_view(0))
