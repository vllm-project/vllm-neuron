# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of DeepSeek-V4 components against transformers and the KV-cache contract.

The tests run on CPU only (``VLLM_NEURON_CPU_MODE=1``). They check:

1. The main and compress RoPE inverse frequencies against the rotary
   embedding of transformers, for the pinned config.
2. The routing (hash and bias-corrected top-k) against the routers of
   transformers, in FP32.
3. A KV-cache write with a pad slot (``PAD_SLOT_ID`` -1) touches only the
   null block, and the token-to-request map ignores pad slots.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v4/test/unit/test_components.py -v
"""

import importlib.util
import json
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_deepseek_v4_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v4_test_utils")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")
    torch.manual_seed(42)


def test_rope_matches_hf_rotary_embedding():
    """The main and compress inverse frequencies match the HF rotary embedding."""
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4RotaryEmbedding,
    )

    config_mod = _local_src.load("config")
    hf_config = utils.transformers_config(utils.resolve_config_dir())
    config = config_mod.DeepseekV4Config.from_configs(hf_config)
    rotary = DeepseekV4RotaryEmbedding(hf_config)
    main = config_mod.compute_inv_freq(config.qk_rope_head_dim, config.rope_theta)
    compress = config_mod.compute_inv_freq(
        config.qk_rope_head_dim,
        config.compress_rope_theta,
        config.yarn_factor,
        config.yarn_original_max_position_embeddings,
        config.yarn_beta_fast,
        config.yarn_beta_slow,
    )
    torch.testing.assert_close(main, rotary.main_inv_freq.float(), rtol=1e-6, atol=0)
    torch.testing.assert_close(
        compress, rotary.compress_inv_freq.float(), rtol=1e-6, atol=0
    )
    # This implementation applies no attention scaling. The HF model must agree.
    assert rotary.main_attention_scaling == 1.0
    assert rotary.compress_attention_scaling == 1.0


def test_route_tokens_matches_hf_router(tmp_path):
    """The routing selects the same experts with the same weights as HF, in FP32.

    The bias of this test is random, so the scores have near-ties. The test
    compares only the tokens with a selection margin. The tiny checkpoint has
    a decisive bias, so this test is the check of the top-k selection itself.
    """
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4HashRouter,
        DeepseekV4TopKRouter,
    )

    route_tokens = _local_src.load("model").route_tokens
    tiny = utils.TINY_RAW_CONFIG
    with open(tmp_path / "config.json", "w") as f:
        json.dump(tiny, f)
    hf_config = utils.transformers_config(str(tmp_path))
    experts = tiny["n_routed_experts"]
    hidden = tiny["hidden_size"]
    top_k = tiny["num_experts_per_tok"]
    scaling = tiny["routed_scaling_factor"]

    tokens = 1024
    x = torch.randn(tokens, hidden)
    input_ids = torch.randint(0, tiny["vocab_size"], (tokens,))
    weight = torch.randn(experts, hidden) * hidden**-0.5
    bias = torch.randn(experts) * 0.1
    tid2eid = torch.stack(
        [torch.randperm(experts)[:top_k] for _ in range(tiny["vocab_size"])]
    ).to(torch.int32)

    def by_expert(indices, weights):
        order = indices.argsort(dim=-1)
        return indices.gather(1, order), weights.gather(1, order)

    # Top-k layer.
    router = DeepseekV4TopKRouter(hf_config).float()
    with torch.no_grad():
        router.weight.copy_(weight)
        router.e_score_correction_bias.copy_(bias)
        _, hf_weights, hf_indices = router(x)
    indices, weights = route_tokens(x, weight, bias, None, input_ids, top_k, scaling)
    hf_indices, hf_weights = by_expert(hf_indices, hf_weights)
    indices, weights = by_expert(indices, weights)

    biased = (
        (torch.nn.functional.softplus(x @ weight.T).sqrt() + bias)
        .sort(dim=-1, descending=True)
        .values
    )
    clear = (biased[:, top_k - 1] - biased[:, top_k]) > 1e-4
    assert clear.float().mean() > 0.95, "Too few tokens have a selection margin."
    assert torch.equal(indices[clear], hf_indices[clear])
    torch.testing.assert_close(weights[clear], hf_weights[clear], rtol=1e-5, atol=1e-6)
    # Each expert is selected for some tokens, so the check covers each expert.
    assert torch.unique(indices).numel() == experts

    # Hash layer.
    router = DeepseekV4HashRouter(hf_config).float()
    with torch.no_grad():
        router.weight.copy_(weight)
        router.tid2eid.copy_(tid2eid.to(torch.long))
        _, hf_weights, hf_indices = router(x, input_ids)
    indices, weights = route_tokens(x, weight, None, tid2eid, input_ids, top_k, scaling)
    assert torch.equal(indices, hf_indices)
    torch.testing.assert_close(weights, hf_weights, rtol=1e-5, atol=1e-6)


def test_kv_write_sends_pad_slots_to_the_null_block():
    """A pad slot (-1) writes into the null block 0 and nowhere else."""
    attention_cls = _local_src.load("model").DeepseekV4Attention
    num_blocks, block_size, width = 4, 8, 16
    cache = torch.zeros(num_blocks, 1, block_size, width)
    slots = torch.tensor([9, -1, 30, -1])
    values = torch.arange(1, 5, dtype=torch.float32).view(4, 1).expand(4, width)
    attention_cls._write(cache, values, {"slot_mapping": slots, "block_size": 8})

    expected = torch.zeros_like(cache)
    expected[1, 0, 1] = 1.0  # slot 9: block 1, offset 1
    expected[3, 0, 6] = 3.0  # slot 30: block 3, offset 6
    # Both pad tokens land in the null block. Its content is never read.
    torch.testing.assert_close(cache[1:], expected[1:], rtol=0, atol=0)
    assert set(cache[0].unique().tolist()) <= {0.0, 2.0, 4.0}
    assert (cache[0, 0, 1:] == 0).all()


def test_token_request_map_ignores_pad_slots():
    """A pad slot and a slot in the null block belong to no request."""
    token_request_map = _local_src.load("model").token_request_map
    # Request 0 owns blocks 1 and 3, request 1 owns block 2. Unused block
    # table entries hold the null block 0.
    meta = {
        "slot_mapping": torch.tensor([8, 15, 26, 17, -1, 3, 4096]),
        "block_size": 8,
        "block_table_tensor": torch.tensor([[1, 3, 0], [2, 0, 0]], dtype=torch.int32),
    }
    got = token_request_map(meta, 7, num_blocks=4)
    expected = torch.tensor(
        [
            [True, False],  # slot 8: block 1
            [True, False],  # slot 15: block 1
            [True, False],  # slot 26: block 3
            [False, True],  # slot 17: block 2
            [False, False],  # pad slot
            [False, False],  # slot 3: the null block
            [False, False],  # slot outside the cache
        ]
    )
    assert torch.equal(got, expected)
