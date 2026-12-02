# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Solar-Open component tests on CPU against the transformers reference.

1. ``test_yarn_rope_matches_hf``: the YaRN inverse frequencies, the attention
   factor, cos and sin of the pinned config match the transformers
   ``SolarOpenRotaryEmbedding``, at the start of the context, at positions
   8192 to 9216, and up to the 131072 positions of the config.
2. ``test_rope_builds_on_meta_device``: the RoPE module moves from the meta
   device, as the model runner builds it.
3. ``test_router_matches_hf``: the sigmoid router with the selection bias picks
   the experts of the transformers ``SolarOpenTopkRouter`` and gives the same
   weights.
4. ``test_prefill_kv_write_skips_padding``: the prefill KV write sends a
   padding slot (-1) to the null block and leaves every live block unchanged.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/solar_open/test/unit/test_components.py -v
"""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron import envs


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_solar_open_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("solar_open_test_utils")

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)


@pytest.fixture(scope="module")
def hf_config(tmp_path_factory):
    """The transformers config of the pinned config.json."""
    directory = utils.write_pinned_config(str(tmp_path_factory.mktemp("solar_rope")))
    return utils.load_hf_config(directory)


def test_yarn_rope_matches_hf(hf_config):
    """The YaRN frequencies, cos and sin match transformers.

    The inverse frequencies must agree to about 1 ulp. At a large position, a
    1-ulp frequency difference moves the phase, so the tolerance for the
    positions past 9216 is the largest phase difference that the frequencies
    give at the last position.
    """
    from transformers.models.solar_open.modeling_solar_open import (
        SolarOpenRotaryEmbedding as HFRotary,
    )

    config = _local_src.load("config").SolarOpenConfig.from_configs(hf_config)
    rope = _local_src.load("rope").SolarOpenRotaryEmbedding(config)
    hf_rope = HFRotary(hf_config)

    inv_freq = rope.compute_inv_freq(torch.device("cpu"))
    torch.testing.assert_close(inv_freq, hf_rope.inv_freq, rtol=2.4e-7, atol=0)
    assert rope.attention_scaling == pytest.approx(hf_rope.attention_scaling)
    assert rope.attention_scaling > 1.0

    max_pos = hf_config.max_position_embeddings
    freq_diff = float((inv_freq - hf_rope.inv_freq).abs().max())
    long_atol = 1e-5 + max_pos * freq_diff * rope.attention_scaling
    generator = torch.Generator().manual_seed(0)
    for positions, atol in (
        (torch.arange(1024), 1e-5),
        (torch.arange(8192, 9216), 1e-5 + 9216 * freq_diff * rope.attention_scaling),
        (torch.randint(9216, max_pos, (2048,), generator=generator), long_atol),
    ):
        cos, sin = rope(positions, torch.device("cpu"), torch.float32)
        hf_cos, hf_sin = hf_rope(torch.zeros(1), positions.unsqueeze(0))
        torch.testing.assert_close(cos, hf_cos[0], rtol=0, atol=atol)
        torch.testing.assert_close(sin, hf_sin[0], rtol=0, atol=atol)


def test_rope_builds_on_meta_device(hf_config):
    """The RoPE module moves from the meta device, as in the model runner.

    The runner builds the model under ``torch.device("meta")`` and then calls
    ``model.to(device)``. A tensor that ``__init__`` makes stays on the meta
    device, and the move fails. So the module keeps no tensor, and its cos and
    sin after the move equal those of a module built on the CPU.
    """
    config = _local_src.load("config").SolarOpenConfig.from_configs(hf_config)
    rope_cls = _local_src.load("rope").SolarOpenRotaryEmbedding
    with torch.device("meta"):
        meta_rope = rope_cls(config)
    assert not list(meta_rope.buffers())
    assert not list(meta_rope.parameters())
    moved = meta_rope.to(torch.device("cpu"))

    positions = torch.arange(256)
    cos, sin = moved(positions, torch.device("cpu"), torch.bfloat16)
    ref_cos, ref_sin = rope_cls(config)(positions, torch.device("cpu"), torch.bfloat16)
    torch.testing.assert_close(cos, ref_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin, ref_sin, rtol=0, atol=0)


@torch.no_grad()
def test_router_matches_hf(hf_config):
    """The sigmoid router picks the HF experts and gives the HF weights."""
    from transformers.models.solar_open.modeling_solar_open import (
        SolarOpenTopkRouter,
    )

    route_tokens = _local_src.load("moe").route_tokens
    config = _local_src.load("config").SolarOpenConfig.from_configs(hf_config)
    torch.manual_seed(3)
    router = SolarOpenTopkRouter(hf_config).eval()
    router.weight.data = 0.02 * torch.randn_like(router.weight)
    router.e_score_correction_bias.data = 0.01 * torch.randn(config.n_routed_experts)
    hidden = torch.randn(512, config.hidden_size, dtype=torch.bfloat16)

    _, hf_weights, hf_idx = router(hidden)
    dense = route_tokens(
        hidden,
        router.weight,
        router.e_score_correction_bias,
        config.num_experts_per_tok,
        config.norm_topk_prob,
        config.routed_scaling_factor,
    )
    hf_dense = torch.zeros_like(dense).scatter(1, hf_idx, hf_weights.float())
    assert torch.equal(dense > 0, hf_dense > 0), "The selected experts differ."
    torch.testing.assert_close(dense, hf_dense, rtol=1e-5, atol=1e-6)
    assert torch.equal((dense > 0).sum(dim=1), torch.full((512,), 8))

    # The bias moves the choice, but not the weights: without it, some tokens
    # pick other experts.
    unbiased = route_tokens(
        hidden,
        router.weight,
        torch.zeros_like(router.e_score_correction_bias),
        config.num_experts_per_tok,
    )
    assert not torch.equal(unbiased > 0, dense > 0)


def test_prefill_kv_write_skips_padding():
    """A padding slot (-1) writes to the null block, not to the last block."""
    attention_cls = _local_src.load("attention").SolarOpenAttention
    block_size, num_blocks, heads, head_dim = 4, 3, 1, 8
    attn = SimpleNamespace(
        num_key_value_heads_per_rank=heads,
        head_dim=head_dim,
        k_cache=torch.zeros(num_blocks, heads, block_size, head_dim),
        v_cache=torch.zeros(num_blocks, heads, block_size, head_dim),
    )
    # Two real tokens in block 1, then two padding tokens.
    slots = torch.tensor([4, 5, -1, -1])
    k = torch.arange(1, 5, dtype=torch.float32)[None, :, None].expand(
        heads, 4, head_dim
    )
    attention_cls._write_kv_cache(attn, k, k + 10, slots, block_size)

    assert torch.equal(attn.k_cache[1, 0, 0], torch.full((head_dim,), 1.0))
    assert torch.equal(attn.k_cache[1, 0, 1], torch.full((head_dim,), 2.0))
    assert torch.equal(attn.v_cache[1, 0, 1], torch.full((head_dim,), 12.0))
    # The last block, where a plain -1 // block_size would write, is untouched.
    assert torch.count_nonzero(attn.k_cache[2]) == 0
    assert torch.count_nonzero(attn.v_cache[2]) == 0
    # The rest of block 1 is untouched.
    assert torch.count_nonzero(attn.k_cache[1, 0, 2:]) == 0
