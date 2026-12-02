# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Prefill KV-cache write of the GritLM attention (CPU only, no checkpoint).

Full prefill (``NF.flash_attention``) writes the K/V of the step into the
paged cache itself, through ``GritLMAttention._write_paged_kv_cache``. The
scheduler marks an inactive slot with ``PAD_SLOT_ID`` (-1). A direct
``slot_mapping // block_size`` maps -1 to block -1, which on CPU overwrites
the last block of the cache and on Neuron is an out-of-bounds access. The
write maps the slots through ``paged_slot_indices``, which sends -1 to the
null block 0.

The test builds one attention layer of a tiny GritLM config at TP 1 (stubbed
TP groups, no process group) and binds a small BF16 cache.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/gritlm/test/unit/test_gritlm_kv_write.py -v
"""

import torch

from _local_src import src_module
from gritlm_test_utils import PINNED_CONFIG, TINY_OVERRIDES, stub_tp

BLOCK_SIZE = 4
NUM_BLOCKS = 4


def test_prefill_kv_write_sends_pad_slots_to_null_block():
    """Real slots land in place; -1 slots go to block 0, never to the last block."""
    config = src_module("config").GritLMConfig.from_configs(
        {**PINNED_CONFIG, **TINY_OVERRIDES}, None
    )
    with stub_tp(1, 0):
        attn = src_module("model").GritLMAttention(config, layer_idx=0)
    nkh = attn.num_key_value_heads_per_rank
    head_dim = attn.head_dim
    assert nkh == TINY_OVERRIDES["num_key_value_heads"]

    shape = (NUM_BLOCKS, nkh, BLOCK_SIZE, head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)

    # Slots 5 and 14 are real (block 1 position 1, block 3 position 2); the
    # two -1 entries are padding.
    slot_mapping = torch.tensor([5, -1, 14, -1])
    num_tokens = slot_mapping.shape[0]
    k = torch.arange(1, nkh * num_tokens * head_dim + 1, dtype=torch.float32)
    k = k.reshape(nkh, num_tokens, head_dim).to(torch.bfloat16)
    v = -k

    attn._write_paged_kv_cache(k, v, slot_mapping, BLOCK_SIZE)

    for cache, src in ((attn.k_cache, k), (attn.v_cache, v)):
        # Real tokens 0 and 2 land at their slots, for every KV head.
        assert torch.equal(cache[1, :, 1], src[:, 0])
        assert torch.equal(cache[3, :, 2], src[:, 2])
        # The rest of the last block stays untouched: -1 does not wrap to it.
        untouched = torch.ones(BLOCK_SIZE, dtype=torch.bool)
        untouched[2] = False
        assert not cache[3, :, untouched].any()
        # Block 2 is not written at all.
        assert not cache[2].any()
        # The pad writes go to position 0 of the null block 0.
        assert cache[0, :, 1:].abs().sum() == 0
        assert cache[0, :, 0].any()
