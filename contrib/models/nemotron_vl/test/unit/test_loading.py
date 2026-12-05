# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight-loading and KV-write tests for the Llama-3.1-Nemotron-Nano-VL contrib model (CPU).

1. ``test_full_model_load``: a TP 2 CPU load of a tiny random-weight
   checkpoint with the layout of the real one (``language_model.``,
   ``vision_model.`` and ``mlp1.`` tensors in one ``model.safetensors``)
   through ``load_weights``. Every parameter loads, every ``language_model.``
   tensor is used, no image-path tensor is read, and the shard of each rank
   equals the slices that the test cuts from the safetensors file.
2. ``test_prefill_kv_write_sends_padding_to_null_block``: the prefill KV write
   puts a padding slot (``-1``) into the null block 0, and no write reaches
   the last block of the cache.

No Neuron hardware and no checkpoint download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/nemotron_vl/test/unit/test_loading.py -v
"""

from functools import partial

import pytest
import torch

from vllm_neuron.utils.executor import MPExecutor

from _local_src import src_module
from nemotron_vl_test_utils import (
    TINY_TEXT_CONFIG,
    TINY_TP,
    load_language_tensors,
    make_tiny_checkpoint,
    tiny_model_load,
)

COLLECT_TIMEOUT_S = 600


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_nemotron_vl")))


def _expected_shards(tensors: dict[str, torch.Tensor], rank: int, tp: int):
    """Cut the TP shard of ``rank`` from the checkpoint tensors.

    The tiny config has as many KV heads as TP ranks, so rank ``r`` holds
    KV head ``r`` and no KV head is replicated.
    """
    cfg = TINY_TEXT_CONFIG
    assert cfg["num_key_value_heads"] == tp
    head_dim = cfg["head_dim"]
    q = cfg["num_attention_heads"] // tp * head_dim
    kv = head_dim
    kv_rank = rank
    inter = cfg["intermediate_size"] // tp
    vocab = cfg["vocab_size"] // tp
    last = cfg["num_hidden_layers"] - 1

    def qkv(layer: int) -> torch.Tensor:
        p = f"model.layers.{layer}.self_attn"
        return torch.cat(
            (
                tensors[f"{p}.q_proj.weight"][rank * q : (rank + 1) * q],
                tensors[f"{p}.k_proj.weight"][kv_rank * kv : (kv_rank + 1) * kv],
                tensors[f"{p}.v_proj.weight"][kv_rank * kv : (kv_rank + 1) * kv],
            )
        ).T

    mlp = "model.layers.0.mlp"
    return (
        qkv(0),
        qkv(last),
        tensors["model.layers.0.self_attn.o_proj.weight"][
            :, rank * q : (rank + 1) * q
        ].T,
        tensors[f"{mlp}.gate_proj.weight"][rank * inter : (rank + 1) * inter].T,
        tensors[f"{mlp}.up_proj.weight"][rank * inter : (rank + 1) * inter].T,
        tensors[f"{mlp}.down_proj.weight"][:, rank * inter : (rank + 1) * inter].T,
        tensors["model.layers.0.input_layernorm.weight"],
        tensors[f"model.layers.{last}.post_attention_layernorm.weight"],
        tensors["model.norm.weight"],
        tensors["model.embed_tokens.weight"][rank * vocab : (rank + 1) * vocab],
        tensors["lm_head.weight"][rank * vocab : (rank + 1) * vocab],
    )


def test_full_model_load(tiny_checkpoint):
    """TP 2: every parameter loads from the language_model. tensors only."""
    executor = MPExecutor(
        world_size=TINY_TP,
        model_load=partial(tiny_model_load, checkpoint_path=tiny_checkpoint),
        device="cpu",
        load_timeout=COLLECT_TIMEOUT_S,
    )
    executor.dispatch("coverage")
    coverages = executor.collect(timeout=COLLECT_TIMEOUT_S)
    executor.dispatch("weights")
    weights = executor.collect(timeout=COLLECT_TIMEOUT_S)
    assert len(coverages) == len(weights) == TINY_TP

    num_layers = TINY_TEXT_CONFIG["num_hidden_layers"]
    # Per layer: qkv, o_proj, gate, up, down, 2 norms. Plus embedding, final
    # norm and LM head.
    num_params = 7 * num_layers + 3
    for rank, coverage in enumerate(coverages):
        assert coverage.tolist() == [num_params, 0, 0, 0, 0, 0], (
            f"rank {rank}: [num_params, meta, nonfinite, unused language keys, "
            f"image keys read, keys without prefix] = {coverage.tolist()}"
        )

    tensors = load_language_tensors(tiny_checkpoint)
    names = (
        "qkv[0]",
        "qkv[last]",
        "o_proj[0]",
        "gate[0]",
        "up[0]",
        "down[0]",
        "input_layernorm[0]",
        "post_attention_layernorm[last]",
        "norm",
        "embed_tokens",
        "lm_head",
    )
    for rank, got in enumerate(weights):
        expected = _expected_shards(tensors, rank, TINY_TP)
        assert len(got) == len(expected)
        for name, g, e in zip(names, got, expected):
            assert g.dtype == torch.bfloat16, name
            torch.testing.assert_close(
                g, e.contiguous(), rtol=0, atol=0, msg=f"rank {rank} {name}"
            )


class _FakeTPGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def test_prefill_kv_write_sends_padding_to_null_block(monkeypatch):
    """A -1 slot writes to the null block 0, never to the last block."""
    model = src_module("model")
    monkeypatch.setattr(model, "get_tp_group", lambda: _FakeTPGroup())
    config = src_module("config").NemotronVLConfig.from_configs(
        {"llm_config": TINY_TEXT_CONFIG}
    )
    attn = model.NemotronVLAttention(config, layer_idx=0)
    num_blocks, block_size = 4, 8
    nkh, head_dim = attn.num_key_value_heads_per_rank, attn.head_dim
    assert nkh == TINY_TEXT_CONFIG["num_key_value_heads"]
    attn.k_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)
    attn.v_cache = torch.zeros(num_blocks, nkh, block_size, head_dim)

    slots = torch.tensor([8, 17, -1, 23])
    k = torch.randn(nkh, slots.numel(), head_dim)
    v = torch.randn(nkh, slots.numel(), head_dim)
    attn.write_kv_cache(k, v, slots, block_size)

    for cache, src in ((attn.k_cache, k), (attn.v_cache, v)):
        torch.testing.assert_close(cache[1, :, 0], src[:, 0])
        torch.testing.assert_close(cache[2, :, 1], src[:, 1])
        torch.testing.assert_close(cache[2, :, 7], src[:, 3])
        # The padding token goes to the null block.
        torch.testing.assert_close(cache[0, :, 0], src[:, 2])
        assert torch.count_nonzero(cache[3]) == 0
