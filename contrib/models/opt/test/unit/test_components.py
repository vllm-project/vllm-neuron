# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""facebook/opt-125m attention and MLP component tests in CPU mode.

Each test loads layer 0 of the real checkpoint into the OPT module, runs it on
1 or 2 ranks through MPExecutor and compares the output three ways:
  - baseline: float32 reference math from the raw checkpoint tensors
  - expected: bfloat16 reference math from the raw checkpoint tensors
  - actual:   the OPT module (the torch fallbacks of the plugin in CPU mode)

The reference math in ``opt_test_utils`` does not import the code in ``src/``.

The shapes follow the serving geometry: a 1024-token prompt, a KV block size of
32, a decode context of 2048 tokens (64 blocks) and one sequence. The MLP
prefill uses the 2048-token prefill bucket.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/opt/test/unit/ -v \
        --timeout=1800 > /tmp/test_output.txt 2>&1
"""

import functools

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor

from _local_src import src_module
from opt_test_utils import (
    build_attn_metadata,
    get_opt_checkpoint,
    layer_weights,
    load_raw_state_dict,
    paged_layout,
    read_raw_config,
    reference_attention,
    reference_mlp,
)

LAYER_IDX = 0
N_SAMPLES = 2
BLOCK_SIZE = 32
MAX_BLOCKS_PER_SEQ = 64  # 64 x 32 = 2048 = max_model_len
ATTN_PREFILL_LEN = 1024
MLP_PREFILL_LEN = 2048
COLLECT_TIMEOUT_S = 3600

# Each decode call has one token (batch 1), so it gives only 768 output values.
# The three-way check compares error histograms that have 100 bins. With 768
# values, two samples of the same distribution give a BC of approximately 0.98,
# which is less than the 0.99 threshold. Thus each decode check stacks the
# outputs of a series of bs1 decode calls into one input. The threshold does
# not change.
ATTN_DECODE_STEPS = 32
MLP_DECODE_CALLS = 64


def _load_layer_module(module: nn.Module, checkpoint: str, mappings: dict, device):
    """Load the rank shards of ``module`` with the OPT checkpoint reader."""
    OPTForCausalLM = src_module("model").OPTForCausalLM
    TorchBinCheckpoint = src_module("checkpoints").TorchBinCheckpoint

    ckpt = TorchBinCheckpoint(checkpoint, None)
    prefix = OPTForCausalLM._checkpoint_prefix(ckpt.get_tensor_names())
    full = {
        name: ([prefix + k for k in keys] if isinstance(keys, list) else prefix + keys)
        for name, keys in mappings.items()
    }
    result = ckpt.load_sharded(
        dist.get_rank(), dist.get_world_size(), module, full, torch.device(device)
    )
    assert set(result.state_dict) == set(mappings), sorted(result.state_dict)
    module.load_state_dict(result.state_dict, strict=False, assign=True)


# =============================================================================
# Attention
# =============================================================================


class _AttentionRunner(nn.Module):
    """Give each rank its sequence-parallel slice in prefill."""

    def __init__(self, attn: nn.Module, rank: int, world_size: int):
        super().__init__()
        self.attn = attn
        self.rank = rank
        self.world_size = world_size
        self.layer_name = f"layers.{attn.layer_idx}.self_attn"

    def forward(self, hidden, positions, attn_metadata):
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] > meta["decode_token_threshold"]:
            per_rank = hidden.shape[0] // self.world_size
            hidden = hidden[self.rank * per_rank : (self.rank + 1) * per_rank]
        return self.attn(hidden, positions, attn_metadata)


def _load_attention(checkpoint: str, device: str, num_blocks: int) -> nn.Module:
    OPTConfig = src_module("config").OPTConfig
    OPTAttention = src_module("model").OPTAttention

    cfg = OPTConfig.from_configs(read_raw_config(checkpoint), NeuronConfig())
    attn = OPTAttention(cfg, layer_idx=LAYER_IDX)
    a = f"layers.{LAYER_IDX}.self_attn"
    mappings = {
        "qkv_proj_weight": [f"{a}.{p}_proj.weight" for p in ("q", "k", "v")],
        "qkv_proj_bias": [f"{a}.{p}_proj.bias" for p in ("q", "k", "v")],
        "o_proj_weight": f"{a}.out_proj.weight",
        "o_proj_bias": f"{a}.out_proj.bias",
    }
    _load_layer_module(attn, checkpoint, mappings, device)
    shape = (num_blocks, attn.num_key_value_heads_per_rank, BLOCK_SIZE, cfg.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=cfg.torch_dtype, device=device)
    attn.v_cache = torch.zeros(shape, dtype=cfg.torch_dtype, device=device)
    runner = _AttentionRunner(attn, dist.get_rank(), dist.get_world_size())
    return runner


@pytest.mark.parametrize("world_size", [1, 2])
def test_opt_attention_prefill_decode(world_size: int):
    """Prefill of 1024 tokens, then 32 bs1 decode steps, against reference math.

    Prefill uses NF.qkv_proj, NF.flash_attention and NF.o_proj. Decode uses
    NF.attention_decode with vLLM's 2D block table. Each decode step reads the
    KV cache that the prefill and the earlier decode steps wrote.
    """
    device = "cpu"
    checkpoint = get_opt_checkpoint()
    raw_cfg = read_raw_config(checkpoint)
    hidden_size = raw_cfg["hidden_size"]
    num_heads = raw_cfg["num_attention_heads"]
    raw = load_raw_state_dict(checkpoint)
    w32 = layer_weights(raw, LAYER_IDX, torch.float32)
    w16 = layer_weights(raw, LAYER_IDX, torch.bfloat16)

    total = ATTN_PREFILL_LEN + ATTN_DECODE_STEPS
    block_table, slot_mapping = paged_layout(total, BLOCK_SIZE, MAX_BLOCKS_PER_SEQ)
    prefill_meta = build_attn_metadata(
        LAYER_IDX + 1,
        max_query_len=ATTN_PREFILL_LEN,
        slot_mapping=slot_mapping[:ATTN_PREFILL_LEN],
        block_size=BLOCK_SIZE,
        block_table=block_table,
    )
    decode_metas = [
        build_attn_metadata(
            LAYER_IDX + 1,
            max_query_len=1,
            slot_mapping=slot_mapping[pos : pos + 1],
            block_size=BLOCK_SIZE,
            block_table=block_table,
        )
        for pos in range(ATTN_PREFILL_LEN, total)
    ]

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(
            _load_attention, checkpoint, device, MAX_BLOCKS_PER_SEQ + 1
        ),
        device=device,
    )
    for s in range(N_SAMPLES):
        torch.manual_seed(42 + s)
        h = torch.randn(total, hidden_size, dtype=torch.bfloat16)
        ref32 = reference_attention(w32, h.float(), num_heads)
        ref16 = reference_attention(w16, h, num_heads).float()

        executor.dispatch(
            h[:ATTN_PREFILL_LEN],
            torch.arange(ATTN_PREFILL_LEN, dtype=torch.int64),
            prefill_meta,
        )
        prefill = torch.cat(executor.collect(timeout=COLLECT_TIMEOUT_S), dim=0)

        decode_steps = []
        for pos, decode_meta in zip(range(ATTN_PREFILL_LEN, total), decode_metas):
            executor.dispatch(
                h[pos : pos + 1],
                torch.tensor([pos], dtype=torch.int64),
                decode_meta,
            )
            outs = [
                o.reshape(-1, hidden_size) for o in executor.collect(COLLECT_TIMEOUT_S)
            ]
            # The all-reduce gives each rank the same decode output.
            for out in outs[1:]:
                torch.testing.assert_close(out, outs[0], rtol=0, atol=0)
            decode_steps.append(outs[0])
        decode = torch.cat(decode_steps, dim=0)

        assert_close_three_way(
            baseline=ref32[:ATTN_PREFILL_LEN],
            expected=ref16[:ATTN_PREFILL_LEN],
            actual=prefill.float(),
            name=f"opt_attn_prefill/{device}/tp{world_size}/s{s}",
        )
        assert_close_three_way(
            baseline=ref32[ATTN_PREFILL_LEN:],
            expected=ref16[ATTN_PREFILL_LEN:],
            actual=decode.float(),
            name=f"opt_attn_decode/{device}/tp{world_size}/s{s}",
        )


# =============================================================================
# MLP
# =============================================================================


class _MLPRunner(nn.Module):
    """Run OPTMLP in prefill (sequence-parallel input) or in decode."""

    def __init__(self, mlp: nn.Module, rank: int, world_size: int, is_prefill: bool):
        super().__init__()
        self.mlp = mlp
        self.rank = rank
        self.world_size = world_size
        self.is_prefill = is_prefill

    def forward(self, hidden):
        if self.is_prefill:
            per_rank = hidden.shape[0] // self.world_size
            hidden = hidden[self.rank * per_rank : (self.rank + 1) * per_rank]
        return self.mlp(hidden, is_prefill=self.is_prefill)


def _load_mlp(checkpoint: str, device: str, is_prefill: bool) -> nn.Module:
    OPTConfig = src_module("config").OPTConfig
    OPTMLP = src_module("model").OPTMLP

    cfg = OPTConfig.from_configs(read_raw_config(checkpoint), NeuronConfig())
    mlp = OPTMLP(cfg)
    p = f"layers.{LAYER_IDX}"
    mappings = {
        "fc1_weight": f"{p}.fc1.weight",
        "fc1_bias": f"{p}.fc1.bias",
        "fc2_weight": f"{p}.fc2.weight",
        "fc2_bias": f"{p}.fc2.bias",
    }
    _load_layer_module(mlp, checkpoint, mappings, device)
    runner = _MLPRunner(mlp, dist.get_rank(), dist.get_world_size(), is_prefill)
    return runner


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize(
    "is_prefill, tokens",
    [(True, MLP_PREFILL_LEN), (False, 1)],
    ids=["prefill2048", "decode_bs1"],
)
def test_opt_mlp(world_size: int, is_prefill: bool, tokens: int):
    """NF.mlp with ReLU and skip_gate against fc2(relu(fc1(x)))."""
    device = "cpu"
    checkpoint = get_opt_checkpoint()
    hidden_size = read_raw_config(checkpoint)["hidden_size"]
    raw = load_raw_state_dict(checkpoint)
    w32 = layer_weights(raw, LAYER_IDX, torch.float32)
    w16 = layer_weights(raw, LAYER_IDX, torch.bfloat16)

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(_load_mlp, checkpoint, device, is_prefill),
        device=device,
    )
    # Prefill makes one call with all tokens. Decode makes a series of bs1 calls.
    calls = 1 if is_prefill else MLP_DECODE_CALLS
    for s in range(N_SAMPLES):
        torch.manual_seed(42 + s)
        h = torch.randn(calls * tokens, hidden_size, dtype=torch.bfloat16)
        ref32 = reference_mlp(w32, h.float())
        ref16 = reference_mlp(w16, h).float()

        results = []
        for c in range(calls):
            executor.dispatch(h[c * tokens : (c + 1) * tokens])
            outs = executor.collect(timeout=COLLECT_TIMEOUT_S)
            if is_prefill:
                results.append(torch.cat(outs, dim=0))
            else:
                for out in outs[1:]:
                    torch.testing.assert_close(out, outs[0], rtol=0, atol=0)
                results.append(outs[0].reshape(tokens, hidden_size))
        actual = torch.cat(results, dim=0)
        assert_close_three_way(
            baseline=ref32,
            expected=ref16,
            actual=actual.reshape(calls * tokens, hidden_size).float(),
            name=f"opt_mlp/{'prefill' if is_prefill else 'decode'}/{device}"
            f"/tp{world_size}/s{s}",
        )
