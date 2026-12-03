# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Real-checkpoint CPU tests for the Nemotron (Minitron-8B-Base) contrib model.

The tests load the full pinned checkpoint (all 32 layers) at TP 8 in CPU mode
with ``MPExecutor``. Each of the 8 ranks loads its shard through
``NemotronForCausalLM.load_weights`` and ``src/checkpoints.py``. The tests
then check:

- Weight coverage: each parameter has a checkpoint key, each checkpoint key
  goes to a parameter, and each loaded value is finite.
- Transforms: the fused and permuted QKV, the LayerNorm1P (1 + weight) fold
  and the vocabulary shards, against slices of the raw checkpoint tensors.
- Components: layer 0 LayerNorm1P and the layer 0 MLP, in prefill (all-gather
  and reduce-scatter) and decode (all-reduce), against the HF transformers
  modules in FP32 and BF16.

The torch path runs in CPU mode, so these tests do not check NKI kernels. The
geometry comes from the ``config.json`` of the checkpoint.

The tests need the 16.5 GB checkpoint on disk. They skip unless
``MINITRON_CHECKPOINT_PATH`` points at it. Run with:
    VLLM_NEURON_CPU_MODE=1 MINITRON_CHECKPOINT_PATH=/path/to/Minitron-8B-Base \\
        pytest contrib/models/nemotron/test/unit/test_checkpoint.py -v
"""

import copy
import functools
import glob
import os

import pytest
import torch
import torch.distributed as dist

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor

from _local_src import src_module
from nemotron_test_utils import TP_SIZE, checkpoint_or_skip, full_model_load

N_SAMPLES = 3
PREFILL_TOKENS = 256
DECODE_TOKENS = 4
LOAD_TIMEOUT_S = 3600


@pytest.fixture(scope="module")
def checkpoint_path():
    return checkpoint_or_skip()


@pytest.fixture(scope="module")
def hf_config(checkpoint_path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint_path)
    # 8 KV heads at TP 8 give one KV head for each rank. The expected QKV
    # layout below assumes it.
    assert config.num_key_value_heads == TP_SIZE
    return config


@pytest.fixture(scope="module")
def hf_tensors(checkpoint_path):
    """Raw checkpoint tensors, opened with mmap."""
    tensors = {}
    files = sorted(glob.glob(os.path.join(checkpoint_path, "pytorch_model*.bin")))
    assert files, f"No pytorch_model*.bin file in {checkpoint_path}."
    for path in files:
        tensors.update(
            torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        )
    return tensors


@pytest.fixture(scope="module")
def executor(checkpoint_path):
    executor = MPExecutor(
        world_size=TP_SIZE,
        model_load=functools.partial(full_model_load, checkpoint_path),
        device="cpu",
        load_timeout=LOAD_TIMEOUT_S,
    )
    yield executor
    if dist.is_initialized():
        dist.destroy_process_group()


def _run(executor, op, inputs):
    executor.dispatch_per_rank([(op, x) for x in inputs])
    return executor.collect(timeout=LOAD_TIMEOUT_S)


def same(got: torch.Tensor, expected: torch.Tensor) -> None:
    """Assert an exact match."""
    torch.testing.assert_close(got.float(), expected.float(), rtol=0, atol=0)


def _sample(seed: int, tokens: int, hidden: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return (torch.rand(tokens, hidden) * 2 - 1).to(torch.bfloat16)


def test_full_checkpoint_coverage(executor, hf_config):
    dummy = [torch.zeros(1)] * TP_SIZE
    for rank, coverage in enumerate(_run(executor, "coverage", dummy)):
        num_params, num_meta, num_nonfinite, num_unexpected = coverage.tolist()
        # 8 parameters per layer, plus embed, final norm (2) and lm_head.
        assert num_params == hf_config.num_hidden_layers * 8 + 4, f"rank {rank}"
        assert num_meta == 0, f"rank {rank}: {num_meta} parameters are not loaded"
        assert num_nonfinite == 0, f"rank {rank}: {num_nonfinite} non-finite params"
        assert num_unexpected == 0, f"rank {rank}: {num_unexpected} unused keys"


def test_loaded_weight_transforms(executor, hf_config, hf_tensors):
    partial_rope_head_permutation = src_module("model").partial_rope_head_permutation

    hidden = hf_config.hidden_size
    head_dim = hf_config.head_dim
    num_q_heads = hf_config.num_attention_heads
    num_kv_heads = hf_config.num_key_value_heads
    rotary_dim = int(head_dim * hf_config.partial_rotary_factor)
    last_layer = hf_config.num_hidden_layers - 1

    perm = partial_rope_head_permutation(head_dim, rotary_dim)
    q_heads = num_q_heads // TP_SIZE
    vocab_per_rank = hf_config.vocab_size // TP_SIZE
    inter_per_rank = hf_config.intermediate_size // TP_SIZE
    dummy = [torch.zeros(1)] * TP_SIZE
    outputs = _run(executor, "weights", dummy)

    def expected_qkv(layer, rank):
        p = f"model.layers.{layer}.self_attn"
        q = hf_tensors[f"{p}.q_proj.weight"].view(num_q_heads, head_dim, hidden)
        k = hf_tensors[f"{p}.k_proj.weight"].view(num_kv_heads, head_dim, hidden)
        v = hf_tensors[f"{p}.v_proj.weight"].view(num_kv_heads, head_dim, hidden)
        q = q[rank * q_heads : (rank + 1) * q_heads][:, perm]
        # One KV head for each rank.
        k = k[rank : rank + 1][:, perm]
        v = v[rank : rank + 1]
        return torch.cat((q, k, v)).reshape(-1, hidden).T

    for rank, out in enumerate(outputs):
        qkv0, qkv_last, o0, up0, down0, ln_w, ln_b, norm_w, embed, lm_head = out
        same(qkv0, expected_qkv(0, rank))
        same(qkv_last, expected_qkv(last_layer, rank))

        o = hf_tensors["model.layers.0.self_attn.o_proj.weight"]
        cols = slice(rank * q_heads * head_dim, (rank + 1) * q_heads * head_dim)
        same(o0, o[:, cols].T.float())

        inter = slice(rank * inter_per_rank, (rank + 1) * inter_per_rank)
        up = hf_tensors["model.layers.0.mlp.up_proj.weight"]
        down = hf_tensors["model.layers.0.mlp.down_proj.weight"]
        same(up0, up[inter].T.float())
        same(down0, down[:, inter].T.float())

        # HF adds 1 to the LayerNorm1P weight in bfloat16.
        w = hf_tensors["model.layers.0.input_layernorm.weight"].to(torch.bfloat16)
        same(ln_w, (w + 1.0).float())
        b = hf_tensors["model.layers.0.input_layernorm.bias"].float()
        same(ln_b, b)
        nw = hf_tensors["model.norm.weight"].to(torch.bfloat16)
        same(norm_w, (nw + 1.0).float())

        rows = slice(rank * vocab_per_rank, (rank + 1) * vocab_per_rank)
        for got, key in (
            (embed, "model.embed_tokens.weight"),
            (lm_head, "lm_head.weight"),
        ):
            shard = hf_tensors[key][rows]
            expected = torch.cat((shard[:16], shard[-16:])).float()
            same(got, expected)


def _hf_layer0_modules(hf_config, hf_tensors):
    from transformers.models.nemotron.modeling_nemotron import (
        NemotronLayerNorm1P,
        NemotronMLP,
    )

    mlp = NemotronMLP(hf_config).to(torch.bfloat16)
    mlp.load_state_dict(
        {
            "up_proj.weight": hf_tensors["model.layers.0.mlp.up_proj.weight"],
            "down_proj.weight": hf_tensors["model.layers.0.mlp.down_proj.weight"],
        }
    )
    norm = NemotronLayerNorm1P(hf_config.hidden_size, eps=hf_config.norm_eps)
    norm = norm.to(torch.bfloat16)
    norm.load_state_dict(
        {
            "weight": hf_tensors["model.layers.0.input_layernorm.weight"],
            "bias": hf_tensors["model.layers.0.input_layernorm.bias"],
        }
    )
    return mlp.eval(), norm.eval()


def _hf_outputs(module, inputs):
    fp32 = copy.deepcopy(module).float()
    with torch.no_grad():
        return (
            [fp32(x.float()) for x in inputs],
            [module(x).float() for x in inputs],
        )


def test_layer0_components(executor, hf_config, hf_tensors):
    hidden = hf_config.hidden_size
    hf_mlp, hf_norm = _hf_layer0_modules(hf_config, hf_tensors)

    # LayerNorm1P: each rank has the full weight. Rank r normalizes sample r.
    norm_inputs = [_sample(100 + r, 32, hidden) for r in range(TP_SIZE)]
    norm_fp32, norm_bf16 = _hf_outputs(hf_norm, norm_inputs)
    norm_impl = _run(executor, "norm", norm_inputs)
    assert_close_three_way(
        baseline=norm_fp32,
        expected=norm_bf16,
        actual=[t.float() for t in norm_impl],
        name="layernorm1p/layer0/tp8",
    )

    prefill_inputs = [_sample(s, PREFILL_TOKENS, hidden) for s in range(N_SAMPLES)]
    prefill_fp32, prefill_bf16 = _hf_outputs(hf_mlp, prefill_inputs)
    prefill_impl = []
    for x in prefill_inputs:
        chunks = list(x.chunk(TP_SIZE, dim=0))
        prefill_impl.append(torch.cat(_run(executor, "mlp_prefill", chunks)).float())
    assert_close_three_way(
        baseline=prefill_fp32,
        expected=prefill_bf16,
        actual=prefill_impl,
        name=f"mlp_prefill/layer0/seq{PREFILL_TOKENS}/tp8",
    )

    decode_inputs = [_sample(50 + s, DECODE_TOKENS, hidden) for s in range(N_SAMPLES)]
    decode_fp32, decode_bf16 = _hf_outputs(hf_mlp, decode_inputs)
    decode_impl = []
    for x in decode_inputs:
        outputs = _run(executor, "mlp_decode", [x] * TP_SIZE)
        # After the all-reduce, each rank must hold the same result.
        for rank_out in outputs[1:]:
            same(rank_out, outputs[0])
        decode_impl.append(outputs[0].float())
    assert_close_three_way(
        baseline=decode_fp32,
        expected=decode_bf16,
        actual=decode_impl,
        name=f"mlp_decode/layer0/bs{DECODE_TOKENS}/tp8",
    )
