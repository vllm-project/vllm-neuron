# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end DeepSeek-OCR text decoder on 2 CPU ranks (TP 2). CPU only.

The test saves a tiny random checkpoint with the DeepSeek-OCR key layout
(``deepseek_ocr_reference.save_tiny_checkpoint``): the attention geometry of
DeepSeek-OCR (10 Q heads, 10 KV heads, head_dim 128, so TP 2 gives 5 Q heads
and 5 KV heads per rank, as on the device), 3 layers (one dense MLP layer and
two MoE layers with 8 routed experts, top-3 and 2 shared experts), a
1024-token vocabulary and a few vision tensors. Each rank builds the model
through the factory on the meta device, runs the production ``load_weights``
and moves to the CPU, as the model runner does. The kernels run their CPU
paths.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly.
2. ``test_router_matches_reference_gate``: the router gives the top-k
   affinities of the reference gate (softmax over all experts, no
   renormalization), bit for bit. The reference gate runs with the CPU
   thread count of the ranks, so both sides make the same float32 GEMM.
3. ``test_logits_match_reference``: the logits match the independent
   reference of ``test/deepseek_ocr_reference.py`` (FP32 and BF16,
   three-way) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens.
     The 20 padding tokens have the write slot -1, and the test checks that
     they do not write the last KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks. The second chunk attends to the cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/deepseek_ocr/test/unit -v
"""

import contextlib
import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_deepseek_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("deepseek_ocr_reference")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    """Fail unless the kernels run their CPU paths."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail(
            "This test runs the CPU paths of the kernels. Set VLLM_NEURON_CPU_MODE=1."
        )


TP = 2
TINY = _reference.TINY_LANGUAGE_CONFIG
NUM_LAYERS = TINY["num_hidden_layers"]
VOCAB = TINY["vocab_size"]
HIDDEN = TINY["hidden_size"]
HEAD_DIM = HIDDEN // TINY["num_attention_heads"]
Q_PER_RANK = TINY["num_attention_heads"] // TP * HEAD_DIM
KV_PER_RANK = TINY["num_key_value_heads"] // TP * HEAD_DIM
BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. Sequence A uses blocks 1-10 and
# sequence B blocks 11-42. The last block (47) stays unused, so a padding
# write that wraps to the last block shows up there.
NUM_BLOCKS = 48
MAX_BLOCKS_PER_SEQ = 32  # 1024 context tokens, a multiple of 128
A_BLOCKS = list(range(1, 11))
B_BLOCKS = list(range(11, 43))

A_PROMPT, A_BUCKET = 300, 320
B_PROMPT, CHUNK = 1000, 512
DECODE_STEPS = 3


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_deepseek_ocr"))
    )


class _Harness(nn.Module):
    """Hold the model and its KV caches on one rank."""

    def __init__(self, model: nn.Module, caches: dict):
        super().__init__()
        self.model = model
        self.caches = caches

    def forward(self, kind, *args):
        if kind == "step":
            input_ids, positions, metadata, sampling_positions = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
            )
        if kind == "last_block_abs_max":
            return torch.stack(
                [
                    cache[NUM_BLOCKS - 1].float().abs().max()
                    for pair in self.caches.values()
                    for cache in pair
                ]
            )
        if kind == "params":
            params = dict(self.model.named_parameters())
            return tuple(params[name].detach().clone() for name in args[0])
        if kind == "route":
            layer, hidden = args
            return self.model.language_model.layers[layer].mlp.route(hidden)
        if kind == "num_threads":
            return torch.tensor(torch.get_num_threads())
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed KV caches."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().DeepseekOCRForCausalLM
    # The config class that vLLM builds for the checkpoint.
    hf_config = _reference.vllm_hf_config(_reference.read_config(checkpoint_dir))
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    with torch.device("meta"):
        model = Factory.from_configs(hf_config, neuron_config)
    model.load_weights(checkpoint_dir, torch.device("cpu"), None)
    model = model.to("cpu").eval()
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    on_meta += [n for n, b in model.named_buffers() if b.is_meta]
    assert not on_meta, f"Tensors left on meta: {on_meta[:4]}"

    caches = {}
    for spec in model.get_kv_spec().layers:
        shape = (NUM_BLOCKS, spec.num_kv_heads, BLOCK_SIZE, spec.head_size)
        caches[spec.name] = [
            torch.zeros(shape, dtype=spec.dtype),
            torch.zeros(shape, dtype=spec.dtype),
        ]
    model.bind_kv_cache(caches)
    return _Harness(model, caches)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _run(executor, *args):
    executor.dispatch(*args)
    outputs = executor.collect(timeout=900)
    for rank, out in enumerate(outputs[1:], start=1):
        assert torch.equal(out, outputs[0]), f"rank {rank} differs from rank 0"
    return outputs[0]


@contextlib.contextmanager
def _cpu_threads(num_threads: int):
    """Run the block with ``num_threads`` intra-op CPU threads, then restore."""
    previous = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
    )


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.read_tensors(tiny_checkpoint)
    prefix = _reference.HF_TEXT_PREFIX
    names = [
        "language_model.embed_tokens.weight",
        "lm_head.weight",
        "language_model.norm.weight",
    ]
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        names += [
            f"{ours}.self_attn.qkv_proj_weight",
            f"{ours}.self_attn.o_proj_weight",
            f"{ours}.self_attn.input_layernorm.weight",
            f"{ours}.mlp.post_attention_layernorm.weight",
        ]
        if layer >= TINY["first_k_dense_replace"]:
            names += [
                f"{ours}.mlp.router_weight",
                f"{ours}.mlp.gate_up_proj_weight",
                f"{ours}.mlp.down_proj_weight",
                f"{ours}.mlp.shared_gate_proj_weight",
                f"{ours}.mlp.shared_up_proj_weight",
                f"{ours}.mlp.shared_down_proj_weight",
            ]
        else:
            names += [
                f"{ours}.mlp.gate_proj_weight",
                f"{ours}.mlp.up_proj_weight",
                f"{ours}.mlp.down_proj_weight",
            ]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def replicated(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0),
        tensors[f"{prefix}.embed_tokens.weight"],
    )
    assert torch.equal(cat("lm_head.weight", 1).T, tensors[_reference.HF_LM_HEAD_KEY])
    replicated("language_model.norm.weight", tensors[f"{prefix}.norm.weight"])

    q, kv = Q_PER_RANK, KV_PER_RANK
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{prefix}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        assert torch.equal(
            torch.cat([w[:, :q] for w in qkv], dim=1).T,
            tensors[f"{hf}.self_attn.q_proj.weight"],
        ), f"q_proj of layer {layer}"
        assert torch.equal(
            torch.cat([w[:, q : q + kv] for w in qkv], dim=1).T,
            tensors[f"{hf}.self_attn.k_proj.weight"],
        ), f"k_proj of layer {layer}"
        assert torch.equal(
            torch.cat([w[:, q + kv :] for w in qkv], dim=1).T,
            tensors[f"{hf}.self_attn.v_proj.weight"],
        ), f"v_proj of layer {layer}"
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        replicated(
            f"{ours}.self_attn.input_layernorm.weight",
            tensors[f"{hf}.input_layernorm.weight"],
        )
        replicated(
            f"{ours}.mlp.post_attention_layernorm.weight",
            tensors[f"{hf}.post_attention_layernorm.weight"],
        )
        if layer >= TINY["first_k_dense_replace"]:
            replicated(f"{ours}.mlp.router_weight", tensors[f"{hf}.mlp.gate.weight"])
            # gate_up: [E, H, 2 * I_rank], gate then up on the last dim.
            i_rank = TINY["moe_intermediate_size"] // TP
            gate_up = [shards[f"{ours}.mlp.gate_up_proj_weight"] for shards in per_rank]
            gate = torch.cat([w[..., :i_rank] for w in gate_up], dim=-1)
            up = torch.cat([w[..., i_rank:] for w in gate_up], dim=-1)
            down = cat(f"{ours}.mlp.down_proj_weight", 1)
            for e in range(TINY["n_routed_experts"]):
                expert = f"{hf}.mlp.experts.{e}"
                assert torch.equal(gate[e].T, tensors[f"{expert}.gate_proj.weight"])
                assert torch.equal(up[e].T, tensors[f"{expert}.up_proj.weight"])
                assert torch.equal(down[e].T, tensors[f"{expert}.down_proj.weight"])
            shared = f"{hf}.mlp.shared_experts"
            assert torch.equal(
                cat(f"{ours}.mlp.shared_gate_proj_weight", 1).T,
                tensors[f"{shared}.gate_proj.weight"],
            )
            assert torch.equal(
                cat(f"{ours}.mlp.shared_up_proj_weight", 1).T,
                tensors[f"{shared}.up_proj.weight"],
            )
            assert torch.equal(
                cat(f"{ours}.mlp.shared_down_proj_weight", 0).T,
                tensors[f"{shared}.down_proj.weight"],
            )
        else:
            for proj, dim in (("gate", 1), ("up", 1), ("down", 0)):
                assert torch.equal(
                    cat(f"{ours}.mlp.{proj}_proj_weight", dim).T,
                    tensors[f"{hf}.mlp.{proj}_proj.weight"],
                ), f"{proj}_proj of layer {layer}"


@pytest.mark.timeout(1800)
def test_router_matches_reference_gate(tiny_checkpoint, executor):
    """The router gives the dense top-k affinities of the reference gate.

    The comparison is exact, so both sides must sum the float32 gate logits
    (a dot product over the 1280 hidden values) in the same order. The ranks
    run with the intra-op thread count of the executor workers (one), and
    this process runs with the default count of the host, which follows its
    CPU count. The BLAS does not promise the same float32 GEMM bits at another
    thread count: with many threads it can split the sum over the hidden dim
    and add the partial sums in another order, which changes the last bits of
    the affinities. Whether it does depends on the host CPU and its CPU count.
    So the reference gate runs here with the thread count of the ranks, and
    both sides make the same GEMM call on any host.
    """
    torch.manual_seed(0)
    hidden = torch.randn(64, HIDDEN).to(torch.bfloat16)
    ref = _reference.load_text_reference(tiny_checkpoint, torch.bfloat16)
    rank_threads = int(_run(executor, "num_threads"))
    for layer in range(TINY["first_k_dense_replace"], NUM_LAYERS):
        gate = ref.model.layers[layer].mlp.gate
        with _cpu_threads(rank_threads):
            topk_idx, topk_weight = gate(hidden)
        expected = torch.zeros(hidden.shape[0], TINY["n_routed_experts"])
        expected.scatter_(-1, topk_idx, topk_weight.float())

        affinities = _run(executor, "route", layer, hidden)
        assert affinities.dtype == torch.float32
        assert affinities.shape == expected.shape
        # The same experts get the same float32 weights.
        assert torch.equal(affinities != 0, expected != 0), f"layer {layer}"
        torch.testing.assert_close(affinities, expected, rtol=0, atol=0)


def _reference_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 reference logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_text_reference(checkpoint_dir, dtype)
        out[dtype] = []
        for ids, rows in sequences:
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
            out[dtype].append([logits[r].float() for r in rows])
        del model
    return out


@pytest.mark.timeout(1800)
def test_logits_match_reference(tiny_checkpoint, executor):
    """Prefill, segmented prefill and batch-2 decode match the reference."""
    torch.manual_seed(42)
    a_ids = torch.randint(0, VOCAB, (A_PROMPT + DECODE_STEPS,))
    b_ids = torch.randint(0, VOCAB, (B_PROMPT + DECODE_STEPS,))

    a_rows = [A_PROMPT - 1] + [A_PROMPT + s for s in range(DECODE_STEPS)]
    b_rows = [CHUNK - 1, B_PROMPT - 1] + [B_PROMPT + s for s in range(DECODE_STEPS)]
    ref = _reference_logits(tiny_checkpoint, [(a_ids, a_rows), (b_ids, b_rows)])
    (a_fp32, b_fp32), (a_bf16, b_bf16) = ref[torch.float32], ref[torch.bfloat16]

    ours_a, ours_b = [], []

    # Sequence A: one prefill step, padded to the bucket with write slot -1.
    positions = torch.arange(A_BUCKET)
    slots = _slots(A_BLOCKS, positions)
    slots[A_PROMPT:] = -1
    input_ids = torch.zeros(A_BUCKET, dtype=torch.long)
    input_ids[:A_PROMPT] = a_ids[:A_PROMPT]
    # The runner pads the positions after the prompt with zeros.
    positions[A_PROMPT:] = 0
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(A_BLOCKS), slots, BLOCK_SIZE, A_BUCKET
    )
    logits = _run(
        executor, "step", input_ids, positions, meta, torch.tensor([A_PROMPT - 1])
    )
    ours_a.append(logits[0].float())
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"

    # Sequence B: segmented prefill in two chunks. The second chunk is padded.
    table_b = _block_table(B_BLOCKS)
    for start in (0, CHUNK):
        n = min(CHUNK, B_PROMPT - start)
        positions = torch.arange(start, start + CHUNK)
        slots = _slots(B_BLOCKS, positions.clamp(max=B_PROMPT - 1))
        slots[n:] = -1
        positions[n:] = 0
        input_ids = torch.zeros(CHUNK, dtype=torch.long)
        input_ids[:n] = b_ids[start : start + n]
        meta = _reference.attn_metadata(
            NUM_LAYERS,
            table_b,
            slots,
            BLOCK_SIZE,
            CHUNK,
            cached_seq_len=start,
            kv_segment_size=CHUNK,
        )
        logits = _run(
            executor, "step", input_ids, positions, meta, torch.tensor([n - 1])
        )
        ours_b.append(logits[0].float())
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "B padding write reached the last KV block"

    # Batch-2 decode of A and B, teacher-forced with the reference tokens.
    table = _block_table(A_BLOCKS, B_BLOCKS)
    for s in range(DECODE_STEPS):
        positions = torch.tensor([A_PROMPT + s, B_PROMPT + s])
        slots = torch.cat(
            [_slots(A_BLOCKS, positions[:1]), _slots(B_BLOCKS, positions[1:])]
        )
        input_ids = torch.stack([a_ids[A_PROMPT + s], b_ids[B_PROMPT + s]])
        meta = _reference.attn_metadata(NUM_LAYERS, table, slots, BLOCK_SIZE, 1)
        logits = _run(executor, "step", input_ids, positions, meta, torch.arange(2))
        ours_a.append(logits[0].float())
        ours_b.append(logits[1].float())

    assert_close_three_way(a_fp32[:1], a_bf16[:1], ours_a[:1], name="tiny/prefill")
    assert_close_three_way(
        b_fp32[:2], b_bf16[:2], ours_b[:2], name="tiny/segmented_prefill"
    )
    assert_close_three_way(
        a_fp32[1:] + b_fp32[2:],
        a_bf16[1:] + b_bf16[2:],
        ours_a[1:] + ours_b[2:],
        name="tiny/decode_batch2",
    )
