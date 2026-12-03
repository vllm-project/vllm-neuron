# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end Qwen2-VL text model on 2 CPU ranks (TP 2). CPU only.

The test saves a tiny random checkpoint with the Qwen2-VL key layout: the text
head geometry of the 1.2B checkpoint (14 Q heads, 2 KV heads, head_dim 64,
hidden size 896, so TP 2 gives 7 Q heads and 1 KV head per rank), 2 layers, a
1024-token vocabulary, tied embeddings, and a tiny vision tower whose tensors
the load must skip. Each rank builds the model through the factory on the meta
device, runs the production ``load_weights`` and moves to the CPU, as the model
runner does. Each test runs at LNC 1 (no hidden-dim padding) and at LNC 2 (the
hidden dim pads to 1024, and decode folds the QKV bias into the padded matmul).

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly, and the padding is
   zero.
2. ``test_logits_match_hf``: the model runs the CPU fallback paths of the
   kernels, and its logits match the HF ``Qwen2VLForConditionalGeneration``
   (FP32 and BF16, three-way) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens.
     The 20 padding tokens have the write slot -1, and the test checks that
     they do not write the last KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks. The second chunk attends to the cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_vl/test/unit -v
"""

import copy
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
    name = "contrib_qwen2_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_vl_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
NUM_LAYERS = _reference.TINY_TEXT_CONFIG["num_hidden_layers"]
VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
HIDDEN = _reference.TINY_TEXT_CONFIG["hidden_size"]
HEAD_DIM = HIDDEN // _reference.TINY_TEXT_CONFIG["num_attention_heads"]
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
        str(tmp_path_factory.mktemp("tiny_qwen2_vl"))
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
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed KV caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().Qwen2VLForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    with torch.device("meta"):
        model = Factory.from_configs(hf_config, neuron_config)
    model.load_weights(checkpoint_dir, torch.device("cpu"), None)
    model = model.to("cpu").eval()
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"Parameters left on meta: {on_meta[:4]}"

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


@pytest.fixture(scope="module", params=[1, 2], ids=["lnc1", "lnc2"])
def lnc_executor(request, tiny_checkpoint):
    """The TP 2 executor of the tiny model at LNC 1 and at LNC 2."""
    lnc = request.param
    executor = MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        logical_nc_config=lnc,
    )
    return lnc, executor


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, lnc_executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    from safetensors import safe_open

    lnc, executor = lnc_executor
    padded = -(-HIDDEN // (128 * lnc)) * (128 * lnc)
    assert padded == (1024 if lnc == 2 else HIDDEN)

    path = pathlib.Path(tiny_checkpoint) / _reference.SAFETENSORS_FILE
    with safe_open(str(path), framework="pt", device="cpu") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    names = [
        "language_model.embed_tokens.weight",
        "lm_head.weight",
        "language_model.norm.weight",
    ]
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        names += [
            f"{ours}.self_attn.qkv_proj_weight",
            f"{ours}.self_attn.qkv_proj_bias",
            f"{ours}.self_attn.o_proj_weight",
            f"{ours}.input_layernorm.weight",
            f"{ours}.post_attention_layernorm.weight",
            f"{ours}.mlp.gate_proj_weight",
            f"{ours}.mlp.up_proj_weight",
            f"{ours}.mlp.down_proj_weight",
        ]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    prefix = _reference.HF_TEXT_PREFIX
    embed = tensors[f"{prefix}.embed_tokens.weight"]
    assert torch.equal(cat("language_model.embed_tokens.weight", 0)[:VOCAB], embed)
    # The LM head is tied to the embedding.
    assert torch.equal(cat("lm_head.weight", 1).T, embed)
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors[f"{prefix}.norm.weight"]
        )

    def unpad(tensor, dim):
        """Check that the padding of ``dim`` is zero and remove it."""
        assert tensor.shape[dim] == padded
        assert torch.all(tensor.narrow(dim, HIDDEN, padded - HIDDEN) == 0)
        return tensor.narrow(dim, 0, HIDDEN)

    q, kv = 7 * HEAD_DIM, HEAD_DIM  # per rank at TP 2
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{prefix}.layers.{layer}"
        qkv = [unpad(s[f"{ours}.self_attn.qkv_proj_weight"], 0) for s in per_rank]
        bias = [s[f"{ours}.self_attn.qkv_proj_bias"] for s in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} weight of layer {layer}"
            )
            b = torch.cat([x[start : start + size] for x in bias], dim=0)
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"]), (
                f"{leaf} bias of layer {layer}"
            )
        # Each rank holds the full O projection and the full MLP weights.
        for shards in per_rank:
            assert torch.equal(
                unpad(shards[f"{ours}.self_attn.o_proj_weight"], 1).T,
                tensors[f"{hf}.self_attn.o_proj.weight"],
            )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                assert torch.equal(
                    shards[f"{ours}.{norm}.weight"], tensors[f"{hf}.{norm}.weight"]
                )
            for proj, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                assert torch.equal(
                    unpad(shards[f"{ours}.mlp.{proj}_weight"], dim).T,
                    tensors[f"{hf}.mlp.{proj}.weight"],
                ), f"{proj} of layer {layer}"


@pytest.fixture(scope="module")
def hf_references():
    """The FP32 and BF16 HF references of the tiny checkpoint."""
    fp32 = _reference.build_tiny_reference()
    bf16 = copy.deepcopy(fp32).to(torch.bfloat16)
    return {torch.float32: fp32, torch.bfloat16: bf16}


def _hf_logits(references, ids: torch.Tensor) -> dict:
    """Return the FP32 and BF16 HF logits of every position of ``ids``.

    Returns:
        ``{dtype: [len(ids), vocab] float32 logits}``.
    """
    out = {}
    for dtype, model in references.items():
        with torch.no_grad():
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
        out[dtype] = logits.float()
    return out


@pytest.mark.timeout(1800)
def test_logits_match_hf(lnc_executor, hf_references):
    """Prefill, segmented prefill and batch-2 decode match the HF reference.

    The prefill cases compare the logits of every prompt position, and the
    decode case the logits of each decode step of the two sequences.
    """
    _lnc, executor = lnc_executor
    torch.manual_seed(42)
    a_ids = torch.randint(0, VOCAB, (A_PROMPT + DECODE_STEPS,))
    b_ids = torch.randint(0, VOCAB, (B_PROMPT + DECODE_STEPS,))
    ref_a = _hf_logits(hf_references, a_ids)
    ref_b = _hf_logits(hf_references, b_ids)

    # Sequence A: one prefill step, padded to the bucket with write slot -1.
    positions = torch.arange(A_BUCKET)
    slots = _slots(A_BLOCKS, positions)
    slots[A_PROMPT:] = -1
    input_ids = torch.zeros(A_BUCKET, dtype=torch.long)
    input_ids[:A_PROMPT] = a_ids[:A_PROMPT]
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(A_BLOCKS), slots, BLOCK_SIZE, A_BUCKET
    )
    ours_a_prefill = _run(
        executor, "step", input_ids, positions, meta, torch.arange(A_PROMPT)
    ).float()
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"

    # Sequence B: segmented prefill in two chunks. The second chunk is padded.
    table_b = _block_table(B_BLOCKS)
    ours_b_chunks = []
    for start in (0, CHUNK):
        n = min(CHUNK, B_PROMPT - start)
        positions = torch.arange(start, start + CHUNK)
        slots = _slots(B_BLOCKS, positions.clamp(max=B_PROMPT - 1))
        slots[n:] = -1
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
        logits = _run(executor, "step", input_ids, positions, meta, torch.arange(n))
        ours_b_chunks.append(logits.float())
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "B padding write reached the last KV block"

    # Batch-2 decode of A and B, teacher-forced with the reference tokens.
    table = _block_table(A_BLOCKS, B_BLOCKS)
    ours_decode, ref_decode = [], {dtype: [] for dtype in ref_a}
    for s in range(DECODE_STEPS):
        positions = torch.tensor([A_PROMPT + s, B_PROMPT + s])
        slots = torch.cat(
            [_slots(A_BLOCKS, positions[:1]), _slots(B_BLOCKS, positions[1:])]
        )
        input_ids = torch.stack([a_ids[A_PROMPT + s], b_ids[B_PROMPT + s]])
        meta = _reference.attn_metadata(NUM_LAYERS, table, slots, BLOCK_SIZE, 1)
        logits = _run(executor, "step", input_ids, positions, meta, torch.arange(2))
        ours_decode.append(logits.float())
        for dtype in ref_decode:
            ref_decode[dtype].append(
                torch.stack([ref_a[dtype][A_PROMPT + s], ref_b[dtype][B_PROMPT + s]])
            )

    fp32, bf16 = torch.float32, torch.bfloat16
    assert_close_three_way(
        ref_a[fp32][:A_PROMPT],
        ref_a[bf16][:A_PROMPT],
        ours_a_prefill,
        name="tiny/prefill",
    )
    assert_close_three_way(
        [ref_b[fp32][:CHUNK], ref_b[fp32][CHUNK:B_PROMPT]],
        [ref_b[bf16][:CHUNK], ref_b[bf16][CHUNK:B_PROMPT]],
        ours_b_chunks,
        name="tiny/segmented_prefill",
    )
    assert_close_three_way(
        ref_decode[fp32], ref_decode[bf16], ours_decode, name="tiny/decode_batch2"
    )
