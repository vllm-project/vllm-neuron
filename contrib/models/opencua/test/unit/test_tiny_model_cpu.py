# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end text model on 4 CPU ranks (TP 4). CPU only.

The test saves a tiny random checkpoint in the OpenCUA layout: the layer
geometry of OpenCUA-7B (hidden size 3584, 28 Q heads, 4 KV heads, head_dim
128, MLP 18944, so TP 4 gives each rank 7 Q heads, 1 KV head and MLP chunks
of 4096 and 640 columns), 2 layers, a 1024-token vocabulary, an untied LM
head, the RoPE buffers and a few vision tower tensors that the load must
skip, and the pinned
``config.json`` with a tiny ``text_config``. Each rank reads the config with
the checkpoint's own config class (remote code), builds the model through the
factory on the meta device (with the keyword arguments that the model runner
passes for a checkpoint config with a ``vision_config``), runs the production
``load_weights`` and moves to the CPU, as the model runner does.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors exactly, including the MLP
   chunks.
2. ``test_logits_match_hf``: the model runs the CPU fallback paths of the
   kernels, and its logits match the HF text reference (FP32 and BF16,
   three-way) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens,
     at 8 positions up to the last prompt token. The 20 padding tokens have
     the write slot -1, and the test checks that they do not write the last
     KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks, at 4 positions of each chunk. The second chunk attends to the
     cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

   The CPU fallbacks of the prefill and decode attention kernels compute the
   attention scores and probabilities in BF16 (the softmax in FP32), as the
   HF eager attention does. The HF references of this test therefore use
   eager attention; HF's SDPA CPU kernel keeps the scores in FP32 and has a
   smaller BF16 error than any BF16 eager attention.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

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
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 4
NUM_LAYERS = _reference.TINY_TEXT_CONFIG["num_hidden_layers"]
VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
HEAD_DIM = 128
Q_PER_RANK = 7 * HEAD_DIM  # 28 Q heads at TP 4
KV_PER_RANK = HEAD_DIM  # 4 KV heads at TP 4: one per rank
# 18944 MLP columns, 4736 per rank, in chunks of 4096 and 640.
MLP_CHUNKS = [(0, 4096), (4096, 4736)]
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
# The prefill positions that the test checks: 8 of sequence A, up to its last
# prompt token, and 4 of each chunk of sequence B, up to the end of the chunk.
A_ROWS = [37, 74, 111, 148, 185, 222, 259, A_PROMPT - 1]
B_ROWS = [[127, 255, 383, CHUNK - 1], [639, 767, 895, B_PROMPT - 1]]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_cua")))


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

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

    Factory = _local_src.load().OpenCUAForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    assert type(hf_config).__name__ == "OpenCUAConfig"
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    # The checkpoint config has a vision_config, so the Neuron platform makes
    # an encoder config, and the model runner builds the model with these
    # keyword arguments. The text model does not use the encoder config.
    with torch.device("meta"):
        model = Factory.from_configs(
            hf_config=hf_config,
            text_neuron_config=neuron_config,
            encoder_neuron_config=EncoderNeuronConfig(),
        )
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
    prefix = "language_model.model"
    text_keys = [
        f"{prefix}.embed_tokens.weight",
        f"{prefix}.norm.weight",
        "language_model.lm_head.weight",
    ]
    for layer in range(NUM_LAYERS):
        hf = f"{prefix}.layers.{layer}"
        text_keys += [
            f"{hf}.self_attn.{leaf}.{kind}"
            for leaf in ("q_proj", "k_proj", "v_proj")
            for kind in ("weight", "bias")
        ]
        text_keys += [
            f"{hf}.self_attn.o_proj.weight",
            f"{hf}.input_layernorm.weight",
            f"{hf}.post_attention_layernorm.weight",
        ]
        text_keys += [
            f"{hf}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")
        ]
    tensors = _reference.read_tensors(tiny_checkpoint, text_keys)
    # The checkpoint has the layout of the pinned one: a separate LM head, a
    # RoPE buffer in each layer and vision tower tensors that the load skips.
    all_names = _reference.tensor_names(tiny_checkpoint)
    skipped = all_names - set(text_keys)
    assert sum(n.endswith(_reference.INV_FREQ) for n in skipped) == NUM_LAYERS
    assert any(n.startswith("vision_tower.") for n in skipped)
    assert all(
        n.endswith(_reference.INV_FREQ) or n.startswith("vision_tower.")
        for n in skipped
    )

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
        ]
        names += [
            f"{ours}.mlp.{proj}_chunks.{c}"
            for proj in ("gate_proj", "up_proj", "down_proj")
            for c in range(len(MLP_CHUNKS))
        ]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim, ranks=range(TP)):
        return torch.cat([per_rank[r][name] for r in ranks], dim=dim)

    embed = tensors[f"{prefix}.embed_tokens.weight"]
    assert torch.equal(cat("language_model.embed_tokens.weight", 0)[:VOCAB], embed)
    # Untied: the LM head is the checkpoint's lm_head, stored [in, out].
    assert torch.equal(
        cat("lm_head.weight", 1).T, tensors["language_model.lm_head.weight"]
    )
    assert not torch.equal(cat("lm_head.weight", 1).T, embed)
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors[f"{prefix}.norm.weight"]
        )

    q, kv = Q_PER_RANK, KV_PER_RANK
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{prefix}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        bias = [shards[f"{ours}.self_attn.qkv_proj_bias"] for shards in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([qkv[r][:, start : start + size] for r in range(TP)], 1)
            assert torch.equal(weight.T, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} weight of layer {layer}"
            )
            b = torch.cat([bias[r][start : start + size] for r in range(TP)], dim=0)
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"]), (
                f"{leaf} bias of layer {layer}"
            )
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            for shards in per_rank:
                assert torch.equal(
                    shards[f"{ours}.{norm}.weight"], tensors[f"{hf}.{norm}.weight"]
                )
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            # Each rank holds its columns as chunks: join the chunks of a rank,
            # then join the ranks.
            rank_parts = []
            for shards in per_rank:
                chunks = [shards[f"{ours}.mlp.{proj}_chunks.{c}"] for c in (0, 1)]
                for (s, e), chunk in zip(MLP_CHUNKS, chunks):
                    assert chunk.shape[dim] == e - s
                rank_parts.append(torch.cat(chunks, dim=dim))
            assert torch.equal(
                torch.cat(rank_parts, dim=dim).T, tensors[f"{hf}.mlp.{proj}.weight"]
            ), f"{proj} of layer {layer}"


def _hf_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 HF logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_text_reference(
            checkpoint_dir, dtype, attn_implementation="eager"
        )
        out[dtype] = []
        for ids, rows in sequences:
            with torch.no_grad():
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
            out[dtype].append([logits[r].float() for r in rows])
        del model
    return out


@pytest.mark.timeout(1800)
def test_logits_match_hf(tiny_checkpoint, executor):
    """Prefill, segmented prefill and batch-2 decode match the HF reference."""
    torch.manual_seed(42)
    a_ids = torch.randint(0, VOCAB, (A_PROMPT + DECODE_STEPS,))
    b_ids = torch.randint(0, VOCAB, (B_PROMPT + DECODE_STEPS,))

    decode_a = [A_PROMPT + s for s in range(DECODE_STEPS)]
    decode_b = [B_PROMPT + s for s in range(DECODE_STEPS)]
    a_rows = A_ROWS + decode_a
    b_rows = B_ROWS[0] + B_ROWS[1] + decode_b
    ref = _hf_logits(tiny_checkpoint, [(a_ids, a_rows), (b_ids, b_rows)])
    (a_fp32, b_fp32), (a_bf16, b_bf16) = ref[torch.float32], ref[torch.bfloat16]

    ours_a, ours_b = [], []

    # Sequence A: one prefill step, padded to the bucket with write slot -1.
    positions = torch.arange(A_BUCKET)
    slots = _slots(A_BLOCKS, positions)
    slots[A_PROMPT:] = -1
    input_ids = torch.zeros(A_BUCKET, dtype=torch.long)
    input_ids[:A_PROMPT] = a_ids[:A_PROMPT]
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(A_BLOCKS), slots, BLOCK_SIZE, A_BUCKET
    )
    logits = _run(executor, "step", input_ids, positions, meta, torch.tensor(A_ROWS))
    ours_a += [row.float() for row in logits]
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"

    # Sequence B: segmented prefill in two chunks. The second chunk is padded.
    table_b = _block_table(B_BLOCKS)
    for chunk, start in enumerate((0, CHUNK)):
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
        rows = torch.tensor(B_ROWS[chunk]) - start
        logits = _run(executor, "step", input_ids, positions, meta, rows)
        ours_b += [row.float() for row in logits]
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

    na, nb = len(A_ROWS), len(B_ROWS[0]) + len(B_ROWS[1])
    assert len(ours_a) == len(a_rows) and len(ours_b) == len(b_rows)
    assert_close_three_way(a_fp32[:na], a_bf16[:na], ours_a[:na], name="tiny/prefill")
    assert_close_three_way(
        b_fp32[:nb], b_bf16[:nb], ours_b[:nb], name="tiny/segmented_prefill"
    )
    assert_close_three_way(
        a_fp32[na:] + b_fp32[nb:],
        a_bf16[na:] + b_bf16[nb:],
        ours_a[na:] + ours_b[nb:],
        name="tiny/decode_batch2",
    )
