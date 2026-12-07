# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end text model on 4 CPU ranks (TP 4). CPU only.

The test saves a tiny random checkpoint with the HuggingFace
``Qwen2_5_VLForConditionalGeneration`` class: the head geometry of
Qwen2.5-VL-3B-Instruct (16 Q heads, 2 KV heads, head_dim 128, so TP 4 gives
4 Q heads and 1 KV head per rank, and two ranks share each KV head), 2
layers, a 1024-token vocabulary, tied embeddings, and a one-block vision
tower that the load must skip. Each rank builds the model through the factory
on the meta device (with the keyword arguments that the model runner passes
for a checkpoint config with a ``vision_config``), runs the production
``load_weights`` and moves to the CPU, as the model runner does.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors exactly, the two ranks that
   share a KV head hold the same K and V shards, and the LM head is the tied
   embedding.
2. ``test_logits_match_hf``: the model runs the CPU fallback paths of the
   kernels, and its logits match the HF model (FP32 and BF16, three-way) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens.
     The 20 padding tokens have the write slot -1, and the test checks that
     they do not write the last KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks. The second chunk attends to the cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_5_vl/test/unit -v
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
    name = "contrib_qwen2_5_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_vl_reference")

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
Q_PER_RANK = 4 * HEAD_DIM  # 16 Q heads at TP 4
KV_PER_RANK = HEAD_DIM  # 1 KV head per rank, shared by 2 ranks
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
    return _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_vl")))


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

    Factory = _local_src.load().Qwen2_5_VLForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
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
    text_keys = ["model.embed_tokens.weight", "model.norm.weight"]
    for layer in range(NUM_LAYERS):
        hf = f"model.layers.{layer}"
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
    # The checkpoint has the layout of the pinned one: no lm_head tensor (the
    # embeddings are tied) and a vision tower that the load skips.
    all_names = _reference.tensor_names(tiny_checkpoint)
    assert "lm_head.weight" not in all_names
    assert any(name.startswith("visual.") for name in all_names)
    assert set(text_keys) == {
        name for name in all_names if not name.startswith("visual.")
    }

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

    def cat(name, dim, ranks=range(TP)):
        return torch.cat([per_rank[r][name] for r in ranks], dim=dim)

    embed = tensors["model.embed_tokens.weight"]
    assert torch.equal(cat("language_model.embed_tokens.weight", 0)[:VOCAB], embed)
    # Tied embeddings: the LM head is the embedding matrix.
    assert torch.equal(cat("lm_head.weight", 1).T, embed)
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors["model.norm.weight"]
        )

    q, kv = Q_PER_RANK, KV_PER_RANK
    # Ranks 0 and 1 share KV head 0, ranks 2 and 3 share KV head 1.
    kv_owners = (0, 2)
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"model.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        bias = [shards[f"{ours}.self_attn.qkv_proj_bias"] for shards in per_rank]
        for leaf, start, size, ranks in (
            ("q_proj", 0, q, range(TP)),
            ("k_proj", q, kv, kv_owners),
            ("v_proj", q + kv, kv, kv_owners),
        ):
            weight = torch.cat([qkv[r][:, start : start + size] for r in ranks], 1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} weight of layer {layer}"
            )
            b = torch.cat([bias[r][start : start + size] for r in ranks], dim=0)
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"]), (
                f"{leaf} bias of layer {layer}"
            )
        for a, b in ((0, 1), (2, 3)):
            assert torch.equal(qkv[a][:, q:], qkv[b][:, q:]), (
                f"ranks {a} and {b} hold different K/V shards in layer {layer}"
            )
            assert torch.equal(bias[a][q:], bias[b][q:])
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
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"


def _hf_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 HF logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_hf_reference(checkpoint_dir, dtype)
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

    a_rows = [A_PROMPT - 1] + [A_PROMPT + s for s in range(DECODE_STEPS)]
    b_rows = [CHUNK - 1, B_PROMPT - 1] + [B_PROMPT + s for s in range(DECODE_STEPS)]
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
