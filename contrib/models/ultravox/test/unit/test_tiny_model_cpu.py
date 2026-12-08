# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end Ultravox text models on 8 CPU ranks (TP 8). CPU only.

The test saves two tiny random checkpoints (``test/ultravox_reference.py``),
each with 32 Q heads and 8 KV heads, so TP 8 gives each rank 4 Q heads and 1
KV head, and with the ``llama3`` RoPE scaling:

- ``bundled``: the layout of ultravox-v0_4. The text decoder (hidden size
  4096, head_dim 128, 2 layers) is in the Ultravox checkpoint under
  ``language_model.*`` with a separate ``language_model.lm_head.weight``, next
  to projector tensors that the load must skip.
- ``tied``: the layout of ultravox-v0_5-llama-3_2-1b. The config's
  ``text_model_id`` names a separate Llama checkpoint (hidden size 2048,
  head_dim 64, 1 layer, tied embeddings, ``model.*`` keys).

Both are BF16, as the real checkpoints. Each rank builds both models through
the factory on the meta device, runs the production ``load_weights`` and moves
to the CPU, as the model runner does.

1. The BF16 shards of the 8 ranks put back together give the checkpoint
   tensors exactly, for both layouts.
2. The logits match the HF ``LlamaForCausalLM`` reference (FP32 and BF16,
   three-way):

   - ``bundled``: sequence A, 300 prompt tokens, one prefill step padded to
     320 tokens, where the 20 padding tokens have the write slot -1 and must
     not write the last KV block; sequence B, 1000 prompt tokens, segmented
     prefill in two 512-token chunks, the second attending to the cached K/V
     of the first; then 3 decode steps of A and B together (batch 2),
     teacher-forced, which write the paged KV cache in place.
   - ``tied``: a 200-token prefill padded to 256 tokens and 3 decode steps.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ultravox/test/unit -v
"""

import importlib.util
import os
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
    name = "contrib_ultravox_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ultravox_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU fallback paths (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 8
CONFIGS = {
    "bundled": _reference.TINY_TEXT_CONFIG,
    "tied": _reference.TINY_TIED_TEXT_CONFIG,
}
VOCAB = _reference.TINY_TEXT_CONFIG["vocab_size"]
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
T_PROMPT, T_BUCKET = 200, 256
DECODE_STEPS = 3


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_ultravox")
    return {
        "bundled": _reference.save_tiny_checkpoint(str(root / "bundled")),
        "tied": _reference.save_tiny_text_model_id_checkpoint(str(root / "tied")),
    }


class _Harness(nn.Module):
    """Hold the models and their KV caches on one rank."""

    def __init__(self, models: dict, caches: dict):
        super().__init__()
        self.models = nn.ModuleDict(models)
        self.caches = caches

    def forward(self, kind, name, *args):
        model = self.models[name]
        if kind == "step":
            input_ids, positions, metadata, sampling_positions = args
            return model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
            )
        if kind == "last_block_abs_max":
            return torch.stack(
                [
                    cache[NUM_BLOCKS - 1].float().abs().max()
                    for pair in self.caches[name].values()
                    for cache in pair
                ]
            )
        if kind == "params":
            params = dict(model.named_parameters())
            return tuple(params[p].detach().clone() for p in args[0])
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_models(checkpoints: dict) -> nn.Module:
    """Build each model with the production sequence and bind zeroed KV caches."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().UltravoxModel
    models, caches = {}, {}
    for name, checkpoint_dir in checkpoints.items():
        neuron_config = NeuronConfig()
        # Return the full-vocabulary logits instead of sampled tokens.
        neuron_config.on_device_sampling_config = None
        with torch.device("meta"):
            # The factory reads config.json of the checkpoint directory.
            model = Factory.from_configs(checkpoint_dir, neuron_config)
        model.load_weights(checkpoint_dir, torch.device("cpu"), None)
        model = model.to("cpu").eval()
        on_meta = [n for n, p in model.named_parameters() if p.is_meta]
        assert not on_meta, f"Parameters left on meta: {on_meta[:4]}"

        caches[name] = {}
        for spec in model.get_kv_spec().layers:
            shape = (NUM_BLOCKS, spec.num_kv_heads, BLOCK_SIZE, spec.head_size)
            caches[name][spec.name] = [
                torch.zeros(shape, dtype=spec.dtype),
                torch.zeros(shape, dtype=spec.dtype),
            ]
        model.bind_kv_cache(caches[name])
        models[name] = model
    return _Harness(models, caches)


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
def executor(checkpoints):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_models, checkpoints),
        device="cpu",
    )


def _text_tensors(checkpoint_dir: str) -> tuple[dict, str]:
    """Return the BF16 text decoder tensors of a checkpoint and their prefix."""
    text_dir, prefix, raw_text = _reference.text_source(checkpoint_dir)
    tied = bool(raw_text.get("tie_word_embeddings", False))
    names = _reference.text_keys(_reference.weight_map_of(text_dir), prefix, tied)
    return _reference.read_tensors(text_dir, names, torch.bfloat16), prefix


@pytest.mark.parametrize("name", ["bundled", "tied"])
def test_weight_shards_reconstruct_checkpoint(checkpoints, executor, name):
    """The rank shards put together give the checkpoint tensors exactly."""
    config = CONFIGS[name]
    num_layers = config["num_hidden_layers"]
    head_dim = config.get("head_dim") or (
        config["hidden_size"] // config["num_attention_heads"]
    )
    tensors, prefix = _text_tensors(checkpoints[name])
    params = [
        "language_model.embed_tokens.weight",
        "lm_head.weight",
        "language_model.norm.weight",
    ]
    for layer in range(num_layers):
        ours = f"language_model.layers.{layer}"
        params += [
            f"{ours}.self_attn.qkv_proj_weight",
            f"{ours}.self_attn.o_proj_weight",
            f"{ours}.input_layernorm.weight",
            f"{ours}.post_attention_layernorm.weight",
            f"{ours}.mlp.gate_proj_weight",
            f"{ours}.mlp.up_proj_weight",
            f"{ours}.mlp.down_proj_weight",
        ]
    executor.dispatch("params", name, params)
    per_rank = [dict(zip(params, out)) for out in executor.collect(timeout=900)]

    def cat(param, dim):
        return torch.cat([shards[param] for shards in per_rank], dim=dim)

    hf_model = f"{prefix}model"
    embed = tensors[f"{hf_model}.embed_tokens.weight"]
    assert torch.equal(cat("language_model.embed_tokens.weight", 0)[:VOCAB], embed)
    lm_head = (
        embed
        if config.get("tie_word_embeddings")
        else tensors[f"{prefix}lm_head.weight"]
    )
    assert torch.equal(cat("lm_head.weight", 0)[:VOCAB], lm_head)
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors[f"{hf_model}.norm.weight"]
        )

    # Per rank at TP 8: 4 Q heads and 1 KV head.
    q, kv = 4 * head_dim, head_dim
    for layer in range(num_layers):
        ours = f"language_model.layers.{layer}"
        hf = f"{hf_model}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} weight of layer {layer}"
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
            full = cat(f"{ours}.mlp.{proj}_weight", dim)
            assert torch.equal(full.T, tensors[f"{hf}.mlp.{proj}.weight"]), (
                f"{proj} of layer {layer}"
            )


def _hf_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 HF logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_text_reference(checkpoint_dir, dtype)
        out[dtype] = []
        for ids, rows in sequences:
            with torch.no_grad():
                logits = model(ids.unsqueeze(0), use_cache=False).logits[0]
            out[dtype].append([logits[r].float() for r in rows])
        del model
    return out


def test_logits_match_hf(checkpoints, executor):
    """Prefill, segmented prefill and batch-2 decode match the HF reference."""
    name = "bundled"
    num_layers = CONFIGS[name]["num_hidden_layers"]
    torch.manual_seed(42)
    a_ids = torch.randint(0, VOCAB, (A_PROMPT + DECODE_STEPS,))
    b_ids = torch.randint(0, VOCAB, (B_PROMPT + DECODE_STEPS,))

    a_rows = [A_PROMPT - 1] + [A_PROMPT + s for s in range(DECODE_STEPS)]
    b_rows = [CHUNK - 1, B_PROMPT - 1] + [B_PROMPT + s for s in range(DECODE_STEPS)]
    ref = _hf_logits(checkpoints[name], [(a_ids, a_rows), (b_ids, b_rows)])
    (a_fp32, b_fp32), (a_bf16, b_bf16) = ref[torch.float32], ref[torch.bfloat16]

    ours_a, ours_b = [], []

    # Sequence A: one prefill step, padded to the bucket with write slot -1.
    positions = torch.arange(A_BUCKET)
    slots = _slots(A_BLOCKS, positions)
    slots[A_PROMPT:] = -1
    input_ids = torch.zeros(A_BUCKET, dtype=torch.long)
    input_ids[:A_PROMPT] = a_ids[:A_PROMPT]
    meta = _reference.attn_metadata(
        num_layers, _block_table(A_BLOCKS), slots, BLOCK_SIZE, A_BUCKET
    )
    logits = _run(
        executor, "step", name, input_ids, positions, meta, torch.tensor([A_PROMPT - 1])
    )
    ours_a.append(logits[0].float())
    last_block = _run(executor, "last_block_abs_max", name)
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
            num_layers,
            table_b,
            slots,
            BLOCK_SIZE,
            CHUNK,
            cached_seq_len=start,
            kv_segment_size=CHUNK,
        )
        logits = _run(
            executor, "step", name, input_ids, positions, meta, torch.tensor([n - 1])
        )
        ours_b.append(logits[0].float())
    last_block = _run(executor, "last_block_abs_max", name)
    assert torch.all(last_block == 0), "B padding write reached the last KV block"

    # Batch-2 decode of A and B, teacher-forced with the reference tokens.
    table = _block_table(A_BLOCKS, B_BLOCKS)
    for s in range(DECODE_STEPS):
        positions = torch.tensor([A_PROMPT + s, B_PROMPT + s])
        slots = torch.cat(
            [_slots(A_BLOCKS, positions[:1]), _slots(B_BLOCKS, positions[1:])]
        )
        input_ids = torch.stack([a_ids[A_PROMPT + s], b_ids[B_PROMPT + s]])
        meta = _reference.attn_metadata(num_layers, table, slots, BLOCK_SIZE, 1)
        logits = _run(
            executor, "step", name, input_ids, positions, meta, torch.arange(2)
        )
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


def test_tied_logits_match_hf(checkpoints, executor):
    """The text_model_id layout with tied embeddings matches the HF reference."""
    name = "tied"
    assert os.path.isdir(
        _reference.read_config_json(checkpoints[name])["text_model_id"]
    )
    num_layers = CONFIGS[name]["num_hidden_layers"]
    torch.manual_seed(7)
    ids = torch.randint(0, VOCAB, (T_PROMPT + DECODE_STEPS,))
    rows = [T_PROMPT - 1] + [T_PROMPT + s for s in range(DECODE_STEPS)]
    ref = _hf_logits(checkpoints[name], [(ids, rows)])

    ours = []
    positions = torch.arange(T_BUCKET)
    slots = _slots(A_BLOCKS, positions)
    slots[T_PROMPT:] = -1
    input_ids = torch.zeros(T_BUCKET, dtype=torch.long)
    input_ids[:T_PROMPT] = ids[:T_PROMPT]
    table = _block_table(A_BLOCKS)
    meta = _reference.attn_metadata(num_layers, table, slots, BLOCK_SIZE, T_BUCKET)
    logits = _run(
        executor, "step", name, input_ids, positions, meta, torch.tensor([T_PROMPT - 1])
    )
    ours.append(logits[0].float())
    for s in range(DECODE_STEPS):
        positions = torch.tensor([T_PROMPT + s])
        meta = _reference.attn_metadata(
            num_layers, table, _slots(A_BLOCKS, positions), BLOCK_SIZE, 1
        )
        logits = _run(
            executor,
            "step",
            name,
            ids[T_PROMPT + s : T_PROMPT + s + 1],
            positions,
            meta,
            torch.arange(1),
        )
        ours.append(logits[0].float())

    assert_close_three_way(
        ref[torch.float32][0], ref[torch.bfloat16][0], ours, name="tiny/tied"
    )
