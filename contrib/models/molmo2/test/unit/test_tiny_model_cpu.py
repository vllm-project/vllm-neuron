# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end Molmo2 text model on 4 CPU ranks (TP 4). CPU only.

The test saves a tiny random checkpoint with the Molmo2 key layout: 2 layers,
hidden size 1024, 8 Q heads and 2 KV heads of dimension 128, intermediate size
2048, the fused ``att_proj`` and ``ff_proj`` tensors, the per-head QK norm, an
untied head over 2048 tokens and a token embedding of 2048 + 16 rows in two
parts, in FP32 like the pinned checkpoint, plus one vision tensor that the
load must skip. TP 4 gives each rank 2 Q heads and 1 KV head that 2 ranks
share, as TP 16 does for Molmo2-8B (32 Q heads, 8 KV heads). Each rank parses
the config with the registered config class, builds the model through the
factory on the meta device, runs the production ``load_weights`` and moves to
the CPU, as the model runner does.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors cast to BF16 exactly, and
   the two ranks that share a KV head hold the same K and V rows.
2. ``test_logits_match_hf``: the model runs the CPU fallback paths of the
   kernels, and its logits match the HF Qwen3 reference of the tests (FP32
   and BF16, three-way) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens.
     The 20 padding tokens have the write slot -1, and the test checks that
     they do not write the last KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks. The second chunk attends to the cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

   The prefill checks compare the logits of every prompt row (300 for A, 1000
   for B over both chunks). The prompts draw token ids from all 2064
   embedding rows, so they also use the rows of the second embedding part.
3. ``test_reference_keeps_fp32_rope_frequencies``: the BF16 HF reference has
   BF16 weights and the FP32 RoPE inverse frequencies of the FP32 reference
   and of this model's rotary embedding.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo2/test/unit -v
"""

import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo2_reference")

TP = 4
TEXT = _reference.TINY_TEXT_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
VOCAB = TEXT["vocab_size"]
ROWS = VOCAB + TEXT["additional_vocab_size"]  # 2064 embedding rows, 516 per rank
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]
INTERMEDIATE = TEXT["intermediate_size"]
Q_HEADS, KV_HEADS = TEXT["num_attention_heads"], TEXT["num_key_value_heads"]
Q_PER_RANK = Q_HEADS // TP  # 2
KV_REPLICAS = TP // KV_HEADS  # 2 ranks share each KV head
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
    return _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_molmo2")))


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

    # Each rank parses the config with the class that plugin.register()
    # registers in every vLLM process.
    _reference.register_config_class()
    Factory = _local_src.load().Molmo2ForConditionalGeneration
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


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
    )


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors in BF16 exactly."""
    tensors = _reference.read_tensors(
        tiny_checkpoint, _reference.text_tensor_prefixes(), torch.bfloat16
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
            f"{ours}.self_attn.o_proj_weight",
            f"{ours}.self_attn.q_norm.weight",
            f"{ours}.self_attn.k_norm.weight",
            f"{ours}.attn_norm.weight",
            f"{ours}.ff_norm.weight",
            f"{ours}.mlp.gate_proj_weight",
            f"{ours}.mlp.up_proj_weight",
            f"{ours}.mlp.down_proj_weight",
        ]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]
    for shards in per_rank:
        for name, value in shards.items():
            assert value.dtype == torch.bfloat16, f"{name} is {value.dtype}"

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    p = _reference.HF_TEXT_PREFIX
    # The embedding is [2064 / TP, hidden] on each rank: the two parts.
    embed = cat("language_model.embed_tokens.weight", 0)
    assert embed.shape == (ROWS, HIDDEN)
    assert torch.equal(embed[:VOCAB], tensors[f"{p}.wte.embedding"])
    assert torch.equal(embed[VOCAB:], tensors[f"{p}.wte.new_embedding"])
    head = cat("lm_head.weight", 0)
    assert head.shape == (VOCAB, HIDDEN)
    assert torch.equal(head, tensors[_reference.HF_LM_HEAD])
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors[f"{p}.ln_f.weight"]
        )

    q, kv = Q_PER_RANK * HEAD_DIM, HEAD_DIM
    q_total, kv_total = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{p}.blocks.{layer}"
        att_proj = tensors[f"{hf}.self_attn.att_proj.weight"]
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        for w in qkv:
            assert w.shape == (HIDDEN, q + 2 * kv)
        q_full = torch.cat([w[:, :q] for w in qkv], dim=1)
        assert torch.equal(q_full.T, att_proj[:q_total]), f"Q of layer {layer}"
        # Ranks 2r and 2r + 1 hold KV head r.
        for head_idx in range(KV_HEADS):
            ranks = range(head_idx * KV_REPLICAS, (head_idx + 1) * KV_REPLICAS)
            rows = slice(head_idx * HEAD_DIM, (head_idx + 1) * HEAD_DIM)
            k_ref = att_proj[q_total : q_total + kv_total][rows]
            v_ref = att_proj[q_total + kv_total :][rows]
            for rank in ranks:
                assert torch.equal(qkv[rank][:, q : q + kv].T, k_ref)
                assert torch.equal(qkv[rank][:, q + kv :].T, v_ref)
        o_full = cat(f"{ours}.self_attn.o_proj_weight", 0)
        assert torch.equal(o_full.T, tensors[f"{hf}.self_attn.attn_out.weight"])
        for ours_norm, hf_norm in (
            ("self_attn.q_norm", "self_attn.q_norm"),
            ("self_attn.k_norm", "self_attn.k_norm"),
            ("attn_norm", "attn_norm"),
            ("ff_norm", "ff_norm"),
        ):
            for shards in per_rank:
                assert torch.equal(
                    shards[f"{ours}.{ours_norm}.weight"],
                    tensors[f"{hf}.{hf_norm}.weight"],
                )
        ff_proj = tensors[f"{hf}.mlp.ff_proj.weight"]
        up = cat(f"{ours}.mlp.up_proj_weight", 1)
        gate = cat(f"{ours}.mlp.gate_proj_weight", 1)
        assert torch.equal(up.T, ff_proj[:INTERMEDIATE]), f"up of layer {layer}"
        assert torch.equal(gate.T, ff_proj[INTERMEDIATE:]), f"gate of layer {layer}"
        down = cat(f"{ours}.mlp.down_proj_weight", 0)
        assert torch.equal(down.T, tensors[f"{hf}.mlp.ff_out.weight"])


def _hf_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 HF logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_tiny_text_reference(checkpoint_dir, dtype)
        out[dtype] = []
        for ids, rows in sequences:
            with torch.no_grad():
                logits = model(ids.unsqueeze(0), use_cache=False).logits[0]
            out[dtype].append([logits[r].float() for r in rows])
        del model
    return out


@pytest.mark.timeout(1800)
def test_logits_match_hf(tiny_checkpoint, executor):
    """Prefill, segmented prefill and batch-2 decode match the HF reference."""
    torch.manual_seed(42)
    a_ids = torch.randint(0, ROWS, (A_PROMPT + DECODE_STEPS,))
    b_ids = torch.randint(0, ROWS, (B_PROMPT + DECODE_STEPS,))
    # The prompts use the rows of the second embedding part.
    assert (a_ids >= VOCAB).any() and (b_ids >= VOCAB).any()

    # Every prompt row, then the decode rows.
    a_rows = list(range(A_PROMPT + DECODE_STEPS))
    b_rows = list(range(B_PROMPT + DECODE_STEPS))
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
    logits = _run(executor, "step", input_ids, positions, meta, torch.arange(A_PROMPT))
    assert logits.shape == (A_PROMPT, VOCAB)
    ours_a.extend(logits.float().unbind(0))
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
        logits = _run(executor, "step", input_ids, positions, meta, torch.arange(n))
        assert logits.shape == (n, VOCAB)
        ours_b.extend(logits.float().unbind(0))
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

    assert len(ours_a) == len(a_rows) and len(ours_b) == len(b_rows)
    assert_close_three_way(
        a_fp32[:A_PROMPT], a_bf16[:A_PROMPT], ours_a[:A_PROMPT], name="tiny/prefill"
    )
    assert_close_three_way(
        b_fp32[:B_PROMPT],
        b_bf16[:B_PROMPT],
        ours_b[:B_PROMPT],
        name="tiny/segmented_prefill",
    )
    assert_close_three_way(
        a_fp32[A_PROMPT:] + b_fp32[B_PROMPT:],
        a_bf16[A_PROMPT:] + b_bf16[B_PROMPT:],
        ours_a[A_PROMPT:] + ours_b[B_PROMPT:],
        name="tiny/decode_batch2",
    )


def test_reference_keeps_fp32_rope_frequencies(tiny_checkpoint):
    """The BF16 reference casts the weights only, not the RoPE frequencies."""
    fp32 = _reference.load_tiny_text_reference(tiny_checkpoint, torch.float32)
    bf16 = _reference.load_tiny_text_reference(tiny_checkpoint, torch.bfloat16)
    assert {p.dtype for p in bf16.parameters()} == {torch.bfloat16}
    for name in ("inv_freq", "original_inv_freq"):
        ours = getattr(bf16.model.rotary_emb, name)
        assert ours.dtype == torch.float32, name
        assert torch.equal(ours, getattr(fp32.model.rotary_emb, name)), name

    config = _local_src.load("config").Molmo2TextConfig.from_configs(
        _reference.read_config_json(tiny_checkpoint)
    )
    rope = _local_src.load("model").Molmo2RotaryEmbedding(config)
    assert rope.inv_freq.dtype == torch.float32
    assert torch.allclose(rope.inv_freq, fp32.model.rotary_emb.inv_freq, rtol=1e-6)
