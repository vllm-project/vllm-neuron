# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny end-to-end Molmo text decoder on 4 CPU ranks (TP 4). CPU only.

The test saves a tiny random checkpoint with the Molmo key layout: the decoder
of Molmo-7B-D-0924 (head_dim 128, 4 KV heads, a QKV bias, an intermediate size
of 37888, RoPE theta 1e6, an untied head) with 2 layers, 8 Q heads and a
1024-token vocabulary, in FP32 like the pinned checkpoint, plus the 128 extra
embedding rows and one vision backbone tensor, which the load must skip. TP 4
gives each rank 2 Q heads and 1 KV head, and a 4736-column MLP shard in 2
kernel chunks, as the integration test at TP 4. Each rank parses the config
with the checkpoint's remote config class, builds the model through the
factory on the meta device, runs the production ``load_weights`` and moves to
the CPU, as the model runner does.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors, cast to BF16.
2. ``test_bound_caches_are_the_only_kv_tensors``: after ``bind_kv_cache``, the
   bound K and V caches of each layer are the only module tensors on the KV
   storage. The compiled forward takes each module tensor as a graph input,
   and the model runner keeps the caches of all layers in one buffer, so a
   second tensor on the memory of a cache (a stored view) fails the trace.
3. ``test_logits_match_hf``: the model runs the CPU fallback paths of the
   kernels, and its logits match the HF reference (the remote ``Molmo``
   module, FP32 and BF16, three-way, see ``_assert_cpu_close``) for:

   - sequence A, 300 prompt tokens, one prefill step padded to 320 tokens.
     The 20 padding tokens have the write slot -1, and the test checks that
     they do not write the last KV block;
   - sequence B, 1000 prompt tokens, segmented prefill in two 512-token
     chunks. The second chunk attends to the cached K/V of the first one;
   - 3 decode steps of A and B together (batch 2), teacher-forced, which
     write the paged KV cache in place.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/molmo/test/unit -v
"""

import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron.accuracy.tensor_compare import compare_tensors_three_way
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo_reference")

TP = 4
NUM_LAYERS = _reference.TINY_CONFIG["num_hidden_layers"]
VOCAB = _reference.TINY_CONFIG["vocab_size"]
HIDDEN = _reference.TINY_CONFIG["hidden_size"]
HEAD_DIM = HIDDEN // _reference.TINY_CONFIG["num_attention_heads"]
NUM_KV_HEADS = _reference.TINY_CONFIG["num_key_value_heads"]
Q_PER_RANK = _reference.TINY_CONFIG["num_attention_heads"] // TP
BRANCH = _reference.TINY_CONFIG["intermediate_size"] // 2
CHUNKS = [(0, 4096), (4096, 640)]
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

# The CPU accuracy rule. On CPU, ``NF.qkv_proj`` runs its torch fallback
# (``_torch_qkv_impl``), which computes the fused RMSNorm, the QKV bias and
# RoPE in BF16, where HF Molmo normalizes and rotates in FP32. On this tiny
# checkpoint the CPU logits therefore have about 1.4 times the RMS error of the
# HF BF16 reference against FP32 (sigma-ratio 1.36 to 1.43 for the three
# groups below) and a different error distribution (Bhattacharyya coefficient
# 0.96), so the BC criterion of ``assert_close_three_way`` does not apply on
# CPU. The test keeps its worst-case bounds for each input and bounds the
# aggregate sigma-ratio of each group.
MAX_LINF_RATIO = 5.0  # the default of assert_close_three_way
MAX_L2_RATIO = 3.0  # the default of assert_close_three_way
MAX_SIGMA_RATIO = 1.6


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_molmo")))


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
        if kind == "kv_tensors":
            # The names of the module tensor attributes on a KV cache storage,
            # one per line, as UTF-8 bytes (the executor returns tensors).
            storages = {
                cache.untyped_storage().data_ptr()
                for pair in self.caches.values()
                for cache in pair
            }
            names = sorted(
                f"{module_name}.{attr}"
                for module_name, module in self.model.named_modules()
                for attr, value in vars(module).items()
                if isinstance(value, torch.Tensor)
                and value.untyped_storage().data_ptr() in storages
            )
            return torch.tensor(list("\n".join(names).encode()), dtype=torch.uint8)
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed KV caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    Factory = _local_src.load().MolmoForCausalLM
    # The remote config class of the checkpoint, as vLLM loads it.
    hf_config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    assert type(hf_config).__name__ == "MolmoConfig"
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


def _assert_cpu_close(baseline, expected, actual, name: str) -> None:
    """Assert the CPU accuracy rule (``MAX_*`` above) for a group of logits.

    Args:
        baseline: FP32 HF logits, one tensor per input.
        expected: BF16 HF logits, one tensor per input.
        actual: The logits of this model, one tensor per input.
        name: Name of the group in the messages.
    """
    base_errors, tgt_errors = [], []
    for i, (b, e, a) in enumerate(zip(baseline, expected, actual, strict=True)):
        r = compare_tensors_three_way(b, e, a, name=f"{name}[{i}]")
        assert r.tgt_linf < MAX_LINF_RATIO * r.base_linf, (
            f"{name}[{i}]: L-inf error {r.tgt_linf:.5f} is not below "
            f"{MAX_LINF_RATIO}x the BF16 reference error {r.base_linf:.5f}"
        )
        assert r.tgt_l2 < MAX_L2_RATIO * r.base_l2, (
            f"{name}[{i}]: L2 error {r.tgt_l2:.5f} is not below "
            f"{MAX_L2_RATIO}x the BF16 reference error {r.base_l2:.5f}"
        )
        base_errors.append(torch.as_tensor(r.base_errors).flatten())
        tgt_errors.append(torch.as_tensor(r.tgt_errors).flatten())
    base_rms = torch.cat(base_errors).double().pow(2).mean().sqrt()
    tgt_rms = torch.cat(tgt_errors).double().pow(2).mean().sqrt()
    sigma_ratio = (tgt_rms / base_rms).item()
    print(f"{name}: sigma-ratio {sigma_ratio:.3f}")
    assert sigma_ratio < MAX_SIGMA_RATIO, (
        f"{name}: sigma-ratio {sigma_ratio:.3f} is not below {MAX_SIGMA_RATIO}"
    )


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
    """The rank shards put together give the checkpoint tensors in BF16."""
    tensors = _reference.read_tensors(tiny_checkpoint, "model.", torch.bfloat16)
    names = [
        "language_model.embed_tokens.weight",
        "lm_head.weight",
        "language_model.norm.weight",
    ]
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        names += [
            f"{ours}.self_attn.qkv_proj_weight",
            f"{ours}.self_attn.qkv_bias",
            f"{ours}.self_attn.o_proj_weight",
            f"{ours}.self_attn.input_layernorm.weight",
            f"{ours}.mlp.post_attention_layernorm.weight",
        ]
        for c in range(len(CHUNKS)):
            names += [
                f"{ours}.mlp.gate_proj_weights.{c}",
                f"{ours}.mlp.up_proj_weights.{c}",
                f"{ours}.mlp.down_proj_weights.{c}",
            ]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]
    for shards in per_rank:
        for name, value in shards.items():
            assert value.dtype == torch.bfloat16, f"{name} is {value.dtype}"

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    p = _reference.HF_TEXT_PREFIX
    # The embedding and the head are [vocab / TP, hidden] on each rank. The
    # extra embedding rows of the image tokens are not loaded.
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0), tensors[f"{p}.wte.embedding"]
    )
    assert torch.equal(cat("lm_head.weight", 0), tensors[f"{p}.ff_out.weight"])
    for shards in per_rank:
        assert torch.equal(
            shards["language_model.norm.weight"], tensors[f"{p}.ln_f.weight"]
        )

    q = Q_PER_RANK * HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{p}.blocks.{layer}"
        qkv = [s[f"{ours}.self_attn.qkv_proj_weight"] for s in per_rank]
        bias = [s[f"{ours}.self_attn.qkv_bias"] for s in per_rank]
        for w, b in zip(qkv, bias):
            assert w.shape == (HIDDEN, q + 2 * HEAD_DIM)
            assert b.shape == (q + 2 * HEAD_DIM,)
        # att_proj rows: [Q of all heads | K of all KV heads | V of all KV heads].
        # Rank r holds KV head r (TP 4, 4 KV heads).
        rebuilt_w = torch.cat(
            [torch.cat([w[:, :q] for w in qkv], dim=1)]
            + [w[:, q : q + HEAD_DIM] for w in qkv]
            + [w[:, q + HEAD_DIM :] for w in qkv],
            dim=1,
        )
        rebuilt_b = torch.cat(
            [torch.cat([b[:q] for b in bias])]
            + [b[q : q + HEAD_DIM] for b in bias]
            + [b[q + HEAD_DIM :] for b in bias]
        )
        assert torch.equal(rebuilt_w.T, tensors[f"{hf}.att_proj.weight"])
        assert torch.equal(rebuilt_b, tensors[f"{hf}.att_proj.bias"])
        o_full = cat(f"{ours}.self_attn.o_proj_weight", 0)
        assert torch.equal(o_full.T, tensors[f"{hf}.attn_out.weight"])
        for norm, hf_norm in (
            ("self_attn.input_layernorm", "attn_norm"),
            ("mlp.post_attention_layernorm", "ff_norm"),
        ):
            for shards in per_rank:
                assert torch.equal(
                    shards[f"{ours}.{norm}.weight"], tensors[f"{hf}.{hf_norm}.weight"]
                )

        def branch(kind):
            return torch.cat(
                [
                    shards[f"{ours}.mlp.{kind}_proj_weights.{c}"]
                    for shards in per_rank
                    for c in range(len(CHUNKS))
                ],
                dim=0 if kind == "down" else 1,
            )

        ff_proj = tensors[f"{hf}.ff_proj.weight"]
        assert torch.equal(branch("up").T, ff_proj[:BRANCH])
        assert torch.equal(branch("gate").T, ff_proj[BRANCH:])
        assert torch.equal(branch("down").T, tensors[f"{hf}.ff_out.weight"])


def test_bound_caches_are_the_only_kv_tensors(executor):
    """Each layer holds its bound K and V caches and no other KV tensor."""
    expected = sorted(
        f"language_model.layers.{layer}.self_attn.{name}"
        for layer in range(NUM_LAYERS)
        for name in ("k_cache", "v_cache")
    )
    executor.dispatch("kv_tensors")
    for rank, out in enumerate(executor.collect(timeout=900)):
        found = bytes(out.tolist()).decode().split("\n")
        assert found == expected, f"rank {rank}: KV storage held by {found}"


def _hf_logits(checkpoint_dir, sequences: list[tuple[torch.Tensor, list[int]]]):
    """Return the FP32 and BF16 HF logits of each sequence at its rows.

    Returns:
        ``{dtype: [[logits of row] for each sequence]}``.
    """
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _reference.load_hf_text_model(checkpoint_dir, dtype)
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
    assert logits.shape == (1, VOCAB)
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

    _assert_cpu_close(a_fp32[:1], a_bf16[:1], ours_a[:1], name="tiny/prefill")
    _assert_cpu_close(b_fp32[:2], b_bf16[:2], ours_b[:2], name="tiny/segmented_prefill")
    _assert_cpu_close(
        a_fp32[1:] + b_fp32[2:],
        a_bf16[1:] + b_bf16[2:],
        ours_a[1:] + ours_b[2:],
        name="tiny/decode_batch2",
    )


def test_reference_cached_decode_matches_full_forward(tiny_checkpoint):
    """The reference wrapper gives the same logits with and without a KV cache.

    The golden helpers run the reference with a KV cache, one token per step.
    """
    model = _reference.load_hf_text_model(tiny_checkpoint, torch.float32)
    torch.manual_seed(0)
    ids = torch.randint(0, VOCAB, (1, 12))
    with torch.no_grad():
        full = model(ids, use_cache=False).logits[0]
        out = model(ids[:, :8], cache_position=torch.arange(8), use_cache=True)
        rows = [out.logits[0, -1]]
        past = out.past_key_values
        for t in range(8, 12):
            out = model(
                ids[:, t : t + 1],
                past_key_values=past,
                cache_position=torch.tensor([t]),
                use_cache=True,
            )
            past = out.past_key_values
            rows.append(out.logits[0, -1])
    for i, row in enumerate(rows):
        torch.testing.assert_close(row, full[7 + i], rtol=1e-4, atol=1e-4)
