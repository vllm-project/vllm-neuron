# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny NVLM-D model on 4 CPU ranks (TP 4, encoder TP 2 x encoder DP 2). CPU only.

The test saves a tiny random checkpoint with the NVLM-D key names
(``nvlm_d_reference.save_tiny_checkpoint``). Each rank builds the model of
``src/model.py`` on the meta device, runs the production ``load_weights`` and
moves to the CPU, as the model runner does. The kernels run their torch paths.
The tiny geometry keeps the parts that the real model needs at TP 64 with
encoder TP 8 and encoder DP 8: 1 Q head and 1 replicated KV head with a Q, K
and V bias on each rank; 5 vision heads and 1 zero head (3 on each encoder TP
rank) with the cross-rank QK norm; the tiles of one encoder run split over the
encoder DP ranks; 17 vision rows padded to a 128-row attention block; the
pixel shuffle and ``mlp1`` with its zero-padded ``fc2``.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors exactly.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   rows of a 3-tile image into the encoder cache, and they match the vision
   reference (FP32 and BF16, three-way), for cache blocks larger than the
   image (the layout that the model runner gives a contrib model) and for
   5-row blocks, where the image spans three blocks and the last one is
   partial.
3. ``test_image_prefill_and_decode_match_reference``: one prefill step of an
   image prompt with tile tags between the image rows, padded to a 64-token
   bucket with the write slot -1, with the image rows merged through the
   encoder slot mapping, then 3 decode steps on the paged KV cache. The logits
   match the transformers ``Qwen2ForCausalLM`` with the reference image rows
   (three-way), and the padding writes do not reach the last KV block.
4. ``test_images_of_one_step_split_into_bucket_runs``: three images of 2, 3
   and 1 tiles in one ``embed_multimodal`` call, as the runner gives the
   images of several requests in one step, run as two encoder runs that fit
   the 4-tile bucket, and each image's rows match the reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nvlm_d/test/unit -v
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
    name = "contrib_nvlm_d_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("nvlm_d_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 4
ENCODER_TP = 2
ENCODER_DP = TP // ENCODER_TP
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = HIDDEN // TEXT["num_attention_heads"]
TILE = VISION["image_size"]
TOKENS_PER_TILE = _reference.TINY_TOKENS_PER_TILE
NUM_TILES = 3

# One tile (17 rows) in each 128-row attention block, and a 4-block bucket:
# 2 blocks on each encoder DP rank.
ENCODER_BLOCK = 128
ENCODER_BUCKET = 4 * ENCODER_BLOCK
# Cache block sizes: the model runner gives a contrib model blocks of
# encoder_attention_block_size rows (merge factor 1), which hold more rows
# than an image here. 5-row blocks make an image span blocks, with a partial
# last block.
CACHE_BLOCK_SIZES = (ENCODER_BLOCK, 5)
CACHE_BLOCKS = 16

KV_BLOCK_SIZE = 16
# Block 0 is the null block of padding writes. The sequence uses blocks 1-4.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 64
DECODE_TOKENS = [11, 503, 1999]

# Text ids of the image prompt. Image token ids are not in the tiny
# vocabulary of the reference, so the prompt uses its own.
IMAGE_PAD_ID = 7
IMAGE_START_ID, IMAGE_END_ID = 5, 6
TILE_TAG_IDS = (21, 22, 23)


class _Harness(nn.Module):
    """Hold the model, its KV caches and one encoder cache per block size."""

    def __init__(self, model: nn.Module, caches: dict, encoder_caches: dict):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_caches = encoder_caches

    def forward(self, kind, *args):
        if kind == "params":
            params = dict(self.model.named_parameters())
            return tuple(params[name].detach().clone() for name in args[0])
        if kind == "embed":
            # One call with one or more images.
            block_size, pixels, tiles, hashes = args
            cache = self.encoder_caches[block_size]
            for mm_hash in hashes:
                if cache.contains(mm_hash):
                    cache.free(mm_hash)
            cache.reclaim_held()
            self.model.embed_multimodal(
                pixel_values_flat=pixels,
                image_num_patches=torch.tensor(tiles),
                encoder_cache=cache,
                mm_hashes=list(hashes),
            )
            block_ids = [torch.tensor(cache.get_block_ids(h)) for h in hashes]
            tokens = [torch.tensor(cache.get_tokens_per_block(h)) for h in hashes]
            return (
                torch.cat(block_ids),
                torch.cat(tokens),
                torch.tensor([len(b) for b in block_ids]),
                cache.buffer.clone(),
            )
        if kind == "step":
            block_size, input_ids, positions, metadata, sampling, slots = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling,
                encoder_embedding_buffer=self.encoder_caches[block_size].buffer,
                encoder_slot_mapping=slots,
            )
        if kind == "last_block_abs_max":
            return torch.stack(
                [
                    cache[NUM_KV_BLOCKS - 1].float().abs().max()
                    for pair in self.caches.values()
                    for cache in pair
                ]
            )
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    model_cls = _local_src.load("model").NVLMDModel
    hf_config = _reference.read_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=ENCODER_BLOCK,
        tp_size=ENCODER_TP,
        dp_size=ENCODER_DP,
    )
    with torch.device("meta"):
        model = model_cls.from_configs(
            hf_config,
            text_neuron_config=neuron_config,
            encoder_neuron_config=encoder_config,
        )
    model.load_weights(checkpoint_dir, torch.device("cpu"), None)
    model = model.to("cpu").eval()
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"Parameters left on meta: {on_meta[:4]}"

    caches = {}
    for spec in model.get_kv_spec().layers:
        shape = (NUM_KV_BLOCKS, spec.num_kv_heads, KV_BLOCK_SIZE, spec.head_size)
        caches[spec.name] = [
            torch.zeros(shape, dtype=spec.dtype),
            torch.zeros(shape, dtype=spec.dtype),
        ]
    model.bind_kv_cache(caches)
    encoder_caches = {
        size: EncoderCacheBlocks(
            num_blocks=CACHE_BLOCKS,
            block_size=size,
            fat_dim=HIDDEN,
            dtype=torch.bfloat16,
            device="cpu",
            min_hold_time_ms=0,
        )
        for size in CACHE_BLOCK_SIZES
    }
    return _Harness(model, caches, encoder_caches)


def _run(executor, *args):
    """Run one call on all ranks. The ranks must agree."""
    executor.dispatch(*args)
    outputs = executor.collect(timeout=1800)
    for rank, out in enumerate(outputs[1:], start=1):
        if isinstance(out, tuple):
            for a, b in zip(out, outputs[0]):
                assert torch.equal(a, b), f"rank {rank} differs from rank 0"
        else:
            assert torch.equal(out, outputs[0]), f"rank {rank} differs from rank 0"
    return outputs[0]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_nvlm_d"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=ENCODER_TP,
        encoder_dp_size=ENCODER_DP,
    )


def _random_tiles(count: int, seed: int) -> torch.Tensor:
    """Random tiles in the pixel range of the ImageNet normalization."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(count, 3, TILE, TILE, generator=gen)


def _reference_image_rows(checkpoint_dir, pixel_values, dtype):
    """Return the reference image rows ``[tiles * 4, hidden]`` in FP32."""
    config = _reference.read_config(checkpoint_dir)
    return _reference.image_features(
        checkpoint_dir, config, pixel_values, dtype
    ).float()


def _cached_rows(buffer, block_ids, tokens_per_block) -> torch.Tensor:
    """Read the real rows of an image's cache blocks, in order."""
    rows = [
        buffer[block, :real]
        for block, real in zip(block_ids.tolist(), tokens_per_block.tolist())
    ]
    return torch.cat(rows)


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.tiny_state()
    text = "language_model.model"
    vision = "vision_model"
    names = [
        "language_model.model.embed_tokens.weight",
        "language_model.model.norm.weight",
        "language_model.lm_head.weight",
        "visual.patch_weight",
        "visual.patch_bias",
        "visual.class_embedding",
        "visual.position_embedding",
        "visual.projector.ln_weight",
        "visual.projector.ln_bias",
        "visual.projector.fc1_weight",
        "visual.projector.fc2_weight",
    ]
    text_leaves = [
        "self_attn.qkv_proj_weight",
        "self_attn.qkv_proj_bias",
        "self_attn.o_proj_weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_leaves = [
        "norm1.weight",
        "attn.qkv_weight",
        "attn.q_norm_weight",
        "attn.k_norm_weight",
        "attn.proj_weight",
        "attn.proj_bias",
        "mlp.norm_weight",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
        "ls1",
        "ls2",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(VISION["num_hidden_layers"]):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in vision_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim, ranks=range(TP)):
        return torch.cat([per_rank[r][name] for r in ranks], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    # Text: TP 4. The vocabulary is sharded on rows.
    assert torch.equal(
        cat("language_model.model.embed_tokens.weight", 0),
        tensors[f"{text}.embed_tokens.weight"],
    )
    assert torch.equal(
        cat("language_model.lm_head.weight", 0),
        tensors["language_model.lm_head.weight"],
    )
    same_on_each_rank(
        "language_model.model.norm.weight", tensors[f"{text}.norm.weight"]
    )
    # 1 Q head and 1 KV head on each rank. KV head r // 2 is on rank r.
    q, kv = HEAD_DIM, HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        for rank in range(TP):
            w = per_rank[rank][f"{ours}.self_attn.qkv_proj_weight"]
            b = per_rank[rank][f"{ours}.self_attn.qkv_proj_bias"]
            kv_head = rank // 2
            for leaf, start, size, row in (
                ("q_proj", 0, q, rank * q),
                ("k_proj", q, kv, kv_head * kv),
                ("v_proj", q + kv, kv, kv_head * kv),
            ):
                full_w = tensors[f"{hf}.self_attn.{leaf}.weight"]
                full_b = tensors[f"{hf}.self_attn.{leaf}.bias"]
                assert torch.equal(
                    w[:, start : start + size].T, full_w[row : row + size]
                ), f"{leaf} weight of rank {rank}"
                assert torch.equal(b[start : start + size], full_b[row : row + size]), (
                    f"{leaf} bias of rank {rank}"
                )
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    # Vision: encoder TP 2 (ranks 0-1 and 2-3 hold the same shards).
    enc_ranks = range(ENCODER_TP)
    for rank in range(ENCODER_TP, TP):
        for name in names:
            if name.startswith("visual."):
                assert torch.equal(
                    per_rank[rank][name], per_rank[rank % ENCODER_TP][name]
                ), f"{name} differs across encoder DP ranks"
    patch = tensors[f"{vision}.embeddings.patch_embedding.weight"]
    same_on_each_rank("visual.patch_weight", patch.reshape(patch.shape[0], -1).T)
    same_on_each_rank(
        "visual.patch_bias", tensors[f"{vision}.embeddings.patch_embedding.bias"]
    )
    same_on_each_rank(
        "visual.class_embedding", tensors[f"{vision}.embeddings.class_embedding"]
    )
    same_on_each_rank(
        "visual.position_embedding",
        tensors[f"{vision}.embeddings.position_embedding"],
    )
    same_on_each_rank("visual.projector.ln_weight", tensors["mlp1.0.weight"])
    same_on_each_rank("visual.projector.ln_bias", tensors["mlp1.0.bias"])
    assert torch.equal(
        cat("visual.projector.fc1_weight", 1, enc_ranks).T, tensors["mlp1.1.weight"]
    )
    # fc2 holds zero columns past the output size (the kernel needs the input
    # size at the output).
    fc2 = cat("visual.projector.fc2_weight", 0, enc_ranks)
    assert torch.equal(fc2[:, :HIDDEN].T, tensors["mlp1.3.weight"])
    assert torch.all(fc2[:, HIDDEN:] == 0)

    vh = VISION["hidden_size"]
    vhd = vh // VISION["num_attention_heads"]
    padded = (VISION["num_attention_heads"] + VISION["num_dummy_heads"]) * vhd
    local = padded // ENCODER_TP
    for layer in range(VISION["num_hidden_layers"]):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.encoder.layers.{layer}"
        qkv = tensors[f"{hf}.attn.qkv.weight"]
        for block in range(3):
            rows = torch.cat(
                [
                    per_rank[r][f"{ours}.attn.qkv_weight"][
                        :, block * local : (block + 1) * local
                    ].T
                    for r in enc_ranks
                ]
            )
            assert torch.equal(rows, qkv[block * padded : (block + 1) * padded])
        for leaf, key in (
            ("attn.q_norm_weight", "attn.q_norm.weight"),
            ("attn.k_norm_weight", "attn.k_norm.weight"),
        ):
            assert torch.equal(
                cat(f"{ours}.{leaf}", 0, enc_ranks), tensors[f"{hf}.{key}"]
            )
        assert torch.equal(
            cat(f"{ours}.attn.proj_weight", 0, enc_ranks).T,
            tensors[f"{hf}.attn.proj.weight"],
        )
        same_on_each_rank(f"{ours}.attn.proj_bias", tensors[f"{hf}.attn.proj.bias"])
        same_on_each_rank(f"{ours}.norm1.weight", tensors[f"{hf}.norm1.weight"])
        same_on_each_rank(f"{ours}.mlp.norm_weight", tensors[f"{hf}.norm2.weight"])
        same_on_each_rank(f"{ours}.ls1", tensors[f"{hf}.ls1"])
        same_on_each_rank(f"{ours}.ls2", tensors[f"{hf}.ls2"])
        same_on_each_rank(f"{ours}.mlp.fc2_bias", tensors[f"{hf}.mlp.fc2.bias"])
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_weight", 1, enc_ranks).T,
            tensors[f"{hf}.mlp.fc1.weight"],
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_bias", 0, enc_ranks), tensors[f"{hf}.mlp.fc1.bias"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc2_weight", 0, enc_ranks).T,
            tensors[f"{hf}.mlp.fc2.weight"],
        )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("block_size", CACHE_BLOCK_SIZES)
def test_image_encoder_matches_reference(tiny_checkpoint, executor, block_size):
    """The image rows in the encoder cache match the vision reference."""
    pixels = _random_tiles(NUM_TILES, seed=7)
    block_ids, tokens_per_block, _, buffer = _run(
        executor, "embed", block_size, pixels, [NUM_TILES], ["image"]
    )
    num_tokens = NUM_TILES * TOKENS_PER_TILE
    assert int(tokens_per_block.sum()) == num_tokens
    assert len(block_ids) == -(-num_tokens // block_size)
    ours = _cached_rows(buffer, block_ids, tokens_per_block).float()

    ref = {
        dtype: _reference_image_rows(tiny_checkpoint, pixels, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (num_tokens, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours],
        name=f"tiny/image_encoder_block{block_size}",
    )
    # The pad rows of a partial block stay zero, and so do the free blocks
    # (the last block is the scratch block of the pad tiles).
    used = set(block_ids.tolist())
    for block, real in zip(block_ids.tolist(), tokens_per_block.tolist()):
        assert torch.all(buffer[block, real:] == 0)
    for block in range(CACHE_BLOCKS - 1):
        if block not in used:
            assert torch.all(buffer[block] == 0), f"free block {block} was written"


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(blocks: list[int]) -> torch.Tensor:
    table = torch.full((1, MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _prompt_ids() -> list[int]:
    """A prompt with 3 tiles: each tile tag, then the 4 image rows of the tile."""
    text_before = [1, 100, 200, 300]
    text_after = [400, 500, 600, 700, 800]
    image = [IMAGE_START_ID]
    for tag in TILE_TAG_IDS:
        image += [tag] + [IMAGE_PAD_ID] * TOKENS_PER_TILE
    return text_before + image + [IMAGE_END_ID] + text_after


@pytest.mark.timeout(1800)
def test_image_prefill_and_decode_match_reference(tiny_checkpoint, executor):
    """A prefill with the image merged, then 3 decode steps, match the reference."""
    block_size = CACHE_BLOCK_SIZES[0]
    pixels = _random_tiles(NUM_TILES, seed=7)
    block_ids, tokens_per_block, _, _ = _run(
        executor, "embed", block_size, pixels, [NUM_TILES], ["image"]
    )
    ids = _prompt_ids()
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    image_positions = [p for p, t in enumerate(ids) if t == IMAGE_PAD_ID]

    # References: the transformers Qwen2 with the reference image rows,
    # teacher-forced along DECODE_TOKENS.
    config = _reference.read_config(tiny_checkpoint)
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        image_rows = _reference.image_features(tiny_checkpoint, config, pixels, dtype)
        model = _reference.build_text_model(
            tiny_checkpoint, config["llm_config"], dtype
        )
        logits = _reference.text_logits(
            model,
            ids,
            len(DECODE_TOKENS) + 1,
            image_embeds=image_rows,
            image_token_id=IMAGE_PAD_ID,
            teacher=DECODE_TOKENS,
        )
        ref[dtype] = [row[0] for row in logits]

    # Prefill: the bucket pads the prompt, and the pad tokens write slot -1.
    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # The cache row of each image row, in order. A text position (including
    # the tile tags) holds num_slots, which the merge skips.
    num_slots = CACHE_BLOCKS * block_size
    rows = torch.cat(
        [
            block * block_size + torch.arange(real)
            for block, real in zip(block_ids.tolist(), tokens_per_block.tolist())
        ]
    )
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    encoder_slots[torch.tensor(image_positions)] = rows.to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    ours = [
        _run(
            executor,
            "step",
            block_size,
            input_ids,
            positions,
            meta,
            torch.tensor([prompt_len - 1]),
            encoder_slots,
        )[0]
    ]
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"

    # Decode: one token per step at the next position.
    for step, token in enumerate(DECODE_TOKENS):
        position = prompt_len + step
        meta = _reference.attn_metadata(
            NUM_LAYERS,
            _block_table(SEQ_BLOCKS),
            _slots(SEQ_BLOCKS, torch.tensor([position])),
            KV_BLOCK_SIZE,
            1,
        )
        logits = _run(
            executor,
            "step",
            block_size,
            torch.tensor([token]),
            torch.tensor([position]),
            meta,
            torch.tensor([0]),
            torch.full((1,), num_slots, dtype=torch.int32),
        )
        ours.append(logits[0])

    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in ours],
        name="tiny/image_prefill_decode",
    )


@pytest.mark.timeout(1800)
def test_images_of_one_step_split_into_bucket_runs(tiny_checkpoint, executor):
    """Images of 2, 3 and 1 tiles in one call run as two encoder runs.

    The bucket holds 4 tiles, so the runs are the first image, then the
    second and third images. Each image's rows match the reference of that
    image alone.
    """
    tiles = [2, 3, 1]
    pixels = _random_tiles(sum(tiles), seed=11)
    hashes = ["one", "two", "three"]
    block_size = CACHE_BLOCK_SIZES[1]
    block_ids, tokens_per_block, blocks_per_image, buffer = _run(
        executor, "embed", block_size, pixels, tiles, hashes
    )
    assert len(set(block_ids.tolist())) == len(block_ids)

    ours, ref32, ref16 = [], [], []
    start_block, start_tile = 0, 0
    for count, num_blocks in zip(tiles, blocks_per_image.tolist()):
        image_blocks = block_ids[start_block : start_block + num_blocks]
        image_tokens = tokens_per_block[start_block : start_block + num_blocks]
        ours.append(_cached_rows(buffer, image_blocks, image_tokens).float())
        image_pixels = pixels[start_tile : start_tile + count]
        ref32.append(
            _reference_image_rows(tiny_checkpoint, image_pixels, torch.float32)
        )
        ref16.append(
            _reference_image_rows(tiny_checkpoint, image_pixels, torch.bfloat16)
        )
        start_block += num_blocks
        start_tile += count
    assert_close_three_way(
        [torch.cat(ref32)],
        [torch.cat(ref16)],
        [torch.cat(ours)],
        name="tiny/three_images_one_step",
    )
