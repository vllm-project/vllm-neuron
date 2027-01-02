# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny H2OVL-Mississippi model on 4 CPU ranks (TP 4, encoder TP 2 x DP 2). CPU only.

The test saves a tiny random checkpoint with the H2OVL key names
(``h2ovl_chat_reference.save_tiny_checkpoint``). Each rank builds the model of
``src/model.py`` on the meta device, runs the production ``load_weights`` and
moves to the CPU, as the model runner does. The kernels run their torch paths.
The tiny geometry keeps the parts that the real model needs at TP 16: a head
size of 80 padded to 128, 2 Q heads and 1 shared KV head on each rank, a
vocabulary (2001) that does not divide by the TP degree, the fp32 partial
MLP output, 17 vision rows padded to 128, the encoder DP split of the tiles,
the pixel shuffle and ``mlp1``.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 4 ranks
   put back together give the checkpoint tensors exactly, and the head and
   vocabulary pads are zero.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   image tokens of a 3-tile image into the encoder cache, and they match the
   vision reference (FP32 and BF16, three-way), for a cache block that holds
   more rows than the image (the layout that the model runner gives a contrib
   model) and for blocks that hold one tile each. The pad tile of the 4-tile
   bucket writes only the scratch block.
3. ``test_image_prefill_and_decode_match_reference``: one prefill step of an
   image prompt, padded to a 64-token bucket with the write slot -1, with the
   image tokens merged through the encoder slot mapping, then 3 decode steps
   on the paged KV cache. The logits match the transformers
   ``MistralForCausalLM`` with the reference image tokens (three-way), and the
   padding writes do not reach the last KV block.
4. ``test_images_of_one_step_split_into_bucket_runs``: three images (2, 2 and
   1 tiles) in one ``embed_multimodal`` call, as the runner can give the
   images of several requests in one step, run as two encoder runs that fit
   the 4-tile bucket, and each image's tokens match the reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/h2ovl_chat/test/unit -v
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
    name = "contrib_h2ovl_chat_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("h2ovl_chat_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 4
ENCODER_TP = 2
ENCODER_DP = 2
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
VOCAB = TEXT["vocab_size"]
HEAD_DIM = HIDDEN // TEXT["num_attention_heads"]
PADDED_HEAD_DIM = 128
Q_HEADS_PER_RANK = TEXT["num_attention_heads"] // TP
KV_REPLICAS = TP // TEXT["num_key_value_heads"]
TILE = VISION["image_size"]
TILE_PATCHES = (TILE // VISION["patch_size"]) ** 2
TOKENS_PER_TILE = _reference.TINY_TOKENS_PER_TILE
NUM_TILES = 3

# One tile in each encoder attention block, and a 4-block bucket (2 tiles on
# each encoder DP rank).
ENCODER_BLOCK = TILE_PATCHES
ENCODER_BUCKET = 4 * ENCODER_BLOCK
# Cache block sizes: the model runner gives a contrib model blocks of
# encoder_attention_block_size rows (merge factor 1), which hold more rows
# than an image here. Blocks of one tile each are the other layout.
CACHE_BLOCK_SIZES = (ENCODER_BLOCK, TOKENS_PER_TILE)
CACHE_BLOCKS = 8

KV_BLOCK_SIZE = 16
# Block 0 is the null block of padding writes. The sequence uses blocks 1-4.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 64
DECODE_TOKENS = [11, 503, 1999]

# Image token ids of the tiny prompt. The real ids are not in the tiny
# vocabulary, so the prompt uses its own.
IMG_CONTEXT_ID = 7
IMG_START_ID, IMG_END_ID = 5, 6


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
            block_size, pixels, tiles, hashes = args
            cache = self.encoder_caches[block_size]
            cache.clear()
            cache.buffer.zero_()
            self.model.embed_multimodal(
                pixel_values_flat=pixels,
                image_num_patches=torch.tensor(tiles),
                encoder_cache=cache,
                mm_hashes=list(hashes),
            )
            rows = [
                torch.cat(
                    [
                        cache.buffer[block, :real]
                        for block, real in zip(
                            cache.get_block_ids(h), cache.get_tokens_per_block(h)
                        )
                    ]
                )
                for h in hashes
            ]
            used = sorted({b for h in hashes for b in cache.get_block_ids(h)})
            return (
                torch.cat(rows),
                torch.tensor(used),
                torch.tensor([b for b in cache.get_block_ids(hashes[0])]),
                torch.tensor(cache.get_tokens_per_block(hashes[0])),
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

    model_cls = _local_src.load("model").H2OVLChatModel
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
    path = str(tmp_path_factory.mktemp("tiny_h2ovl_chat"))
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


def _pixels(num_tiles: int, seed: int) -> torch.Tensor:
    """Random tiles in the pixel range of the ImageNet normalization."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(num_tiles, 3, TILE, TILE, generator=gen)


def _reference_image_tokens(checkpoint_dir, pixel_values, dtype):
    """Return the reference image tokens ``[tiles * 4, hidden]`` in FP32."""
    config = _reference.read_config(checkpoint_dir)
    return _reference.image_features(
        checkpoint_dir, config, pixel_values, dtype
    ).float()


def _unpad_heads(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``[heads * 128, N]`` padded rows into the real rows and the pad rows."""
    half, padded_half = HEAD_DIM // 2, PADDED_HEAD_DIM // 2
    heads = rows.reshape(-1, PADDED_HEAD_DIM, rows.shape[-1])
    real = torch.cat(
        [heads[:, :half], heads[:, padded_half : padded_half + half]], dim=1
    )
    pad = torch.cat([heads[:, half:padded_half], heads[:, padded_half + half :]], dim=1)
    return real.reshape(-1, rows.shape[-1]), pad


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.tiny_state()
    text = "language_model.model"
    vision = "vision_model"
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_weight",
        "visual.patch_bias",
        "visual.class_embedding",
        "visual.position_embedding",
        "visual.mlp1_norm.weight",
        "visual.mlp1_norm.bias",
        "visual.mlp1.fc1_weight",
        "visual.mlp1.fc1_bias",
        "visual.mlp1.fc2_weight",
        "visual.mlp1.fc2_bias",
    ]
    text_leaves = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_leaves = [
        "attn.qkv_weight",
        "attn.qkv_bias",
        "attn.proj_weight",
        "attn.proj_bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
        "norm1.weight",
        "norm1.bias",
        "ls1",
        "ls2",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(VISION["num_hidden_layers"]):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in vision_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]
    encoder_ranks = [per_rank[r] for r in range(ENCODER_TP)]

    def cat(name, dim, ranks=per_rank):
        return torch.cat([shards[name] for shards in ranks], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    # Vocabulary-sharded embedding and padded LM head: the real rows come
    # back, and the pad rows are zero.
    embed = cat("language_model.embed_tokens.weight", 0)
    assert torch.equal(embed[:VOCAB], tensors[f"{text}.embed_tokens.weight"])
    assert torch.all(embed[VOCAB:] == 0)
    lm_head = cat("lm_head.weight", 1)
    assert lm_head.shape == (HIDDEN, TP * 512)
    assert torch.equal(lm_head[:, :VOCAB].T, tensors["language_model.lm_head.weight"])
    assert torch.all(lm_head[:, VOCAB:] == 0)
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    q_cols = Q_HEADS_PER_RANK * PADDED_HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        q_rows, k_rows, v_rows = [], [], []
        for rank, shards in enumerate(per_rank):
            fused = shards[f"{ours}.self_attn.qkv_proj_weight"].T
            q, pad_q = _unpad_heads(fused[:q_cols])
            k, pad_k = _unpad_heads(fused[q_cols : q_cols + PADDED_HEAD_DIM])
            v, pad_v = _unpad_heads(fused[q_cols + PADDED_HEAD_DIM :])
            for pad in (pad_q, pad_k, pad_v):
                assert torch.all(pad == 0), f"pad rows of rank {rank}"
            q_rows.append(q)
            # Each KV head sits on KV_REPLICAS ranks.
            if rank % KV_REPLICAS == 0:
                k_rows.append(k)
                v_rows.append(v)
            else:
                assert torch.equal(k, k_rows[-1]) and torch.equal(v, v_rows[-1])
        assert torch.equal(torch.cat(q_rows), tensors[f"{hf}.self_attn.q_proj.weight"])
        assert torch.equal(torch.cat(k_rows), tensors[f"{hf}.self_attn.k_proj.weight"])
        assert torch.equal(torch.cat(v_rows), tensors[f"{hf}.self_attn.v_proj.weight"])

        o_real, o_pad = _unpad_heads(cat(f"{ours}.self_attn.o_proj_weight", 0))
        assert torch.all(o_pad == 0)
        assert torch.equal(o_real.T, tensors[f"{hf}.self_attn.o_proj.weight"])
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    emb = f"{vision}.embeddings"
    patch = tensors[f"{emb}.patch_embedding.weight"]
    same_on_each_rank("visual.patch_weight", patch.reshape(patch.shape[0], -1).T)
    same_on_each_rank("visual.patch_bias", tensors[f"{emb}.patch_embedding.bias"])
    same_on_each_rank(
        "visual.class_embedding", tensors[f"{emb}.class_embedding"].reshape(-1)
    )
    same_on_each_rank(
        "visual.position_embedding",
        tensors[f"{emb}.position_embedding"].reshape(TILE_PATCHES + 1, -1),
    )
    same_on_each_rank("visual.mlp1_norm.weight", tensors["mlp1.0.weight"])
    same_on_each_rank("visual.mlp1_norm.bias", tensors["mlp1.0.bias"])
    # The encoder TP group is ranks (0, 1) and (2, 3); both groups hold the
    # same shards.
    for group in ((0, 1), (2, 3)):
        ranks = [per_rank[r] for r in group]
        assert torch.equal(
            cat("visual.mlp1.fc1_weight", 1, ranks).T, tensors["mlp1.1.weight"]
        )
        assert torch.equal(
            cat("visual.mlp1.fc1_bias", 0, ranks), tensors["mlp1.1.bias"]
        )
        assert torch.equal(
            cat("visual.mlp1.fc2_weight", 0, ranks).T, tensors["mlp1.3.weight"]
        )
    same_on_each_rank("visual.mlp1.fc2_bias", tensors["mlp1.3.bias"])

    vh = VISION["hidden_size"]
    local = vh // ENCODER_TP
    for layer in range(VISION["num_hidden_layers"]):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.encoder.layers.{layer}"
        qkv = tensors[f"{hf}.attn.qkv.weight"]
        bias = tensors[f"{hf}.attn.qkv.bias"]
        for part in range(3):
            w = torch.cat(
                [
                    shards[f"{ours}.attn.qkv_weight"][
                        :, part * local : (part + 1) * local
                    ]
                    for shards in encoder_ranks
                ],
                dim=1,
            ).T
            assert torch.equal(w, qkv[part * vh : (part + 1) * vh]), f"qkv {part}"
            b = torch.cat(
                [
                    shards[f"{ours}.attn.qkv_bias"][part * local : (part + 1) * local]
                    for shards in encoder_ranks
                ]
            )
            assert torch.equal(b, bias[part * vh : (part + 1) * vh]), f"bias {part}"
        assert torch.equal(
            cat(f"{ours}.attn.proj_weight", 0, encoder_ranks).T,
            tensors[f"{hf}.attn.proj.weight"],
        )
        same_on_each_rank(f"{ours}.attn.proj_bias", tensors[f"{hf}.attn.proj.bias"])
        same_on_each_rank(f"{ours}.norm1.weight", tensors[f"{hf}.norm1.weight"])
        same_on_each_rank(f"{ours}.norm1.bias", tensors[f"{hf}.norm1.bias"])
        same_on_each_rank(f"{ours}.ls1", tensors[f"{hf}.ls1"])
        same_on_each_rank(f"{ours}.ls2", tensors[f"{hf}.ls2"])
        same_on_each_rank(f"{ours}.mlp.fc2_bias", tensors[f"{hf}.mlp.fc2.bias"])
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_weight", 1, encoder_ranks).T,
            tensors[f"{hf}.mlp.fc1.weight"],
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_bias", 0, encoder_ranks), tensors[f"{hf}.mlp.fc1.bias"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc2_weight", 0, encoder_ranks).T,
            tensors[f"{hf}.mlp.fc2.weight"],
        )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("block_size", CACHE_BLOCK_SIZES)
def test_image_encoder_matches_reference(tiny_checkpoint, executor, block_size):
    """The image tokens in the encoder cache match the vision reference."""
    pixels = _pixels(NUM_TILES, seed=7)
    ours, used, block_ids, tokens_per_block, buffer = _run(
        executor, "embed", block_size, pixels, [NUM_TILES], ("image",)
    )
    num_tokens = NUM_TILES * TOKENS_PER_TILE
    assert int(tokens_per_block.sum()) == num_tokens
    assert len(block_ids) == -(-num_tokens // block_size)

    ref = {
        dtype: _reference_image_tokens(tiny_checkpoint, pixels, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (num_tokens, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours.float()],
        name=f"tiny/image_encoder_block{block_size}",
    )
    # The pad rows of a partial block stay zero, and so do the free blocks.
    # The pad tile of the bucket writes only the scratch block (the last one).
    for block, real in zip(block_ids.tolist(), tokens_per_block.tolist()):
        assert torch.all(buffer[block, real:] == 0)
    for block in range(CACHE_BLOCKS - 1):
        if block not in used.tolist():
            assert torch.all(buffer[block] == 0), f"free block {block} was written"


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(blocks: list[int]) -> torch.Tensor:
    table = torch.full((1, MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _prompt_ids() -> list[int]:
    """A prompt with the 12 image tokens of the 3 tiles between text tokens."""
    text_before = [1, 100, 200, 300]
    text_after = [400, 500, 600, 700, 800]
    image = [IMG_START_ID] + [IMG_CONTEXT_ID] * (NUM_TILES * TOKENS_PER_TILE)
    return text_before + image + [IMG_END_ID] + text_after


@pytest.mark.timeout(1800)
def test_image_prefill_and_decode_match_reference(tiny_checkpoint, executor):
    """A prefill with the image merged, then 3 decode steps, match the reference."""
    block_size = CACHE_BLOCK_SIZES[0]
    pixels = _pixels(NUM_TILES, seed=7)
    _, _, block_ids, tokens_per_block, _ = _run(
        executor, "embed", block_size, pixels, [NUM_TILES], ("image",)
    )
    ids = _prompt_ids()
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    image_positions = [p for p, t in enumerate(ids) if t == IMG_CONTEXT_ID]

    # References: the transformers Mistral with the reference image tokens,
    # teacher-forced along DECODE_TOKENS.
    config = _reference.read_config(tiny_checkpoint)
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        image_tokens = _reference.image_features(tiny_checkpoint, config, pixels, dtype)
        model = _reference.build_text_model(
            tiny_checkpoint, config["llm_config"], dtype
        )
        logits = _reference.text_logits(
            model,
            ids,
            len(DECODE_TOKENS) + 1,
            image_embeds=image_tokens,
            image_token_id=IMG_CONTEXT_ID,
            teacher=DECODE_TOKENS,
        )
        ref[dtype] = [row[0] for row in logits]

    # Prefill: the bucket pads the prompt, and the pad tokens write slot -1.
    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # The cache row of each image token, in order. A text position holds
    # num_slots, which the merge skips.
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
        assert logits.shape == (1, VOCAB)
        ours.append(logits[0])

    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in ours],
        name="tiny/image_prefill_decode",
    )


@pytest.mark.timeout(1800)
def test_images_of_one_step_split_into_bucket_runs(tiny_checkpoint, executor):
    """Images of 2, 2 and 1 tiles in one call run as two encoder runs.

    The bucket holds 4 tiles, so the first two images run together and the
    third runs alone. Each image's tokens match the reference of that image.
    """
    tiles = [2, 2, 1]
    pixels = _pixels(sum(tiles), seed=11)
    hashes = ("one", "two", "three")
    ours, used, _, _, _ = _run(
        executor, "embed", CACHE_BLOCK_SIZES[1], pixels, tiles, hashes
    )
    assert len(used) == sum(tiles)

    starts = [0, 2, 4, 5]
    ref = {
        dtype: torch.cat(
            [
                _reference_image_tokens(
                    tiny_checkpoint, pixels[starts[i] : starts[i + 1]], dtype
                )
                for i in range(len(tiles))
            ]
        )
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours.float()],
        name="tiny/three_images_one_step",
    )
