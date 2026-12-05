# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny MonkeyOCRv2 model on 2 CPU ranks (text TP 2). CPU only.

The test saves a tiny random checkpoint with the MonkeyOCRv2 key names
(``monkeyocrv2_reference.save_tiny_checkpoint``). Each rank builds the model of
``src/model.py`` on the meta device, runs the production ``load_weights`` and
moves to the CPU, as the model runner does. The kernels run their torch paths.
The reference is the checkpoint's own HF model on the same checkpoint. The
tiny geometry keeps the parts that the real model needs: 2 Q heads and 1 KV
head on each rank, the QK norm, the fused vision ``qkv`` tensor, the SwiGLU
vision MLP, the interleaved 2D vision RoPE and the 2 x 2 merger.

The vision encoder runs in two layouts of the 2 ranks: encoder TP 2 (the
vision heads and widths shard over the ranks) and encoder DP 2 (each rank
encodes one of the attention blocks, as the encoder DP 8 of the tested setup).

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   image tokens of two images (8 x 12 and 6 x 6 patches, in two attention
   blocks of 128 patches) into the encoder cache, and they match the HF
   vision tower (FP32 and BF16, three-way), for cache blocks of 128 rows (the
   layout that the model runner gives a contrib model, larger than an image)
   and of 8 rows.
3. ``test_image_prefill_and_decode_match_reference``: one prefill step of a
   prompt with the two images, padded to a 64-token bucket with the write
   slot -1, with the image tokens merged through the encoder slot mapping,
   then 3 decode steps on the paged KV cache. The logits match the HF model
   (three-way), and the padding writes do not reach the last KV block.
4. ``test_images_of_one_step_split_into_bucket_runs``: three images in one
   ``embed_multimodal`` call that need three attention blocks run as two
   encoder runs of the two-block bucket, and each image's tokens match the HF
   vision tower.
5. ``test_video_and_bad_grids_are_rejected``: a video input, an image grid
   with ``t != 1`` and an image larger than every attention block raise a
   ``ValueError`` before any cache block is allocated.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/monkeyocrv2/test/unit -v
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
from vllm_neuron.utils.executor import MPExecutor, _worker_pool


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_monkeyocrv2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("monkeyocrv2_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
TEXT = _reference.TINY_TEXT
VISION = _reference.TINY_VISION
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]
PATCH_DIM = 3 * 14 * 14
IMAGE_TOKEN_ID = _reference.IMAGE_TOKEN_ID

#: The two test images, as (t, h, w) patch grids: 96 and 36 patches, 24 and 9
#: image tokens. 96 + 36 > 128, so they take one attention block each.
GRIDS = [(1, 8, 12), (1, 6, 6)]
ENCODER_BLOCK = 128
ENCODER_BUCKET = 2 * ENCODER_BLOCK
#: The model runner gives a contrib model cache blocks of
#: encoder_attention_block_size rows, which hold more rows than an image here.
#: Blocks of 8 rows are the other layout.
CACHE_BLOCK_SIZES = (ENCODER_BLOCK, 8)
CACHE_BLOCKS = 8
#: (encoder TP, encoder DP) layouts of the 2 ranks.
ENCODER_LAYOUTS = {"encoder_tp2": (2, 1), "encoder_dp2": (1, 2)}

KV_BLOCK_SIZE = 16
# Block 0 is the null block of padding writes. The sequence uses blocks 1-4.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 64
DECODE_TOKENS = [11, 503, 999]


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
            block_size, pixels, grids, hashes = args
            cache = self.encoder_caches[block_size]
            self.model.embed_multimodal(
                pixel_values=pixels,
                image_grid_thw=torch.tensor(grids),
                encoder_cache=cache,
                mm_hashes=list(hashes),
            )
            # The executor returns a flat tuple of tensors, so the block lists
            # of the images go out concatenated, with the count of each image.
            block_ids = [cache.get_block_ids(h) for h in hashes]
            return (
                torch.tensor([b for ids in block_ids for b in ids]),
                torch.tensor(
                    [n for h in hashes for n in cache.get_tokens_per_block(h)]
                ),
                torch.tensor([len(ids) for ids in block_ids]),
                cache.buffer.clone(),
            )
        if kind == "reject":
            # Each call must raise a ValueError with the expected text before
            # it allocates a cache block. Returns one flag for each call.
            cache = self.encoder_caches[ENCODER_BLOCK]
            free = cache.num_free_blocks
            flags = []
            for kwargs, expected in zip(*args):
                try:
                    self.model.embed_multimodal(encoder_cache=cache, **kwargs)
                    flags.append(False)
                except ValueError as e:
                    flags.append(expected in str(e))
            flags.append(cache.num_free_blocks == free)
            return torch.tensor(flags)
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


def _load_tiny_model(checkpoint_dir: str, encoder_tp: int) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    factory = _local_src.load().MonkeyOCRv2ForCausalLM
    hf_config = _reference.hf_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=ENCODER_BLOCK,
        tp_size=encoder_tp,
        dp_size=TP // encoder_tp,
    )
    with torch.device("meta"):
        model = factory.from_configs(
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


def _split_blocks(block_ids, tokens_per_block, blocks_per_image):
    """Split the concatenated block lists of ``embed`` into one per image."""
    sizes = blocks_per_image.tolist()
    return list(block_ids.split(sizes)), list(tokens_per_block.split(sizes))


@pytest.fixture(scope="module", params=sorted(ENCODER_LAYOUTS))
def encoder_layout(request):
    """The (encoder TP, encoder DP) layout of the 2 ranks."""
    return ENCODER_LAYOUTS[request.param]


@pytest.fixture(scope="module")
def executor(encoder_layout, tiny_checkpoint):
    """Two CPU ranks with one encoder layout.

    The worker pool keeps its workers for the same world size and does not
    rebuild the encoder groups, so the pool restarts for each layout.
    """
    encoder_tp, encoder_dp = encoder_layout
    _worker_pool.shutdown_all()
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint, encoder_tp),
        device="cpu",
        encoder_tp_size=encoder_tp,
        encoder_dp_size=encoder_dp,
    )


@pytest.fixture(scope="module")
def hf_models(tiny_checkpoint):
    """The HF reference models in FP32 and BF16."""
    return {
        dtype: _reference.load_hf_model(tiny_checkpoint, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }


def _random_patches(grids, seed):
    """Patches ``[sum(t * h * w), 588]`` in the range of normalized pixels."""
    gen = torch.Generator().manual_seed(seed)
    total = sum(t * h * w for t, h, w in grids)
    return torch.rand(total, PATCH_DIM, generator=gen) * 2 - 1


def _reference_image_tokens(model, patches, grids):
    """Return the HF image tokens of each image, in FP32."""
    out, start = [], 0
    for grid in grids:
        n = grid[0] * grid[1] * grid[2]
        merged = _reference.hf_image_embeds(
            model, patches[start : start + n], torch.tensor([grid])
        )
        out.append(merged.float())
        start += n
    return out


def _cache_rows(buffer, block_ids, tokens_per_block):
    return torch.cat(
        [buffer[b, :n] for b, n in zip(block_ids.tolist(), tokens_per_block.tolist())]
    )


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(
    tiny_checkpoint, encoder_layout, executor
):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.read_tiny_state(tiny_checkpoint)
    encoder_tp = encoder_layout[0]
    text_leaves = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "self_attn.q_layernorm.weight",
        "self_attn.k_layernorm.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_leaves = [
        "attn.qkv_weight",
        "attn.proj_weight",
        "mlp.fc1_weight",
        "mlp.fc2_weight",
        "mlp.fc3_weight",
        "norm1.weight",
        "norm2.weight",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_embed.proj_weight",
        "visual.patch_embed.proj_bias",
        "visual.patch_embed.norm.weight",
        "visual.post_trunk_norm.weight",
        "visual.merger.norm.weight",
        "visual.merger.norm.bias",
        "visual.merger.fc1_weight",
        "visual.merger.fc1_bias",
        "visual.merger.fc2_weight",
        "visual.merger.fc2_bias",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(VISION["num_hidden_layers"]):
        names += [f"visual.blocks.{layer}.{leaf}" for leaf in vision_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    def vision_cat(name, dim):
        # The vision shards follow the encoder TP group: at encoder TP 1 each
        # rank holds the full tensor.
        if encoder_tp == 1:
            same = per_rank[0][name]
            same_on_each_rank(name, same)
            return same
        return cat(name, dim)

    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0),
        tensors["model.embed_tokens.weight"],
    )
    assert torch.equal(cat("lm_head.weight", 1).T, tensors["lm_head.weight"])
    same_on_each_rank("language_model.norm.weight", tensors["model.norm.weight"])

    q, kv = 2 * HEAD_DIM, HEAD_DIM  # per rank at TP 2: 2 Q heads, 1 KV head
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"model.layers.{layer}"
        qkv = [s[f"{ours}.self_attn.qkv_proj_weight"] for s in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), leaf
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.q_layernorm.weight",
            tensors[f"{hf}.self_attn.q_norm.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.k_layernorm.weight",
            tensors[f"{hf}.self_attn.k_norm.weight"],
        )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    vp = "vision_tower"
    patch_w = tensors[f"{vp}.patch_embed.patchifier.proj.weight"]
    same_on_each_rank(
        "visual.patch_embed.proj_weight",
        patch_w.reshape(patch_w.shape[0], -1).T.contiguous(),
    )
    for ours, hf in (
        ("visual.patch_embed.proj_bias", "patch_embed.patchifier.proj.bias"),
        ("visual.patch_embed.norm.weight", "patch_embed.patchifier.norm.weight"),
        ("visual.post_trunk_norm.weight", "post_trunk_norm.weight"),
        ("visual.merger.norm.weight", "merger.ln_q.weight"),
        ("visual.merger.norm.bias", "merger.ln_q.bias"),
        ("visual.merger.fc2_bias", "merger.mlp.2.bias"),
    ):
        same_on_each_rank(ours, tensors[f"{vp}.{hf}"])
    assert torch.equal(
        vision_cat("visual.merger.fc1_weight", 1).T,
        tensors[f"{vp}.merger.mlp.0.weight"],
    )
    assert torch.equal(
        vision_cat("visual.merger.fc1_bias", 0), tensors[f"{vp}.merger.mlp.0.bias"]
    )
    assert torch.equal(
        vision_cat("visual.merger.fc2_weight", 0).T,
        tensors[f"{vp}.merger.mlp.2.weight"],
    )

    embed = VISION["embed_dim"]
    local = embed // encoder_tp
    for layer in range(VISION["num_hidden_layers"]):
        ours = f"visual.blocks.{layer}"
        hf = f"{vp}.blocks.{layer}"
        qkv = tensors[f"{hf}.attn.qkv.weight"]
        for i in range(3):
            if encoder_tp == 1:
                part = per_rank[0][f"{ours}.attn.qkv_weight"][
                    :, i * local : (i + 1) * local
                ]
            else:
                part = torch.cat(
                    [
                        s[f"{ours}.attn.qkv_weight"][:, i * local : (i + 1) * local]
                        for s in per_rank
                    ],
                    dim=1,
                )
            assert torch.equal(part.T, qkv[i * embed : (i + 1) * embed]), (layer, i)
        assert torch.equal(
            vision_cat(f"{ours}.attn.proj_weight", 0).T,
            tensors[f"{hf}.attn.proj.weight"],
        )
        for fc, dim in (("fc1", 1), ("fc3", 1), ("fc2", 0)):
            assert torch.equal(
                vision_cat(f"{ours}.mlp.{fc}_weight", dim).T,
                tensors[f"{hf}.mlp.{fc}.weight"],
            ), (layer, fc)
        for norm in ("norm1", "norm2"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("block_size", CACHE_BLOCK_SIZES)
def test_image_encoder_matches_reference(executor, hf_models, block_size):
    """The image tokens in the encoder cache match the HF vision tower."""
    patches = _random_patches(GRIDS, seed=7)
    hashes = (f"a{block_size}", f"b{block_size}")
    *blocks, buffer = _run(executor, "embed", block_size, patches, GRIDS, hashes)
    block_ids, tokens_per_block = _split_blocks(*blocks)
    merged = [t * h * w // 4 for t, h, w in GRIDS]
    ours = []
    for ids, counts, n in zip(block_ids, tokens_per_block, merged):
        assert int(counts.sum()) == n
        assert len(ids) == -(-n // block_size)
        ours.append(_cache_rows(buffer, ids, counts).float())
        # The unused tail of the last block stays zero.
        assert torch.all(buffer[int(ids[-1]), int(counts[-1]) :] == 0)

    ref = {
        dtype: _reference_image_tokens(model, patches, GRIDS)
        for dtype, model in hf_models.items()
    }
    assert [r.shape for r in ref[torch.float32]] == [(n, HIDDEN) for n in merged]
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        ours,
        name=f"tiny/image_encoder_cache_block{block_size}",
    )


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(blocks: list[int]) -> torch.Tensor:
    table = torch.full((1, MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _prompt_ids() -> tuple[list[int], list[int]]:
    """A prompt with the two images between text tokens, and the image offsets."""
    start, end = _reference.VISION_START_ID, _reference.VISION_END_ID
    merged = [t * h * w // 4 for t, h, w in GRIDS]
    ids = [100, 200, 300, start]
    offsets = [len(ids)]
    ids += [IMAGE_TOKEN_ID] * merged[0] + [end, 400, start]
    offsets.append(len(ids))
    ids += [IMAGE_TOKEN_ID] * merged[1] + [end, 500, 600, 700]
    return ids, offsets


@pytest.mark.timeout(1800)
def test_image_prefill_and_decode_match_reference(executor, hf_models):
    """A prefill with the images merged, then 3 decode steps, match the HF model."""
    block_size = CACHE_BLOCK_SIZES[0]
    patches = _random_patches(GRIDS, seed=7)
    hashes = ("prefill_a", "prefill_b")
    *blocks, _ = _run(executor, "embed", block_size, patches, GRIDS, hashes)
    block_ids, tokens_per_block = _split_blocks(*blocks)
    ids, offsets = _prompt_ids()
    prompt_len = len(ids)
    assert prompt_len < BUCKET

    # References: the HF model with the HF image tokens, teacher-forced along
    # DECODE_TOKENS. The last teacher token is not used.
    inputs = {
        "input_ids": torch.tensor([ids]),
        "pixel_values": patches,
        "image_grid_thw": torch.tensor(GRIDS),
    }
    teacher = torch.tensor(DECODE_TOKENS + [0])
    ref = {
        dtype: [
            row[0]
            for row in _reference.hf_logits(
                model, inputs, len(DECODE_TOKENS) + 1, teacher=teacher
            )
        ]
        for dtype, model in hf_models.items()
    }

    # Prefill: the bucket pads the prompt. The pad tokens write slot -1 and
    # take the position 0.
    positions = torch.zeros(BUCKET, dtype=torch.long)
    positions[:prompt_len] = torch.arange(prompt_len)
    slots = _slots(SEQ_BLOCKS, torch.arange(BUCKET))
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # The cache row of each image token, in order. A text position holds
    # num_slots, which the merge skips.
    num_slots = CACHE_BLOCKS * block_size
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    for offset, blocks, counts in zip(offsets, block_ids, tokens_per_block):
        rows = torch.cat(
            [
                b * block_size + torch.arange(n)
                for b, n in zip(blocks.tolist(), counts.tolist())
            ]
        )
        encoder_slots[offset : offset + rows.numel()] = rows.to(torch.int32)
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

    # Decode: one token per step at the next sequence position.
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
def test_images_of_one_step_split_into_bucket_runs(executor, hf_models):
    """Three images that need three attention blocks run as two encoder runs.

    The bucket holds two blocks of 128 patches. Images of 96, 96 and 64
    patches need three blocks (96 + 96 > 128), so ``embed_multimodal`` runs
    the first two images, then the third.
    """
    grids = [(1, 8, 12), (1, 12, 8), (1, 8, 8)]
    patches = _random_patches(grids, seed=11)
    hashes = ("one", "two", "three")
    *blocks, buffer = _run(executor, "embed", ENCODER_BLOCK, patches, grids, hashes)
    block_ids, tokens_per_block = _split_blocks(*blocks)
    ours = [
        _cache_rows(buffer, ids, counts).float()
        for ids, counts in zip(block_ids, tokens_per_block)
    ]
    ref = {
        dtype: _reference_image_tokens(model, patches, grids)
        for dtype, model in hf_models.items()
    }
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/three_images_one_step"
    )


@pytest.mark.timeout(1800)
def test_video_and_bad_grids_are_rejected(executor):
    """Video inputs and bad grids raise before any cache block is allocated."""
    patches = _random_patches([(1, 8, 12)], seed=3)
    cases = [
        {
            "pixel_values_videos": patches,
            "video_grid_thw": torch.tensor([[1, 8, 12]]),
            "mm_hashes": ["video"],
        },
        {
            "pixel_values": patches,
            "image_grid_thw": torch.tensor([[2, 8, 6]]),
            "mm_hashes": ["two_frames"],
        },
        {
            "pixel_values": _random_patches([(1, 12, 12)], seed=3),
            "image_grid_thw": torch.tensor([[1, 12, 12]]),
            "mm_hashes": ["too_large"],
        },
    ]
    expected = [
        "image inputs only",
        "t=2",
        "more than the largest encoder attention block size",
    ]
    flags = _run(executor, "reject", cases, expected).tolist()
    assert flags[:-1] == [True] * len(cases), f"Unexpected errors: {flags}"
    assert flags[-1], "A rejected call allocated cache blocks"
