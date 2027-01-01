# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny LLaVA-NeXT-Video model on 2 CPU ranks (TP 2, encoder TP 2). CPU only.

The test saves a tiny random checkpoint with the key layout of the pinned
checkpoint (``llava_next_video_reference.save_tiny_checkpoint``). Each rank
builds the model of ``src/model.py`` on the meta device, runs the production
``load_weights`` and moves to the CPU, as the model runner does. The kernels
run their torch paths. The reference is the ``transformers``
``LlavaNextVideoForConditionalGeneration`` with the same weights. The tiny
geometry keeps what the 7B model has: 2 Q heads and 2 KV heads on each rank
(the 7B model at TP 16), linear RoPE scaling 2.5, a CLIP tower whose feature
layer -2 skips the last layer, and the 2 x 2 average pool (64 patches and 16
video tokens per frame).

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly.
2. ``test_video_features_match_hf``: ``embed_multimodal`` writes the video
   tokens of a 3-frame video (two encoder runs of the 2-frame bucket, the
   second with a padding block) and of a 2-frame video into the encoder
   cache. They match the HF ``get_video_features`` (FP32 and BF16,
   three-way) for cache blocks of 64 rows (one encoder attention block, the
   layout that the model runner gives a contrib model), 16 rows (one frame)
   and 24 rows (a frame across two blocks). The padding rows write to the
   scratch block only.
3. ``test_video_prefill_and_decode_match_hf``: one prefill step of a prompt
   with the video tokens, padded to a 64-token bucket with the write slot -1,
   with the video tokens merged through the encoder slot mapping, then 3
   decode steps on the paged KV cache. The logits match HF (three-way), and
   the padding writes do not reach the last KV block.
4. ``test_text_prefill_and_decode_match_hf``: the same without a video.
5. ``test_bad_inputs_are_rejected``: an image input, a frame of the wrong size
   and a missing hash raise a ``ValueError`` before any cache block is
   allocated.
6. ``test_device_copies_keep_dtype``: with FP32 input frames, the two copies
   that ``embed_multimodal`` makes to the model device (the BF16 pixels and
   the write indices) keep the dtype of their source. The Neuron device
   rejects a ``.to()`` that changes the dtype and the device in one call, so
   the cast to BF16 runs on the host.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next_video/test/unit -v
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
    name = "contrib_llava_next_video_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_video_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = HIDDEN // TEXT["num_attention_heads"]
VIDEO_TOKEN_ID = _reference.TINY_TOKEN_IDS["video_token_index"]
FRAME = VISION["image_size"]
#: One frame is one encoder attention block of 64 patches, 16 video tokens.
FRAME_PATCHES = (FRAME // VISION["patch_size"]) ** 2
TOKENS_PER_FRAME = FRAME_PATCHES // 4
#: The bucket holds 2 frames.
ENCODER_BUCKET = 2 * FRAME_PATCHES
#: 64 rows is the layout that the model runner gives a contrib model
#: (encoder_attention_block_size rows). 16 rows hold one frame. 24 rows put a
#: frame across two blocks.
CACHE_BLOCK_SIZES = (FRAME_PATCHES, TOKENS_PER_FRAME, 24)
CACHE_BLOCKS = 12

KV_BLOCK_SIZE = 16
# Block 0 is the null block of padding writes. The sequence uses blocks 1-4.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 64
DECODE_TOKENS = [11, 2033, 9999]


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
            block_size, videos, hashes = args
            cache = self.encoder_caches[block_size]
            self.model.embed_multimodal(
                pixel_values_videos=list(videos),
                encoder_cache=cache,
                mm_hashes=list(hashes),
            )
            # The executor returns a flat tuple of tensors, so the block lists
            # of the videos go out concatenated, with the count of each video.
            block_ids = [cache.get_block_ids(h) for h in hashes]
            return (
                torch.tensor([b for ids in block_ids for b in ids]),
                torch.tensor(
                    [n for h in hashes for n in cache.get_tokens_per_block(h)]
                ),
                torch.tensor([len(ids) for ids in block_ids]),
                cache.buffer.clone(),
            )
        if kind == "device_copies":
            # A host-to-device copy on the Neuron device keeps the dtype of its
            # source, so a ``.to()`` that names a device must not also cast.
            # Record each ``Tensor.to`` call that ``embed_multimodal`` makes
            # with a device argument, with True when it changes the dtype.
            videos, hashes = args
            code = type(self.model).embed_multimodal.__code__
            original_to = torch.Tensor.to
            changed = []

            def recording_to(tensor, *to_args, **to_kwargs):
                out = original_to(tensor, *to_args, **to_kwargs)
                names_device = "device" in to_kwargs or any(
                    isinstance(a, (torch.device, str, torch.Tensor)) for a in to_args
                )
                if names_device and sys._getframe(1).f_code is code:
                    changed.append(out.dtype != tensor.dtype)
                return out

            torch.Tensor.to = recording_to
            try:
                self.model.embed_multimodal(
                    pixel_values_videos=list(videos),
                    encoder_cache=self.encoder_caches[FRAME_PATCHES],
                    mm_hashes=list(hashes),
                )
            finally:
                torch.Tensor.to = original_to
            return torch.tensor(changed, dtype=torch.bool)
        if kind == "reject":
            # Each call must raise a ValueError with the expected text before
            # it allocates a cache block. Returns one flag for each call.
            cache = self.encoder_caches[FRAME_PATCHES]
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


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    factory = _local_src.load().LlavaNextVideoForConditionalGeneration
    hf_config = _reference.read_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=FRAME_PATCHES,
        tp_size=TP,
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


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_llava_next_video"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def hf_models():
    """The HF reference with the checkpoint weights, in FP32 and BF16."""
    fp32 = _reference.tiny_hf_model()
    bf16 = _reference.tiny_hf_model().to(torch.bfloat16)
    return {torch.float32: fp32, torch.bfloat16: bf16}


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=TP,
        encoder_dp_size=1,
    )


def _random_video(num_frames: int, seed: int) -> torch.Tensor:
    """Pixel values ``[F, 3, S, S]`` in the range of the normalized pixels."""
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(num_frames, 3, FRAME, FRAME, generator=gen) * 4 - 2


@torch.no_grad()
def _hf_video_tokens(hf_model, video: torch.Tensor) -> torch.Tensor:
    """Return the HF video tokens ``[F * 4, hidden]`` of one video, in FP32."""
    out = hf_model.model.get_video_features(
        pixel_values=video.unsqueeze(0).to(hf_model.dtype),
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
    )
    features = out.pooler_output if hasattr(out, "pooler_output") else out
    if isinstance(features, (tuple, list)):
        features = torch.cat(list(features), dim=0)
    return features.reshape(-1, features.shape[-1]).float()


def _split_blocks(block_ids, tokens_per_block, blocks_per_video):
    """Split the concatenated block lists of ``embed`` into one per video."""
    sizes = blocks_per_video.tolist()
    return list(block_ids.split(sizes)), list(tokens_per_block.split(sizes))


def _cache_rows(buffer, block_ids, tokens_per_block):
    return torch.cat(
        [buffer[b, :n] for b, n in zip(block_ids.tolist(), tokens_per_block.tolist())]
    )


def _attn_metadata(block_table, slot_mapping, max_query_len) -> dict:
    """Build the per-layer attention metadata that the model runner gives."""
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": KV_BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(entry) for i in range(NUM_LAYERS)}


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(blocks: list[int]) -> torch.Tensor:
    table = torch.full((1, MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(executor, hf_models):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = {
        _reference.legacy_key(k): v.to(torch.bfloat16)
        for k, v in hf_models[torch.float32].state_dict().items()
    }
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
        "self_attn.qkv_weight",
        "self_attn.qkv_bias",
        "self_attn.proj_weight",
        "self_attn.proj_bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
        "layer_norm1.weight",
        "layer_norm2.bias",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_weight",
        "visual.class_embedding",
        "visual.position_embedding",
        "visual.pre_layrnorm.weight",
        "visual.post_layernorm.bias",
        "visual.projector.linear_1_weight",
        "visual.projector.linear_2_bias",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(VISION["num_hidden_layers"]):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in vision_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    tp = "language_model.model."
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0),
        tensors[f"{tp}embed_tokens.weight"],
    )
    assert torch.equal(
        cat("lm_head.weight", 0), tensors["language_model.lm_head.weight"]
    )
    same_on_each_rank("language_model.norm.weight", tensors[f"{tp}norm.weight"])

    q = kv = 2 * HEAD_DIM  # per rank at TP 2: 2 Q heads and 2 KV heads
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{tp}layers.{layer}"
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
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    vp = "vision_tower.vision_model."
    patch_w = tensors[f"{vp}embeddings.patch_embedding.weight"]
    same_on_each_rank(
        "visual.patch_weight", patch_w.reshape(patch_w.shape[0], -1).T.contiguous()
    )
    same_on_each_rank(
        "visual.class_embedding", tensors[f"{vp}embeddings.class_embedding"]
    )
    same_on_each_rank(
        "visual.position_embedding",
        tensors[f"{vp}embeddings.position_embedding.weight"],
    )
    same_on_each_rank("visual.pre_layrnorm.weight", tensors[f"{vp}pre_layrnorm.weight"])
    same_on_each_rank("visual.post_layernorm.bias", tensors[f"{vp}post_layernorm.bias"])
    same_on_each_rank(
        "visual.projector.linear_1_weight",
        tensors["multi_modal_projector.linear_1.weight"].T,
    )
    same_on_each_rank(
        "visual.projector.linear_2_bias", tensors["multi_modal_projector.linear_2.bias"]
    )

    local = VISION["hidden_size"] // TP  # 2 heads of 32 per rank
    for layer in range(VISION["num_hidden_layers"]):
        ours = f"visual.layers.{layer}"
        hf = f"{vp}encoder.layers.{layer}"
        for i, proj in enumerate(("q_proj", "k_proj", "v_proj")):
            weight = torch.cat(
                [
                    s[f"{ours}.self_attn.qkv_weight"][:, i * local : (i + 1) * local]
                    for s in per_rank
                ],
                dim=1,
            ).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{proj}.weight"]), proj
            bias = torch.cat(
                [
                    s[f"{ours}.self_attn.qkv_bias"][i * local : (i + 1) * local]
                    for s in per_rank
                ]
            )
            assert torch.equal(bias, tensors[f"{hf}.self_attn.{proj}.bias"]), proj
        assert torch.equal(
            cat(f"{ours}.self_attn.proj_weight", 0).T,
            tensors[f"{hf}.self_attn.out_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_weight", 1).T, tensors[f"{hf}.mlp.fc1.weight"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc1_bias", 0), tensors[f"{hf}.mlp.fc1.bias"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.fc2_weight", 0).T, tensors[f"{hf}.mlp.fc2.weight"]
        )
        same_on_each_rank(f"{ours}.mlp.fc2_bias", tensors[f"{hf}.mlp.fc2.bias"])
        same_on_each_rank(
            f"{ours}.layer_norm1.weight", tensors[f"{hf}.layer_norm1.weight"]
        )
        same_on_each_rank(f"{ours}.layer_norm2.bias", tensors[f"{hf}.layer_norm2.bias"])


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("block_size", CACHE_BLOCK_SIZES)
def test_video_features_match_hf(executor, hf_models, block_size):
    """The video tokens in the encoder cache match the HF video features."""
    videos = [_random_video(3, seed=7), _random_video(2, seed=8)]
    hashes = (f"a{block_size}", f"b{block_size}")
    *blocks, buffer = _run(executor, "embed", block_size, videos, hashes)
    block_ids, tokens_per_block = _split_blocks(*blocks)
    ours = []
    for ids, counts, video in zip(block_ids, tokens_per_block, videos):
        n = video.shape[0] * TOKENS_PER_FRAME
        assert int(counts.sum()) == n
        assert len(ids) == -(-n // block_size)
        ours.append(_cache_rows(buffer, ids, counts).float())
        # The unused tail of the last block stays zero.
        assert torch.all(buffer[int(ids[-1]), int(counts[-1]) :] == 0)
    # Only the scratch block (the last one) takes the padding rows. Every block
    # that no video owns stays zero.
    owned = {int(b) for ids in block_ids for b in ids}
    for b in range(CACHE_BLOCKS - 1):
        if b not in owned:
            assert torch.all(buffer[b] == 0), f"block {b} was written"

    ref = {
        dtype: [_hf_video_tokens(hf_models[dtype], video) for video in videos]
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert [r.shape for r in ref[torch.float32]] == [o.shape for o in ours]
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        ours,
        name=f"tiny/video_encoder_cache_block{block_size}",
    )


def _prefill_and_decode(executor, ids, block_size, encoder_slots):
    """Run the prefill of ``ids`` and the decode steps. Return the logits rows."""
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    # The bucket pads the prompt. The pad tokens write slot -1 and take the
    # position 0.
    positions = torch.zeros(BUCKET, dtype=torch.long)
    positions[:prompt_len] = torch.arange(prompt_len)
    slots = torch.full((BUCKET,), -1, dtype=torch.long)
    slots[:prompt_len] = _slots(SEQ_BLOCKS, torch.arange(prompt_len))
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    meta = _attn_metadata(_block_table(SEQ_BLOCKS), slots, BUCKET)
    rows = [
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

    num_slots = CACHE_BLOCKS * block_size
    for step, token in enumerate(DECODE_TOKENS):
        position = prompt_len + step
        meta = _attn_metadata(
            _block_table(SEQ_BLOCKS), _slots(SEQ_BLOCKS, torch.tensor([position])), 1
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
        rows.append(logits[0])
    return [row.float() for row in rows]


def _hf_logits(hf_models, ids, video=None) -> dict:
    """The HF logits of the prefill and of the teacher-forced decode steps."""
    ref = {}
    for dtype, model in hf_models.items():
        pixels = None if video is None else video.unsqueeze(0)
        logits = _reference.greedy_logits(
            model,
            ids,
            len(DECODE_TOKENS) + 1,
            pixel_values_videos=pixels,
            teacher=torch.tensor(DECODE_TOKENS),
        )
        ref[dtype] = [row[0] for row in logits]
    return ref


@pytest.mark.timeout(1800)
def test_video_prefill_and_decode_match_hf(executor, hf_models):
    """A prefill with the video merged, then 3 decode steps, match HF."""
    block_size = CACHE_BLOCK_SIZES[0]
    video = _random_video(2, seed=21)
    *blocks, _ = _run(executor, "embed", block_size, [video], ("prefill",))
    block_ids, tokens_per_block = _split_blocks(*blocks)
    num_video_tokens = 2 * TOKENS_PER_FRAME
    ids = [1, 3148, 1001] + [VIDEO_TOKEN_ID] * num_video_tokens + [29871, 13, 4462]
    offset = 3

    # The cache row of each video token, in order. A text position holds
    # num_slots, which the merge skips.
    encoder_slots = torch.full((BUCKET,), CACHE_BLOCKS * block_size, dtype=torch.int32)
    rows = torch.cat(
        [
            b * block_size + torch.arange(n)
            for b, n in zip(block_ids[0].tolist(), tokens_per_block[0].tolist())
        ]
    )
    assert rows.numel() == num_video_tokens
    encoder_slots[offset : offset + num_video_tokens] = rows.to(torch.int32)

    ours = _prefill_and_decode(executor, ids, block_size, encoder_slots)
    ref = _hf_logits(hf_models, ids, video)
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/video_prefill_decode"
    )


@pytest.mark.timeout(1800)
def test_text_prefill_and_decode_match_hf(executor, hf_models):
    """A text prompt (no video), then 3 decode steps, match HF."""
    block_size = CACHE_BLOCK_SIZES[0]
    ids = [1, 1576, 2927, 310, 278, 14744, 338, 29871, 7]
    encoder_slots = torch.full((BUCKET,), CACHE_BLOCKS * block_size, dtype=torch.int32)
    ours = _prefill_and_decode(executor, ids, block_size, encoder_slots)
    ref = _hf_logits(hf_models, ids)
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/text_prefill_decode"
    )


@pytest.mark.timeout(1800)
def test_bad_inputs_are_rejected(executor):
    """An image input, a bad frame size and a missing hash raise before allocation."""
    video = _random_video(2, seed=3)
    cases = [
        {"pixel_values": video, "mm_hashes": ["image"]},
        {
            "pixel_values_videos": [torch.zeros(2, 3, FRAME + 14, FRAME)],
            "mm_hashes": ["bad_size"],
        },
        {"pixel_values_videos": [video, video], "mm_hashes": ["only_one"]},
    ]
    expected = ["Image input is not supported", "Use [frames, 3,", "Give one for each"]
    flags = _run(executor, "reject", cases, expected).tolist()
    assert flags[:-1] == [True] * len(cases), f"Unexpected errors: {flags}"
    assert flags[-1], "A rejected call allocated cache blocks"


@pytest.mark.timeout(1800)
def test_device_copies_keep_dtype(executor):
    """The pixels and write indices go to the device without a dtype change."""
    video = _random_video(2, seed=5)
    assert video.dtype == torch.float32
    changed = _run(executor, "device_copies", [video], ("copies",)).tolist()
    # One copy of the pixels and one of the write indices per encoder call.
    assert len(changed) == 2, f"Expected 2 device copies, got {len(changed)}"
    assert changed == [False, False], (
        "A .to() call of embed_multimodal changes the dtype and the device "
        "together, which the Neuron device rejects. Cast on the host first."
    )
