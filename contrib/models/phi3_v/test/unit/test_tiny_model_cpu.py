# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Phi-3-Vision model on 2 CPU ranks (TP 2), without vLLM. CPU only.

The test saves a tiny random checkpoint with the key layout of the real one
(``phi3_v_reference.save_tiny_checkpoint``): 2 text layers with head
dimension 96 and 4 Q and 4 KV heads, so that each rank holds 2 Q heads and
2 KV heads, as each rank of the real model does at TP 16; and 3 CLIP layers
with the ViT-L/14-336 geometry, of which the model runs 2. Each rank builds the
model on the meta device, runs the production ``load_weights`` and moves to the
CPU, as the model runner does. The kernels run their torch paths.

The image is the test image of ``phi3_v_reference`` with the processor at
``num_crops = 4``: a 2 x 2 grid of sub crops and the global crop, 757 image
tokens, in an 8-crop encoder bucket.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly, for the text
   decoder (with the padded head layout), the lm_head, the CLIP layers, the
   separators and the projector.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   image tokens into one encoder-cache block, and they match the
   checkpoint's own ``Phi3ImageEmbedding`` (CLIP, HD transform, projector) in
   FP32 and BF16 (three-way). The rest of the cache stays zero.
3. ``test_image_prefill_matches_reference``: one prefill step of the image
   prompt, padded to a bucket with the write slot -1, with the image tokens
   merged through the encoder slot mapping. The logits at the last image
   token and at the last prompt token match the reference (three-way), and
   the padding writes do not reach the last KV block.
4. ``test_decode_matches_reference``: after a second, text-only prefill, two
   decode steps at batch 3 (the two sequences and one padding row) match the
   reference logits (three-way). This runs the decode attention with 2 KV
   heads per rank and the decode mask built for that layout.
5. ``test_decode_mlp_matches_reference``: the decode MLP of layer 0 with the
   fused residual add matches the transformers Phi-3 RMSNorm and MLP
   (three-way), on residual sums of +1 and -1 (see the test).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/phi3_v/test/unit -v
"""

import dataclasses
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
    name = "contrib_phi3_v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("phi3_v_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
TEXT = _reference.TINY_TEXT_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = HIDDEN // TEXT["num_attention_heads"]
PADDED_HEAD_DIM = 128
CLIP_LAYERS_RUN = _reference.TINY_CLIP_LAYERS - 1

#: Processor setting of these tests: the test image gives a 2 x 2 grid.
NUM_CROPS = 4
IMAGE_GRID = (2, 2)
IMAGE_TOKENS = 2 * 12 * (2 * 12 + 1) + 157
ENCODER_BUCKET = 8

# Encoder cache: block 0 gets the image, block 1 stays free, block 2 is the
# scratch block of the padding rows.
CACHE_BLOCKS = 3
CACHE_BLOCK_SIZE = 1024

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The image prompt uses blocks
# 1-30 and the text prompt blocks 31-34. The last block (63) stays unused by
# the prefill steps, so a padding write that wraps to the last block shows up
# there.
NUM_KV_BLOCKS = 64
MAX_BLOCKS_PER_SEQ = 32
SEQ_A_BLOCKS = list(range(1, 31))
SEQ_B_BLOCKS = list(range(31, 35))
PREFILL_BUCKET = 896
TEXT_PROMPT = "The color of the sky is"
TEXT_BUCKET = 128


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_phi3_v"))
    return _reference.save_tiny_checkpoint(path, _reference.resolve_config_dir())


@pytest.fixture(scope="module")
def image_inputs(tiny_checkpoint):
    """The test image through the checkpoint's processor at ``num_crops = 4``."""
    processor = _reference.load_processor(tiny_checkpoint, num_crops=NUM_CROPS)
    image = _reference.make_test_image()
    return _reference.encode_image_prompt(processor, "Describe the image.", image)


class _Harness(nn.Module):
    """Hold the model, its KV caches and an encoder cache on one rank."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "embed":
            pixel_values, image_sizes = args
            self.model.embed_multimodal(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                encoder_cache=self.encoder_cache,
                mm_hashes=["image"],
            )
            block_ids = self.encoder_cache.get_block_ids("image")
            return torch.tensor(block_ids), self.encoder_cache.buffer.clone()
        if kind == "step":
            input_ids, positions, metadata, sampling_positions, slot_mapping = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
                encoder_embedding_buffer=self.encoder_cache.buffer,
                encoder_slot_mapping=slot_mapping,
            )
        if kind == "last_block_abs_max":
            return torch.stack(
                [
                    cache[NUM_KV_BLOCKS - 1].float().abs().max()
                    for pair in self.caches.values()
                    for cache in pair
                ]
            )
        if kind == "params":
            params = dict(self.model.named_parameters())
            return tuple(params[name].detach().clone() for name in args[0])
        if kind == "mlp_decode":
            hidden_states, residual = args
            return self.model.language_model.layers[0].mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches.

    The vision config is the real one with ``TINY_CLIP_LAYERS`` CLIP layers.
    """
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    config_module = _local_src.load("config")
    model_module = _local_src.load("model")
    raw = _reference.read_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET], tp_size=TP
    )
    text = config_module.Phi3VTextConfig.from_hf_config(raw, neuron_config)
    vision = dataclasses.replace(
        config_module.Phi3VVisionConfig.from_hf_config(raw, encoder_config),
        num_hidden_layers=_reference.TINY_CLIP_LAYERS,
    )
    config = config_module.Phi3VConfig(text_config=text, vision_config=vision)
    with torch.device("meta"):
        model = model_module.Phi3VForCausalLM(config)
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
    encoder_cache = EncoderCacheBlocks(
        num_blocks=CACHE_BLOCKS,
        block_size=CACHE_BLOCK_SIZE,
        fat_dim=HIDDEN,
        dtype=torch.bfloat16,
        device="cpu",
        min_hold_time_ms=0,
    )
    return _Harness(model, caches, encoder_cache)


def _run(executor, *args):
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
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=TP,
        encoder_dp_size=1,
    )


@pytest.fixture(scope="module")
def embedded(executor, image_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    return _run(
        executor, "embed", image_inputs["pixel_values"], image_inputs["image_sizes"]
    )


def _hf_models():
    """Return the reference text model and image embedding, once per dtype."""
    cache = {}

    def get(checkpoint_dir, dtype):
        if dtype not in cache:
            text = _reference.load_hf_text_model(checkpoint_dir, dtype)
            image = _reference.build_reference_image_embedding(
                checkpoint_dir,
                text.model.embed_tokens,
                dtype,
                clip_layers=_reference.TINY_CLIP_LAYERS,
            )
            cache[dtype] = (text, image)
        return cache[dtype]

    return get


_hf = _hf_models()


def _unpad_heads(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Undo the padded head layout ``[d0..d47, 0 x 16, d48..d95, 0 x 16]`` on ``dim``.

    The helper asserts that the pad slots are zero. It does not use src/.
    """
    moved = t.movedim(dim, -1)
    lead = moved.shape[:-1]
    heads = moved.reshape(*lead, -1, 2, PADDED_HEAD_DIM // 2)
    half = HEAD_DIM // 2
    assert torch.all(heads[..., half:] == 0), "A pad slot is not zero"
    real = heads[..., :half].reshape(*lead, -1)
    return real.movedim(-1, dim)


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    text, vision = _reference.HF_TEXT_PREFIX, _reference.HF_VISION_PREFIX
    clip = f"{vision}.img_processor.vision_model"
    keys = sorted(_reference.read_weight_map(tiny_checkpoint))
    tensors = _reference.read_tensors(tiny_checkpoint, keys, torch.bfloat16)

    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "self_attn.input_layernorm.weight",
        "mlp.post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    clip_layer = [
        "self_attn.layer_norm1.weight",
        "self_attn.layer_norm1.bias",
        "self_attn.qkv_weight",
        "self_attn.qkv_bias",
        "self_attn.out_proj_weight",
        "self_attn.out_proj_bias",
        "mlp.layer_norm2.weight",
        "mlp.layer_norm2.bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.embeddings.patch_weight",
        "visual.embeddings.class_embedding",
        "visual.embeddings.position_embedding.weight",
        "visual.embeddings.pre_layrnorm.weight",
        "visual.embeddings.pre_layrnorm.bias",
        "visual.glb_GN",
        "visual.sub_GN",
        "visual.proj1_weight",
        "visual.proj1_bias",
        "visual.proj2_weight",
        "visual.proj2_bias",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_layer]
    for layer in range(CLIP_LAYERS_RUN):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in clip_layer]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    embed = tensors[f"{text}.embed_tokens.weight"]
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0)[: len(embed)], embed
    )
    assert torch.equal(cat("lm_head.weight", 1).T, tensors["lm_head.weight"])
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    q_rank = 2 * PADDED_HEAD_DIM  # 2 Q heads and 2 KV heads per rank at TP 2
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        fused = tensors[f"{hf}.self_attn.qkv_proj.weight"]
        q_hf, k_hf, v_hf = fused.split([HIDDEN, HIDDEN, HIDDEN], dim=0)
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        for i, expected in enumerate((q_hf, k_hf, v_hf)):
            parts = [w[:, i * q_rank : (i + 1) * q_rank] for w in qkv]
            weight = torch.cat([_unpad_heads(p, 1) for p in parts], dim=1).T
            assert torch.equal(weight, expected), f"qkv part {i} of layer {layer}"
        o_parts = [shards[f"{ours}.self_attn.o_proj_weight"] for shards in per_rank]
        o_weight = torch.cat([_unpad_heads(p, 0) for p in o_parts], dim=0).T
        assert torch.equal(o_weight, tensors[f"{hf}.self_attn.o_proj.weight"])
        same_on_each_rank(
            f"{ours}.self_attn.input_layernorm.weight",
            tensors[f"{hf}.input_layernorm.weight"],
        )
        same_on_each_rank(
            f"{ours}.mlp.post_attention_layernorm.weight",
            tensors[f"{hf}.post_attention_layernorm.weight"],
        )
        gate_up = tensors[f"{hf}.mlp.gate_up_proj.weight"]
        inter = TEXT["intermediate_size"]
        assert torch.equal(cat(f"{ours}.mlp.gate_proj_weight", 1).T, gate_up[:inter])
        assert torch.equal(cat(f"{ours}.mlp.up_proj_weight", 1).T, gate_up[inter:])
        assert torch.equal(
            cat(f"{ours}.mlp.down_proj_weight", 0).T,
            tensors[f"{hf}.mlp.down_proj.weight"],
        )

    patch = tensors[f"{clip}.embeddings.patch_embedding.weight"]
    flat = patch.reshape(patch.shape[0], -1).T  # [588, 1024], (c, kh, kw) order
    for shards in per_rank:
        packed = shards["visual.embeddings.patch_weight"]
        assert torch.equal(packed[: flat.shape[0]], flat)
        assert torch.all(packed[flat.shape[0] :] == 0)
    for ours, hf in (
        ("embeddings.class_embedding", "embeddings.class_embedding"),
        (
            "embeddings.position_embedding.weight",
            "embeddings.position_embedding.weight",
        ),
        ("embeddings.pre_layrnorm.weight", "pre_layrnorm.weight"),
        ("embeddings.pre_layrnorm.bias", "pre_layrnorm.bias"),
    ):
        same_on_each_rank(f"visual.{ours}", tensors[f"{clip}.{hf}"])
    same_on_each_rank("visual.glb_GN", tensors[f"{vision}.glb_GN"])
    same_on_each_rank("visual.sub_GN", tensors[f"{vision}.sub_GN"])
    for ours, hf in (("proj1", "img_projection.0"), ("proj2", "img_projection.2")):
        assert torch.equal(
            cat(f"visual.{ours}_weight", 1).T, tensors[f"{vision}.{hf}.weight"]
        )
        assert torch.equal(
            cat(f"visual.{ours}_bias", 0), tensors[f"{vision}.{hf}.bias"]
        )

    hd = 8 * 64  # CLIP heads per rank at TP 2, head dimension 64
    for layer in range(CLIP_LAYERS_RUN):
        ours = f"visual.layers.{layer}"
        hf = f"{clip}.encoder.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_weight"] for shards in per_rank]
        bias = [shards[f"{ours}.self_attn.qkv_bias"] for shards in per_rank]
        for i, leaf in enumerate(("q_proj", "k_proj", "v_proj")):
            weight = torch.cat([w[:, i * hd : (i + 1) * hd] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"])
            b = torch.cat([x[i * hd : (i + 1) * hd] for x in bias], dim=0)
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"])
        assert torch.equal(
            cat(f"{ours}.self_attn.out_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.out_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.out_proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        for norm, module in (("layer_norm1", "self_attn"), ("layer_norm2", "mlp")):
            for leaf in ("weight", "bias"):
                same_on_each_rank(
                    f"{ours}.{module}.{norm}.{leaf}", tensors[f"{hf}.{norm}.{leaf}"]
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


def _reference_image_tokens(checkpoint_dir, image_inputs, dtype):
    """Run the reference CLIP, HD transform and projector. ``[tokens, hidden]``."""
    _, image = _hf(checkpoint_dir, dtype)
    pixel_values = image_inputs["pixel_values"].to(dtype)
    num_images, num_crops = pixel_values.shape[:2]
    with torch.no_grad():
        features = image.get_img_features(pixel_values.flatten(0, 1))
        features = features.reshape(num_images, num_crops, -1, image.image_dim_out)
        tokens = image.hd_feature_transform(features, image_inputs["image_sizes"])
    return tokens.float()


@pytest.mark.timeout(1800)
def test_image_encoder_matches_reference(tiny_checkpoint, image_inputs, embedded):
    """The image tokens in the encoder cache match the reference image embedding."""
    block_ids, buffer = embedded
    h, w = (int(v) for v in image_inputs["image_sizes"][0])
    assert (h // 336, w // 336) == IMAGE_GRID
    hf_ids = image_inputs["input_ids"][0].tolist()
    assert sum(1 for i in hf_ids if i < 0) == IMAGE_TOKENS
    assert block_ids.tolist() == [0]

    ref = {
        dtype: _reference_image_tokens(tiny_checkpoint, image_inputs, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (IMAGE_TOKENS, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [buffer[0, :IMAGE_TOKENS].float()],
        name="tiny/image_encoder",
        bc_threshold=0.98,
    )
    # The image fills the start of block 0. Block 1 is free. The padding rows
    # of the gather plan go to the scratch block (2).
    assert torch.all(buffer[0, IMAGE_TOKENS:] == 0)
    assert torch.all(buffer[1] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _prefill(executor, ids, blocks, bucket, encoder_slot_rows=None, block_id=0):
    """Run one prefill step. Return the logits at the requested rows."""
    prompt_len = len(ids)
    assert prompt_len < bucket
    positions = torch.arange(bucket)
    slots = _slots(blocks, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(bucket, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # A text position holds num_slots, which the merge skips. Each image token
    # reads one cache row, in order, from the start of the image's block.
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((bucket,), num_slots, dtype=torch.int32)
    if encoder_slot_rows is not None:
        rows = torch.tensor(encoder_slot_rows)
        encoder_slots[rows] = (
            block_id * CACHE_BLOCK_SIZE + torch.arange(len(rows))
        ).to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(blocks), slots, KV_BLOCK_SIZE, bucket
    )
    return input_ids, positions, meta, encoder_slots


@pytest.fixture(scope="module")
def image_prefill(tiny_checkpoint, image_inputs, executor, embedded):
    """Run the prefill step of the image prompt once."""
    block_ids, _ = embedded
    ids = _reference.to_vllm_ids(image_inputs["input_ids"][0].tolist())
    image_rows = [p for p, t in enumerate(ids) if t == _reference.IMAGE_TOKEN_ID]
    sample_rows = [image_rows[-1], len(ids) - 1]
    input_ids, positions, meta, encoder_slots = _prefill(
        executor, ids, SEQ_A_BLOCKS, PREFILL_BUCKET, image_rows, int(block_ids[0])
    )
    logits = _run(
        executor,
        "step",
        input_ids,
        positions,
        meta,
        torch.tensor(sample_rows),
        encoder_slots,
    )
    last_block = _run(executor, "last_block_abs_max")
    return ids, sample_rows, logits, last_block


def _reference_prompt_embeds(checkpoint_dir, image_inputs, dtype):
    text, image = _hf(checkpoint_dir, dtype)
    return _reference.reference_embeds(
        text,
        image,
        image_inputs["input_ids"],
        image_inputs["pixel_values"],
        image_inputs["image_sizes"],
    )


@pytest.mark.timeout(1800)
def test_image_prefill_matches_reference(tiny_checkpoint, image_inputs, image_prefill):
    """One image prefill step gives the reference logits, and padding writes go nowhere."""
    _, rows, logits, last_block = image_prefill
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        text, _ = _hf(tiny_checkpoint, dtype)
        embeds = _reference_prompt_embeds(tiny_checkpoint, image_inputs, dtype)
        with torch.no_grad():
            out = text(inputs_embeds=embeds).logits[0]
        ref[dtype] = [out[r].float() for r in rows]
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in logits],
        name="tiny/image_prefill",
    )
    assert torch.all(last_block == 0), "A padding write reached the last KV block"


@pytest.mark.timeout(1800)
def test_decode_matches_reference(
    tiny_checkpoint, image_inputs, executor, image_prefill
):
    """Two decode steps at batch 3 (2 sequences and a padding row) match the reference."""
    ids_a, _, prefill_logits, _ = image_prefill
    processor = _reference.load_processor(tiny_checkpoint, num_crops=NUM_CROPS)
    ids_b = processor.tokenizer(TEXT_PROMPT).input_ids
    input_ids, positions, meta, encoder_slots = _prefill(
        executor, ids_b, SEQ_B_BLOCKS, TEXT_BUCKET
    )
    logits_b = _run(
        executor,
        "step",
        input_ids,
        positions,
        meta,
        torch.tensor([len(ids_b) - 1]),
        encoder_slots,
    )

    # The decode steps feed the FP32 reference greedy tokens of both
    # sequences, so the reference and the model see the same history.
    ref32_text, _ = _hf(tiny_checkpoint, torch.float32)
    embeds_a = {
        dtype: _reference_prompt_embeds(tiny_checkpoint, image_inputs, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    with torch.no_grad():
        first_a = int(
            ref32_text(inputs_embeds=embeds_a[torch.float32]).logits[0, -1].argmax()
        )
        first_b = int(
            ref32_text(input_ids=torch.tensor([ids_b])).logits[0, -1].argmax()
        )
    assert prefill_logits[1].shape[-1] == _reference.VOCAB_SIZE
    assert logits_b[0].shape[-1] == _reference.VOCAB_SIZE

    history = {"a": [first_a], "b": [first_b]}
    got_steps, ref_steps = [], {torch.float32: [], torch.bfloat16: []}
    for step in range(2):
        pos_a = len(ids_a) + step
        pos_b = len(ids_b) + step
        tokens = torch.tensor([history["a"][-1], history["b"][-1], 0])
        positions = torch.tensor([pos_a, pos_b, 0])
        slots = torch.tensor(
            [
                int(_slots(SEQ_A_BLOCKS, torch.tensor([pos_a]))[0]),
                int(_slots(SEQ_B_BLOCKS, torch.tensor([pos_b]))[0]),
                -1,
            ]
        )
        table = _block_table(SEQ_A_BLOCKS, SEQ_B_BLOCKS, [])
        meta = _reference.attn_metadata(NUM_LAYERS, table, slots, KV_BLOCK_SIZE, 1)
        num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
        encoder_slots = torch.full((3,), num_slots, dtype=torch.int32)
        logits = _run(
            executor, "step", tokens, positions, meta, torch.arange(3), encoder_slots
        )
        got_steps += [logits[0].float(), logits[1].float()]

        for dtype in (torch.float32, torch.bfloat16):
            text, _ = _hf(tiny_checkpoint, dtype)
            with torch.no_grad():
                tail_a = text.model.embed_tokens(torch.tensor([history["a"]]))
                full_a = torch.cat([embeds_a[dtype], tail_a], dim=1)
                row_a = text(inputs_embeds=full_a).logits[0, -1].float()
                row_b = (
                    text(input_ids=torch.tensor([ids_b + history["b"]]))
                    .logits[0, -1]
                    .float()
                )
            ref_steps[dtype] += [row_a, row_b]
            if dtype == torch.float32:
                next_a, next_b = int(row_a.argmax()), int(row_b.argmax())
        history["a"].append(next_a)
        history["b"].append(next_b)

    assert_close_three_way(
        ref_steps[torch.float32],
        ref_steps[torch.bfloat16],
        got_steps,
        name="tiny/decode",
    )


@pytest.mark.timeout(1800)
def test_decode_mlp_matches_reference(tiny_checkpoint, executor):
    """The decode MLP with the fused residual add matches the Phi-3 MLP (three-way)."""
    from transformers.models.phi3.modeling_phi3 import Phi3MLP, Phi3RMSNorm

    # The CPU path of NF.mlp computes the fused RMSNorm in BF16, while the
    # reference computes it in FP32. Measured on this layer's shapes with
    # random inputs, that alone gives a σ-ratio of about 1.15 at TP 1 against
    # 1.00 with an FP32 norm. So the residual sums are +1 or -1: the variance
    # is then exact in BF16, the norm is the same in both paths, and the test
    # checks the fused add, the gate/up split, the activation, the down
    # projection and the TP all-reduce.
    torch.manual_seed(0)
    batch = 64
    sign = (torch.randint(0, 2, (batch, HIDDEN)) * 2 - 1).float()
    attn_out = (0.75 * sign).to(torch.bfloat16)
    residual = (0.25 * sign).to(torch.bfloat16)

    prefix = f"{_reference.HF_TEXT_PREFIX}.layers.0"
    names = [f"{prefix}.mlp.gate_up_proj.weight", f"{prefix}.mlp.down_proj.weight"]
    norm_name = f"{prefix}.post_attention_layernorm.weight"
    config = _reference.build_hf_text_config(_reference.read_config(tiny_checkpoint))
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        tensors = _reference.read_tensors(tiny_checkpoint, names + [norm_name], dtype)
        mlp = Phi3MLP(config).to(dtype).eval()
        mlp.load_state_dict(
            {
                "gate_up_proj.weight": tensors[names[0]],
                "down_proj.weight": tensors[names[1]],
            }
        )
        norm = Phi3RMSNorm(HIDDEN, eps=config.rms_norm_eps).to(dtype).eval()
        norm.load_state_dict({"weight": tensors[norm_name]})
        with torch.no_grad():
            summed = attn_out.to(dtype) + residual.to(dtype)
            ref[dtype] = (mlp(norm(summed)).float(), summed.float())

    output, fused_sum = _run(executor, "mlp_decode", attn_out, residual)
    assert torch.equal(fused_sum, attn_out + residual)
    assert_close_three_way(
        [ref[torch.float32][0]],
        [ref[torch.bfloat16][0]],
        [output.float()],
        name="tiny/decode_mlp",
    )
