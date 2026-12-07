# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny PaddleOCR-VL model on 2 CPU ranks, without vLLM. CPU only.

The test saves a tiny random checkpoint with the checkpoint key layout
(``paddleocr_vl_reference.save_tiny_checkpoint``: 2 text layers and 2 vision
layers with the head geometry of PaddleOCR-VL-1.6). Each rank builds the model
through the factory on the meta device, runs the production ``load_weights``
and moves to the CPU, as the model runner does. The text decoder runs at TP 2
and the vision encoder at encoder DP 2 (encoder TP 1), the encoder layout of
the integration test. The kernels run their torch paths.

1. ``test_weight_shards_reconstruct_checkpoint``: the text shards of the 2
   ranks put back together give the checkpoint tensors exactly, and each rank
   holds the full vision encoder and projector.
2. ``test_image_encoder_matches_hf``: ``embed_multimodal`` encodes two images
   of different sizes in one encoder call (one image on each DP rank) and
   writes their projected rows into the encoder cache. The rows match the HF
   vision tower and projector (FP32 and BF16, three-way). The pad rows and the
   free block stay zero.
3. ``test_image_prefill_matches_hf``: one prefill step of the OCR prompt,
   padded to a 320-token bucket with the write slot -1, with the M-RoPE
   positions of ``get_mrope_input_positions`` and the image rows merged
   through the encoder slot mapping. The logits at the last image token and at
   the last prompt token match HF (three-way), and the padding writes do not
   reach the last KV block.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/paddleocr_vl/test/unit -v
"""

import importlib.util
import pathlib
import sys
from functools import partial
from types import SimpleNamespace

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
    name = "contrib_paddleocr_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("paddleocr_vl_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

WORLD = 2
NUM_LAYERS = _reference.TINY_TEXT["num_hidden_layers"]
NUM_VISION_LAYERS = _reference.TINY_VISION["num_hidden_layers"]
HIDDEN = _reference.TINY_TEXT["hidden_size"]

# Two images: the 448 x 448 OCR page (32 x 32 = 1024 patches) and the page
# resized to 448 x 308 (22 x 32 = 704 patches). One 1024-row block holds one
# image, and the 2048-row bucket compiles 2 blocks, one on each DP rank.
VISION_BLOCK = 1024
ENCODER_BUCKET = 2048
IMAGE_SIZES = ((448, 448), (448, 308))
# The model runner sizes a cache block from the encoder attention block (see
# src/README.md), so a block holds VISION_BLOCK rows. Blocks 0 and 1 get the
# images, block 2 stays free and block 3 is the scratch block.
CACHE_BLOCKS = 4
CACHE_BLOCK_SIZE = VISION_BLOCK

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses blocks 1-10.
# The last block (15) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 16
MAX_BLOCKS_PER_SEQ = 16
SEQ_BLOCKS = list(range(1, 11))
BUCKET = 320


@pytest.fixture(scope="module")
def image_inputs(tiny_checkpoint):
    """The two test images, their HF pixel values and grids, and the OCR prompt."""
    processor = _reference.load_processor(tiny_checkpoint)
    page = _reference.make_ocr_image()
    images = [page.resize(size) for size in IMAGE_SIZES]
    out = processor.image_processor(images=images, return_tensors="pt")
    assert out["image_grid_thw"].tolist() == [[1, 32, 32], [1, 22, 32]]
    prompt = _reference.chat_inputs(processor, _reference.OCR_INSTRUCTION, page)
    return out["pixel_values"], out["image_grid_thw"], prompt


class _Harness(nn.Module):
    """Hold the model, its KV caches and an encoder cache on one rank."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "embed":
            pixel_values, grid = args
            hashes = [f"image{i}" for i in range(grid.shape[0])]
            self.model.embed_multimodal(
                pixel_values=pixel_values,
                image_grid_thw=grid,
                encoder_cache=self.encoder_cache,
                mm_hashes=hashes,
            )
            block_ids = [self.encoder_cache.get_block_ids(h) for h in hashes]
            return torch.tensor(block_ids), self.encoder_cache.buffer.clone()
        if kind == "step":
            input_ids, positions, rotary, metadata, sampling_positions, slots = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                rotary_position_ids=rotary,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
                encoder_embedding_buffer=self.encoder_cache.buffer,
                encoder_slot_mapping=slots,
            )
        if kind == "mrope":
            return self.model.get_mrope_input_positions(*args)[0]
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
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    Factory = _local_src.load().PaddleOCRVLForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=VISION_BLOCK,
    )
    assert encoder_config.resolve_tp_dp(WORLD) == (1, WORLD)
    with torch.device("meta"):
        model = Factory.from_configs(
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
        world_size=WORLD,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=1,
        encoder_dp_size=WORLD,
    )


@pytest.fixture(scope="module")
def embedded(executor, image_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    pixel_values, grid, _ = image_inputs
    return _run(executor, "embed", pixel_values.to(torch.bfloat16), grid)


def _hf_models():
    """Return the HF tiny model in FP32 and in BF16, loaded once per module."""
    cache = {}

    def get(checkpoint_dir, dtype):
        if dtype not in cache:
            cache[dtype] = _reference.load_hf_model(checkpoint_dir, dtype)
        return cache[dtype]

    return get


_hf = _hf_models()


def _read_tensors(checkpoint_dir: str) -> dict:
    from safetensors.torch import load_file

    return load_file(str(pathlib.Path(checkpoint_dir) / "model.safetensors"))


def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The text shards put together, and the vision weights, give the checkpoint."""
    tensors = _read_tensors(tiny_checkpoint)
    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_layer = [
        "attn.qkv_weight",
        "attn.qkv_bias",
        "attn.proj_weight",
        "mlp.fc1_weight",
        "mlp.fc2_weight",
        "norm1.weight",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_weight",
        "visual.position_embedding.weight",
        "visual.post_layernorm.weight",
        "visual.merger.norm.weight",
        "visual.merger.fc1_weight",
        "visual.merger.fc2_weight",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_layer]
    for layer in range(NUM_VISION_LAYERS):
        names += [f"visual.blocks.{layer}.{leaf}" for leaf in vision_layer]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    embed = tensors["model.embed_tokens.weight"]
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0)[: len(embed)], embed
    )
    # The LM head reads the separate lm_head.weight, not the embedding.
    assert torch.equal(cat("lm_head.weight", 1).T, tensors["lm_head.weight"])
    assert not torch.equal(tensors["lm_head.weight"], embed)
    same_on_each_rank("language_model.norm.weight", tensors["model.norm.weight"])

    # TP 2: 8 Q heads and 1 KV head (2 KV heads, one on each rank) per rank.
    q, kv = 8 * 128, 1 * 128
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"model.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} of layer {layer}"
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

    # Encoder TP 1: each rank holds the full vision encoder and projector.
    v = "visual.vision_model"
    patch = tensors[f"{v}.embeddings.patch_embedding.weight"]
    same_on_each_rank("visual.patch_weight", patch.reshape(patch.shape[0], -1).T)
    same_on_each_rank(
        "visual.position_embedding.weight",
        tensors[f"{v}.embeddings.position_embedding.weight"],
    )
    same_on_each_rank(
        "visual.post_layernorm.weight", tensors[f"{v}.post_layernorm.weight"]
    )
    same_on_each_rank("visual.merger.norm.weight", tensors["mlp_AR.pre_norm.weight"])
    same_on_each_rank("visual.merger.fc1_weight", tensors["mlp_AR.linear_1.weight"].T)
    same_on_each_rank("visual.merger.fc2_weight", tensors["mlp_AR.linear_2.weight"].T)
    for layer in range(NUM_VISION_LAYERS):
        ours = f"visual.blocks.{layer}"
        hf = f"{v}.encoder.layers.{layer}"
        attn = f"{hf}.self_attn"
        same_on_each_rank(
            f"{ours}.attn.qkv_weight",
            torch.cat(
                [tensors[f"{attn}.{p}_proj.weight"] for p in ("q", "k", "v")], dim=0
            ).T,
        )
        same_on_each_rank(
            f"{ours}.attn.qkv_bias",
            torch.cat([tensors[f"{attn}.{p}_proj.bias"] for p in ("q", "k", "v")]),
        )
        same_on_each_rank(
            f"{ours}.attn.proj_weight", tensors[f"{attn}.out_proj.weight"].T
        )
        same_on_each_rank(f"{ours}.mlp.fc1_weight", tensors[f"{hf}.mlp.fc1.weight"].T)
        same_on_each_rank(f"{ours}.mlp.fc2_weight", tensors[f"{hf}.mlp.fc2.weight"].T)
        same_on_each_rank(f"{ours}.norm1.weight", tensors[f"{hf}.layer_norm1.weight"])


def _hf_image_features(checkpoint_dir, pixel_values, grid, dtype):
    """Run the HF vision tower and projector. Return one tensor per image."""
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        out = model.model.get_image_features(
            pixel_values.to(dtype), image_grid_thw=grid, return_dict=True
        )
    return [e.float() for e in out.pooler_output]


def test_image_encoder_matches_hf(tiny_checkpoint, image_inputs, embedded):
    """The projected rows in the encoder cache match the HF projector output."""
    pixel_values, grid, _ = image_inputs
    block_ids, buffer = embedded
    assert block_ids.tolist() == [[0], [1]]
    num_merged = [int(n) // 4 for n in grid.prod(dim=1)]

    ref = {
        dtype: _hf_image_features(tiny_checkpoint, pixel_values, grid, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    actual = [buffer[b, :n].float() for b, n in enumerate(num_merged)]
    for a, r in zip(actual, ref[torch.float32]):
        assert a.shape == r.shape == (a.shape[0], HIDDEN)
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        actual,
        name="tiny/image_encoder",
        bc_threshold=0.98,
    )
    # The rows after each image and the free block stay zero.
    for b, n in enumerate(num_merged):
        assert torch.all(buffer[b, n:] == 0)
    assert torch.all(buffer[2] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def test_image_prefill_matches_hf(tiny_checkpoint, image_inputs, executor, embedded):
    """One OCR prefill step gives the HF logits, and padding writes go nowhere."""
    _, _, prompt = image_inputs
    block_ids, _ = embedded
    ids = prompt["input_ids"][0].tolist()
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    image_positions = [p for p, t in enumerate(ids) if t == _reference.IMAGE_TOKEN_ID]
    assert len(image_positions) == _reference.IMAGE_TOKENS
    rows = [image_positions[-1], prompt_len - 1]

    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _hf(tiny_checkpoint, dtype)
        with torch.no_grad():
            logits = model(
                input_ids=prompt["input_ids"],
                pixel_values=prompt["pixel_values"].to(dtype),
                image_grid_thw=prompt["image_grid_thw"],
                mm_token_type_ids=prompt["mm_token_type_ids"],
            ).logits[0]
        ref[dtype] = [logits[r].float() for r in rows]

    # The M-RoPE positions of the prompt, from the model's own hook. The pad
    # positions continue after the prompt.
    feature = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(offset=image_positions[0]),
        data={"image_grid_thw": SimpleNamespace(data=prompt["image_grid_thw"][0])},
    )
    mrope = _run(executor, "mrope", ids, [feature])
    rotary = torch.cat(
        [mrope, mrope[:, -1:] + torch.arange(1, BUCKET - prompt_len + 1)], dim=1
    )

    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # The 448 x 448 page is image 0, in cache block 0. One cache row per image
    # token, in order. A text position holds num_slots, which the merge skips.
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    encoder_slots[torch.tensor(image_positions)] = (
        int(block_ids[0, 0]) * CACHE_BLOCK_SIZE + torch.arange(len(image_positions))
    ).to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    logits = _run(
        executor,
        "step",
        input_ids,
        positions,
        rotary,
        meta,
        torch.tensor(rows),
        encoder_slots,
    )
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in logits],
        name="tiny/image_prefill",
    )
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"
