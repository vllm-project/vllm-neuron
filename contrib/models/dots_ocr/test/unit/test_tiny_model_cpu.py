# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny dots.ocr model on 2 CPU ranks (TP 2), without vLLM. CPU only.

The test saves a tiny random checkpoint with the dots.ocr key layout
(``dots_ocr_reference.save_tiny_checkpoint``). Each rank builds the model
through the factory on the meta device, runs the production ``load_weights``
and moves to the CPU, as the model runner does. The kernels run their torch
paths. The text stack runs at TP 2 and the vision tower at encoder TP 2.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly, for the text stack
   (the fused Q, K and V weights and biases), the LM head and the vision
   tower.
2. ``test_image_encoder_matches_hf``: ``embed_multimodal`` writes the merged
   image tokens into one block of an encoder cache, and they match the HF
   remote-code vision tower (FP32 and BF16, three-way). The rest of that
   block and the free block stay zero.
3. ``test_image_prefill_matches_hf``: one prefill step of the OCR prompt,
   padded to a bucket with the write slot -1, with the image embeddings
   merged through the encoder slot mapping. The logits at the last image
   token and at the last prompt token match HF (three-way), and the padding
   writes do not reach the last KV block.
4. ``test_decode_steps_match_hf``: four decode steps after the prefill,
   teacher-forced with the HF FP32 greedy tokens, give the HF logits
   (three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/dots_ocr/test/unit -v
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
    name = "contrib_dots_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("dots_ocr_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
NUM_LAYERS = _reference.TINY_TEXT_CONFIG["num_hidden_layers"]
NUM_VISION_LAYERS = _reference.TINY_VISION_CONFIG["num_hidden_layers"]
HIDDEN = _reference.TINY_TEXT_CONFIG["hidden_size"]

# The test image: the page resized to 224 x 280 pixels (multiples of 28), so
# 16 x 20 = 320 patches fit one 384-row encoder block, and 80 image tokens.
IMAGE_SIZE = (224, 280)
VISION_BLOCK = 384
# The model runner sizes the cache block of a model that is not in the
# plugin's own registry from the encoder attention block: VISION_BLOCK merged
# rows (see src/README.md). Block 0 gets the image, block 1 stays free and
# block 2 is the scratch block.
CACHE_BLOCKS = 3
CACHE_BLOCK_SIZE = VISION_BLOCK

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses blocks 1-4.
# The last block (15) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 16
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 128


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_dots_ocr"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def ocr_inputs(tiny_checkpoint):
    """The test image, its HF pixel values and grid, and the OCR prompt ids."""
    from transformers import AutoTokenizer

    image = _reference.make_page_image().resize(IMAGE_SIZE)
    pixel_values, grid = _reference.reference_pixel_values(
        tiny_checkpoint, image, max_pixels=VISION_BLOCK * 14 * 14
    )
    assert grid.tolist() == [[1, IMAGE_SIZE[1] // 14, IMAGE_SIZE[0] // 14]]
    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    ids = _reference.image_prompt_ids(
        tiny_checkpoint, tokenizer, _reference.image_tokens(image), "Read the text."
    )
    return pixel_values, grid, ids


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
            self.model.embed_multimodal(
                pixel_values=pixel_values,
                image_grid_thw=grid,
                encoder_cache=self.encoder_cache,
                mm_hashes=["page"],
            )
            block_ids = self.encoder_cache.get_block_ids("page")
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
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    Factory = _local_src.load().DotsOCRForCausalLM
    hf_config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[VISION_BLOCK],
        encoder_attention_block_size=VISION_BLOCK,
        tp_size=TP,
    )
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
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=TP,
        encoder_dp_size=1,
    )


@pytest.fixture(scope="module")
def embedded(executor, ocr_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    pixel_values, grid, _ = ocr_inputs
    return _run(executor, "embed", pixel_values, grid)


def _hf_models():
    """Return the HF reference models, loaded once per module and dtype."""
    cache = {}

    def get(kind, checkpoint_dir, dtype):
        key = (kind, dtype)
        if key not in cache:
            if kind == "text":
                cache[key] = _reference.load_reference_text_model(checkpoint_dir, dtype)
            else:
                cache[key] = _reference.load_reference_vision_tower(
                    checkpoint_dir, dtype
                )
        return cache[key]

    return get


_hf = _hf_models()


def _hf_image_embeds(checkpoint_dir, pixel_values, grid, dtype):
    vision = _hf("vision", checkpoint_dir, dtype)
    with torch.no_grad():
        return vision(pixel_values.to(dtype), grid, bf16=False)


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.read_tensors(tiny_checkpoint)
    vision = _reference.VISION_PREFIX

    names = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "visual.patch_embed.proj.weight",
        "visual.patch_embed.proj.bias",
        "visual.patch_embed.norm.weight",
        "visual.post_trunk_norm.weight",
        "visual.merger.ln_q.weight",
        "visual.merger.ln_q.bias",
        "visual.merger.fc1_weight",
        "visual.merger.fc1_bias",
        "visual.merger.fc2_weight",
        "visual.merger.fc2_bias",
    ]
    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.qkv_proj_bias",
        "self_attn.o_proj_weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_layer = [
        "attn.qkv_weight",
        "attn.proj_weight",
        "norm1.weight",
        "norm2.weight",
        "mlp.fc1_weight",
        "mlp.fc2_weight",
        "mlp.fc3_weight",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"model.layers.{layer}.{leaf}" for leaf in text_layer]
    for layer in range(NUM_VISION_LAYERS):
        names += [f"visual.blocks.{layer}.{leaf}" for leaf in vision_layer]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    assert torch.equal(
        cat("model.embed_tokens.weight", 0), tensors["model.embed_tokens.weight"]
    )
    assert torch.equal(cat("lm_head.weight", 0), tensors["lm_head.weight"])
    same_on_each_rank("model.norm.weight", tensors["model.norm.weight"])

    head_dim = HIDDEN // _reference.TINY_TEXT_CONFIG["num_attention_heads"]
    q, kv = 2 * head_dim, 1 * head_dim  # per rank at TP 2
    for layer in range(NUM_LAYERS):
        p = f"model.layers.{layer}"
        weights = [shards[f"{p}.self_attn.qkv_proj_weight"] for shards in per_rank]
        biases = [shards[f"{p}.self_attn.qkv_proj_bias"] for shards in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in weights], dim=1).T
            bias = torch.cat([b[start : start + size] for b in biases], dim=0)
            assert torch.equal(weight, tensors[f"{p}.self_attn.{leaf}.weight"]), (
                f"{leaf} weight of layer {layer}"
            )
            assert torch.equal(bias, tensors[f"{p}.self_attn.{leaf}.bias"]), (
                f"{leaf} bias of layer {layer}"
            )
        assert torch.equal(
            cat(f"{p}.self_attn.o_proj_weight", 0).T,
            tensors[f"{p}.self_attn.o_proj.weight"],
        )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{p}.{norm}.weight", tensors[f"{p}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{p}.mlp.{proj}_weight", dim).T,
                tensors[f"{p}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    patch = tensors[f"{vision}patch_embed.patchifier.proj.weight"]
    same_on_each_rank("visual.patch_embed.proj.weight", patch)
    for ours, hf in (
        ("patch_embed.proj.bias", "patch_embed.patchifier.proj.bias"),
        ("patch_embed.norm.weight", "patch_embed.patchifier.norm.weight"),
        ("post_trunk_norm.weight", "post_trunk_norm.weight"),
        ("merger.ln_q.weight", "merger.ln_q.weight"),
        ("merger.ln_q.bias", "merger.ln_q.bias"),
        ("merger.fc2_bias", "merger.mlp.2.bias"),
    ):
        same_on_each_rank(f"visual.{ours}", tensors[f"{vision}{hf}"])
    assert torch.equal(
        cat("visual.merger.fc1_weight", 1).T, tensors[f"{vision}merger.mlp.0.weight"]
    )
    assert torch.equal(
        cat("visual.merger.fc1_bias", 0), tensors[f"{vision}merger.mlp.0.bias"]
    )
    assert torch.equal(
        cat("visual.merger.fc2_weight", 0).T, tensors[f"{vision}merger.mlp.2.weight"]
    )

    vision_heads = _reference.TINY_VISION_CONFIG["num_attention_heads"]
    vision_dim = _reference.TINY_VISION_CONFIG["embed_dim"]
    hd = (vision_heads // TP) * (vision_dim // vision_heads)  # per rank
    for layer in range(NUM_VISION_LAYERS):
        ours = f"visual.blocks.{layer}"
        hf = f"{vision}blocks.{layer}"
        # [num_chunks, H, 3 * hd]; one chunk at this width.
        qkv = [shards[f"{ours}.attn.qkv_weight"][0] for shards in per_rank]
        full = tensors[f"{hf}.attn.qkv.weight"]  # [3 * H, H]
        for i in range(3):
            weight = torch.cat([w[:, i * hd : (i + 1) * hd] for w in qkv], dim=1).T
            assert torch.equal(weight, full[i * vision_dim : (i + 1) * vision_dim]), (
                f"vision qkv part {i} of layer {layer}"
            )
        assert torch.equal(
            cat(f"{ours}.attn.proj_weight", 0).T, tensors[f"{hf}.attn.proj.weight"]
        )
        for norm in ("norm1", "norm2"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("fc1", 2), ("fc3", 2), ("fc2", 1)):
            # [num_chunks, ...]; one chunk at this width.
            got = cat(f"{ours}.mlp.{proj}_weight", dim)[0].T
            assert torch.equal(got, tensors[f"{hf}.mlp.{proj}.weight"]), (
                f"vision {proj} of layer {layer}"
            )


@pytest.mark.timeout(1800)
def test_image_encoder_matches_hf(tiny_checkpoint, ocr_inputs, embedded):
    """The merged image tokens in the encoder cache match the HF vision tower."""
    pixel_values, grid, ids = ocr_inputs
    block_ids, buffer = embedded
    num_merged = ids.count(_reference.IMAGE_TOKEN_ID)
    assert block_ids.tolist() == [0]

    ref = {
        dtype: _hf_image_embeds(tiny_checkpoint, pixel_values, grid, dtype).float()
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (num_merged, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [buffer[0, :num_merged].float()],
        name="tiny/image_encoder",
    )
    # The rest of the image's cache block and the free block 1 stay zero. The
    # padding rows of the encoder block go to the scratch block (2).
    assert torch.all(buffer[0, num_merged:] == 0)
    assert torch.all(buffer[1] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.zeros((len(rows), MAX_BLOCKS_PER_SEQ), dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _hf_logits(checkpoint_dir, ids, pixel_values, grid, rows):
    """Return the HF logits of ``rows`` for FP32 and BF16."""
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        embeds = _hf_image_embeds(checkpoint_dir, pixel_values, grid, dtype)
        logits = _reference.reference_logits(
            _hf("text", checkpoint_dir, dtype), ids, embeds
        )
        ref[dtype] = [logits[r] for r in rows]
    return ref


def _prefill(executor, ids, block_ids, rows):
    """Run one prefill step of ``ids``, padded to BUCKET with write slot -1."""
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # One cache row per image token, in order, at the start of the image's
    # cache block. A text position holds num_slots, which the merge skips.
    image_positions = [p for p, t in enumerate(ids) if t == _reference.IMAGE_TOKEN_ID]
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    encoder_slots[torch.tensor(image_positions)] = (
        int(block_ids[0]) * CACHE_BLOCK_SIZE + torch.arange(len(image_positions))
    ).to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    return _run(
        executor, "step", input_ids, positions, meta, torch.tensor(rows), encoder_slots
    )


@pytest.mark.timeout(1800)
def test_image_prefill_matches_hf(tiny_checkpoint, ocr_inputs, executor, embedded):
    """One OCR prefill step gives the HF logits, and padding writes go nowhere."""
    pixel_values, grid, ids = ocr_inputs
    block_ids, _ = embedded
    image_positions = [p for p, t in enumerate(ids) if t == _reference.IMAGE_TOKEN_ID]
    rows = [image_positions[-1], len(ids) - 1]

    ref = _hf_logits(tiny_checkpoint, ids, pixel_values, grid, rows)
    logits = _prefill(executor, ids, block_ids, rows)
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in logits],
        name="tiny/image_prefill",
    )
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"


DECODE_STEPS = 4


@pytest.mark.timeout(1800)
def test_decode_steps_match_hf(tiny_checkpoint, ocr_inputs, executor, embedded):
    """Decode steps after the OCR prefill give the HF logits (three-way).

    The decode steps are teacher-forced with the HF FP32 greedy tokens, so
    both sides score the same sequence.
    """
    pixel_values, grid, ids = ocr_inputs
    block_ids, _ = embedded

    # HF FP32 greedy tokens, then the FP32 and BF16 logits of each step.
    embeds = _hf_image_embeds(tiny_checkpoint, pixel_values, grid, torch.float32)
    text = _hf("text", tiny_checkpoint, torch.float32)
    seq = list(ids)
    for _ in range(DECODE_STEPS + 1):
        seq.append(int(_reference.reference_logits(text, seq, embeds)[-1].argmax()))
    rows = list(range(len(ids), len(ids) + DECODE_STEPS))
    ref = _hf_logits(tiny_checkpoint, seq, pixel_values, grid, rows)

    _prefill(executor, ids, block_ids, [len(ids) - 1])
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    ours = []
    for position in rows:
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
            torch.tensor([seq[position]]),
            torch.tensor([position]),
            meta,
            torch.tensor([0]),
            torch.full((1,), num_slots, dtype=torch.int32),
        )
        ours.append(logits[0].float())
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/decode_steps"
    )
