# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny LLaVA-NeXT model on 2 CPU ranks (TP 2, encoder DP 2), without vLLM. CPU only.

The test saves a tiny random checkpoint with the key layout and the float16
dtype of the pinned checkpoint (``llava_next_reference.save_tiny_checkpoint``:
2 text layers with 4 Q heads and 2 KV heads of head_dim 128, 3 CLIP layers
with 336 x 336 crops). Each rank builds the model through the factory on the
meta device, runs the production ``load_weights`` and moves to the CPU, as the
model runner does. The kernels run their torch paths. The vision encoder runs
at encoder TP 1 and encoder DP 2: each rank encodes half of the crops of a
call, and an all-gather collects them before the cache write.

The test image is 600 x 320 pixels. It selects the 336 x 672 pinpoint: 3 crops
(the base crop and a 1 x 2 grid), and the anyres merge removes one padding
column on each side of the grid, so the image gives 1704 image tokens.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors (cast to BF16), for the text
   decoder, the lm_head, the vision tower, the projector and the newline.
2. ``test_image_encoder_matches_hf``: ``embed_multimodal`` writes the image
   tokens into the dense cache blocks of the image, and they match the HF
   vision tower, projector and anyres merge (FP32 and BF16, three-way). The
   newline rows hold ``image_newline`` exactly, and the free block stays zero.
3. ``test_image_prefill_and_decode_match_hf``: one prefill step of the image
   prompt, padded to a bucket with the write slot -1, with the image tokens
   merged through the encoder slot mapping, and then one decode step. The
   logits of the last prompt token and of the decode token match HF
   (three-way), and the padding writes do not reach the last KV block.

The ranks run at LNC 1, the tested setup of this folder: the executor gets
``logical_nc_config=1`` and starts its workers with that degree. A trn2 host
exports its own ``NEURON_LOGICAL_NC_CONFIG`` (2 on a trn2.48xlarge), and
without the argument the ranks take that degree. LNC 2 is untested: there, the
1920-token block table of the decode step (60 blocks of 32 tokens) is not a
multiple of the 2 x 128-token tile of the decode mask, and the CPU-mode decode
mask indexes past the table.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_next/test/unit -v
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
    name = "contrib_llava_next_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("llava_next_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
# The LNC degree of the ranks: LNC 1, the tested setup (see the module
# docstring). The executor starts its workers with it, and this process keeps
# its own degree.
LOGICAL_NC_CONFIG = 1
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
NUM_VISION_LAYERS_USED = VISION["num_hidden_layers"] - 1
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]

IMAGE_SIZE = (600, 320)  # width x height
IMAGE_TOKENS = 1704
QUESTION = "Describe the picture in one sentence."

# One crop fills one 640-row attention block. The 3840-token bucket gives 6
# crops per call at encoder DP 2 (3 on each rank): the 3 crops of the image
# and 3 padding crops. The factory needs a bucket that holds the 5 crops of
# the largest image.
VISION_BLOCK = 640
ENCODER_BUCKET = 3840
# The model runner sizes a cache block to one attention block for this model
# (see src/README.md). The image needs 3 dense blocks (640 + 640 + 424 rows),
# block 3 stays free and block 4 is the scratch block.
CACHE_BLOCKS = 5
CACHE_BLOCK_SIZE = VISION_BLOCK

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses blocks 1 to 56.
# The last block (63) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 64
MAX_BLOCKS_PER_SEQ = 60
# The prefill bucket: a multiple of TP, larger than the prompt.
BUCKET = 1792


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_llava_next"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def image_inputs(tiny_checkpoint):
    """The HF processor output of the image prompt."""
    processor = _reference.load_processor(tiny_checkpoint)
    image = _reference.make_image(*IMAGE_SIZE)
    item = _reference.encode_image_prompt(processor, QUESTION, image)
    assert item["ids"].count(_reference.IMAGE_TOKEN_ID) == IMAGE_TOKENS
    assert tuple(item["image_sizes"][0].tolist()) == (IMAGE_SIZE[1], IMAGE_SIZE[0])
    return item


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
                mm_hashes=["picture"],
            )
            block_ids = self.encoder_cache.get_block_ids("picture")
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

    Factory = _local_src.load().LlavaNextForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=VISION_BLOCK,
    )
    encoder_config.resolve_tp_dp(TP)
    assert (encoder_config.tp_size, encoder_config.dp_size) == (1, TP)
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
        encoder_tp_size=1,
        encoder_dp_size=TP,
        logical_nc_config=LOGICAL_NC_CONFIG,
    )


@pytest.fixture(scope="module")
def embedded(executor, image_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    return _run(
        executor, "embed", image_inputs["pixel_values"], image_inputs["image_sizes"]
    )


_HF_MODELS: dict = {}


def _hf(checkpoint_dir, dtype):
    """Return the HF tiny model in ``dtype``, loaded once per module."""
    if dtype not in _HF_MODELS:
        _HF_MODELS[dtype] = _reference.load_hf_model(checkpoint_dir, dtype)
    return _HF_MODELS[dtype]


def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors in BF16."""
    text, vision, projector = (
        _reference.HF_TEXT_PREFIX,
        _reference.HF_VISION_PREFIX,
        _reference.HF_PROJECTOR_PREFIX,
    )
    keys = sorted(_reference.safetensors_keys(tiny_checkpoint))
    tensors = {
        k: v.to(torch.bfloat16)
        for k, v in _reference.read_tensors(tiny_checkpoint, keys).items()
    }

    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "self_attn.input_layernorm.weight",
        "mlp.post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_layer = [
        "attn.norm.weight",
        "attn.norm.bias",
        "attn.qkv_weight",
        "attn.qkv_bias",
        "attn.proj_weight",
        "attn.proj_bias",
        "norm2.weight",
        "norm2.bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_embedding_weight",
        "visual.class_embedding",
        "visual.position_embedding",
        "visual.pre_layernorm.weight",
        "visual.pre_layernorm.bias",
        "visual.projector.linear_1.weight",
        "visual.projector.linear_1.bias",
        "visual.projector.linear_2.weight",
        "visual.projector.linear_2.bias",
        "visual.image_newline",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_layer]
    for layer in range(NUM_VISION_LAYERS_USED):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in vision_layer]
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
    lm_head = tensors[_reference.HF_LM_HEAD_KEY]
    assert torch.equal(cat("lm_head.weight", 1).T[: len(lm_head)], lm_head)
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    # Per rank at TP 2: 2 Q heads and 1 KV head of head_dim 128.
    q, kv = 2 * HEAD_DIM, HEAD_DIM
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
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
        same_on_each_rank(
            f"{ours}.self_attn.input_layernorm.weight",
            tensors[f"{hf}.input_layernorm.weight"],
        )
        same_on_each_rank(
            f"{ours}.mlp.post_attention_layernorm.weight",
            tensors[f"{hf}.post_attention_layernorm.weight"],
        )
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    # Encoder TP 1: every rank holds the whole tower.
    patch = tensors[f"{vision}.embeddings.patch_embedding.weight"]
    same_on_each_rank(
        "visual.patch_embedding_weight", patch.reshape(patch.shape[0], -1).T
    )
    same_on_each_rank(
        "visual.class_embedding", tensors[f"{vision}.embeddings.class_embedding"]
    )
    same_on_each_rank(
        "visual.position_embedding",
        tensors[f"{vision}.embeddings.position_embedding.weight"],
    )
    for leaf in ("weight", "bias"):
        same_on_each_rank(
            f"visual.pre_layernorm.{leaf}", tensors[f"{vision}.pre_layrnorm.{leaf}"]
        )
        for linear in ("linear_1", "linear_2"):
            same_on_each_rank(
                f"visual.projector.{linear}.{leaf}",
                tensors[f"{projector}.{linear}.{leaf}"],
            )
    same_on_each_rank("visual.image_newline", tensors[_reference.HF_IMAGE_NEWLINE_KEY])
    for layer in range(NUM_VISION_LAYERS_USED):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.encoder.layers.{layer}"
        weights = [tensors[f"{hf}.self_attn.{p}_proj.weight"] for p in "qkv"]
        same_on_each_rank(f"{ours}.attn.qkv_weight", torch.cat(weights, dim=0).T)
        biases = [tensors[f"{hf}.self_attn.{p}_proj.bias"] for p in "qkv"]
        same_on_each_rank(f"{ours}.attn.qkv_bias", torch.cat(biases, dim=0))
        same_on_each_rank(
            f"{ours}.attn.proj_weight", tensors[f"{hf}.self_attn.out_proj.weight"].T
        )
        same_on_each_rank(
            f"{ours}.attn.proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        for leaf in ("weight", "bias"):
            same_on_each_rank(
                f"{ours}.attn.norm.{leaf}", tensors[f"{hf}.layer_norm1.{leaf}"]
            )
            same_on_each_rank(
                f"{ours}.norm2.{leaf}", tensors[f"{hf}.layer_norm2.{leaf}"]
            )
        for fc in ("fc1", "fc2"):
            same_on_each_rank(
                f"{ours}.mlp.{fc}_weight", tensors[f"{hf}.mlp.{fc}.weight"].T
            )
            same_on_each_rank(f"{ours}.mlp.{fc}_bias", tensors[f"{hf}.mlp.{fc}.bias"])


def _hf_image_features(checkpoint_dir, image_inputs, dtype):
    """Run the HF tower, projector and anyres merge. Return ``[tokens, hidden]``."""
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        out = model.model.get_image_features(
            image_inputs["pixel_values"].to(dtype),
            image_inputs["image_sizes"],
            vision_feature_layer=-2,
            vision_feature_select_strategy="default",
        )
    (features,) = out.pooler_output
    return features.float()


def _image_rows(block_ids: list[int]) -> list[int]:
    """The flat cache row of each image token: dense blocks, in token order."""
    return [
        block_ids[j // CACHE_BLOCK_SIZE] * CACHE_BLOCK_SIZE + j % CACHE_BLOCK_SIZE
        for j in range(IMAGE_TOKENS)
    ]


def test_image_encoder_matches_hf(tiny_checkpoint, image_inputs, embedded):
    """The image tokens in the encoder cache match the HF anyres features."""
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    block_ids, buffer = embedded
    assert len(block_ids) == len(
        EncoderCacheBlocks.dense_tokens_per_block(IMAGE_TOKENS, CACHE_BLOCK_SIZE)
    )
    rows = _image_rows(block_ids.tolist())
    flat = buffer.reshape(-1, HIDDEN)
    ours = flat[rows].float()

    ref = {
        dtype: _hf_image_features(tiny_checkpoint, image_inputs, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (IMAGE_TOKENS, HIDDEN)

    # The newline rows hold image_newline (BF16) exactly.
    model = _hf(tiny_checkpoint, torch.bfloat16)
    newline = model.model.image_newline.detach()
    layout = _local_src.load("anyres").plan_image_layout(
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        _reference.PINNED_CONFIG["image_grid_pinpoints"],
    )
    newline_rows = [row for src, row in zip(layout.sources, rows) if src < 0]
    assert len(newline_rows) == 24
    assert torch.equal(flat[newline_rows], newline.expand(len(newline_rows), -1))

    # The free block (not the image's, not scratch) stays zero.
    free = set(range(CACHE_BLOCKS - 1)) - set(block_ids.tolist())
    assert free
    for block in free:
        assert bool((buffer[block] == 0).all())

    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours],
        name="tiny/image_encoder",
    )


def _hf_last_logits(checkpoint_dir, image_inputs, ids, dtype):
    """Return the HF logits of the last position of ``ids`` (with the image)."""
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        logits = model(
            input_ids=torch.tensor([ids], dtype=torch.long),
            pixel_values=image_inputs["pixel_values"].to(dtype),
            image_sizes=image_inputs["image_sizes"],
        ).logits
    return logits[0, -1].float()


def test_image_prefill_and_decode_match_hf(
    tiny_checkpoint, image_inputs, embedded, executor
):
    """A padded image prefill and one decode step give the HF logits."""
    block_ids, buffer = embedded
    ids = image_inputs["ids"]
    num_tokens = len(ids)
    assert num_tokens + 1 <= len(range(1, MAX_BLOCKS_PER_SEQ)) * KV_BLOCK_SIZE
    assert num_tokens < BUCKET and BUCKET % TP == 0

    # The KV blocks of the sequence: 1, 2, ... (block 0 is the null block).
    seq_blocks = list(range(1, (num_tokens + 1) // KV_BLOCK_SIZE + 2))
    assert seq_blocks[-1] < NUM_KV_BLOCKS - 1
    block_table = torch.zeros(1, MAX_BLOCKS_PER_SEQ, dtype=torch.int32)
    block_table[0, : len(seq_blocks)] = torch.tensor(seq_blocks)

    def slot(position: int) -> int:
        return (
            seq_blocks[position // KV_BLOCK_SIZE] * KV_BLOCK_SIZE
            + position % KV_BLOCK_SIZE
        )

    # Prefill: the prompt, then padding to the bucket with the write slot -1.
    pad = BUCKET - num_tokens
    input_ids = torch.tensor(ids + [0] * pad, dtype=torch.long)
    positions = torch.tensor(list(range(num_tokens)) + [0] * pad, dtype=torch.long)
    slot_mapping = torch.tensor([slot(p) for p in range(num_tokens)] + [-1] * pad)
    # The encoder slot of each prompt position: the cache row of an image
    # token, or one past the last row for a text or padding position.
    text_slot = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    image_rows = iter(_image_rows(block_ids.tolist()))
    encoder_slots = torch.tensor(
        [next(image_rows) if t == _reference.IMAGE_TOKEN_ID else text_slot for t in ids]
        + [text_slot] * pad,
        dtype=torch.int32,
    )
    metadata = _reference.attn_metadata(
        NUM_LAYERS, block_table, slot_mapping, KV_BLOCK_SIZE, num_tokens
    )
    prefill_logits = _run(
        executor,
        "step",
        input_ids,
        positions,
        metadata,
        torch.tensor([num_tokens - 1]),
        encoder_slots,
    )
    assert prefill_logits.shape[-1] >= TEXT["vocab_size"]
    prefill_logits = prefill_logits[0, : TEXT["vocab_size"]].float()

    # The padding writes went to the null block, not to the last block.
    assert float(_run(executor, "last_block_abs_max").max()) == 0.0

    # Decode the FP32 HF argmax token.
    ref_prefill = {
        dtype: _hf_last_logits(tiny_checkpoint, image_inputs, ids, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    token = int(ref_prefill[torch.float32].argmax())
    decode_metadata = _reference.attn_metadata(
        NUM_LAYERS, block_table, torch.tensor([slot(num_tokens)]), KV_BLOCK_SIZE, 1
    )
    decode_logits = _run(
        executor,
        "step",
        torch.tensor([token], dtype=torch.long),
        torch.tensor([num_tokens], dtype=torch.long),
        decode_metadata,
        torch.tensor([0]),
        None,
    )
    decode_logits = decode_logits[0, : TEXT["vocab_size"]].float()
    ref_decode = {
        dtype: _hf_last_logits(tiny_checkpoint, image_inputs, ids + [token], dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }

    assert_close_three_way(
        [ref_prefill[torch.float32], ref_decode[torch.float32]],
        [ref_prefill[torch.bfloat16], ref_decode[torch.bfloat16]],
        [prefill_logits, decode_logits],
        name="tiny/image_prefill_and_decode",
    )
