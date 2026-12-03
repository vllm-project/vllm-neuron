# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Bee model on 2 CPU ranks (TP 2, encoder TP 2), without vLLM. CPU only.

The test saves a tiny random checkpoint in the key layout and the BF16 dtype of
the pinned checkpoint (``bee_reference.save_tiny_checkpoint``: 2 Qwen3 layers
with 4 Q heads and 2 KV heads of head_dim 128, 2 SigLIP layers with 384 x 384
tiles, and the pinpoints and the ``anyres_max_6`` layout of the pinned
config). Each rank builds the model through the factory on the meta device,
runs the production ``load_weights`` and moves to the CPU, as the model runner
does. The kernels run their torch paths. The vision tower runs at encoder TP 2:
each rank holds half of the heads, of the MLP and of the projector.

The image is 1920 x 1080 pixels, the size of the image of the integration
test. It selects the 1152 x 1920 pinpoint: 16 tiles (the base tile and a
3 x 5 grid). The unpad step removes 3 rows at the top and 3 at the bottom of the
81 x 135 grid, and the ``anyres_max_6`` step downscales the 75 x 135 grid to
49 x 88 with bilinear interpolation, so the image gives 729 + 49 * 89 = 5090
image rows. The pixel values are random: the test does not need the
checkpoint's image processor.

The reference is ``bee_reference.ReferenceBee``: the transformers
``Qwen3ForCausalLM`` and ``SiglipVisionModel`` with the projector and the
anyres pack of the checkpoint's ``modeling_bee.py`` written out in torch.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors, for the text decoder, the
   lm_head, the vision tower, the projector and the newline.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   5090 image rows into the dense cache blocks of the image, and they match the
   reference (FP32 and BF16, three-way). The free block stays zero.
3. ``test_image_prefill_and_decode_match_reference``: one prefill step of the
   image prompt, padded to a bucket with the write slot -1, with the image rows
   merged through the encoder slot mapping, and then one decode step. The
   logits of the last prompt token and of the decode token match the
   reference (three-way), and the padding writes do not reach the last KV
   block.

The ranks run at LNC 1, the tested setup of this folder: the executor gets
``logical_nc_config=1`` and starts its workers with that degree. A trn2 host
exports its own ``NEURON_LOGICAL_NC_CONFIG`` (2 on a trn2.48xlarge), and
without the argument the ranks take that degree. LNC 2 is untested: there, the
5760-token block table of the decode step (180 blocks of 32 tokens) is not a
multiple of the 2 x 128-token tile of the decode mask, and the CPU-mode decode
mask indexes past the table.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bee/test/unit -v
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
    name = "contrib_bee_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bee_reference")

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
NUM_VISION_LAYERS = VISION["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]
IMAGE_TOKEN = _reference.TINY_IMAGE_TOKEN_ID

IMAGE_SIZE = (1080, 1920)  # height x width
NUM_TILES = 16
IMAGE_TOKENS = 5090

# One tile fills one 729-row attention block. The 11664-row bucket holds the
# 16 tiles of the image. The factory needs a bucket that holds the 37 tiles of
# the largest image, so the 29160-row bucket is there too.
TILE_ROWS = 729
ENCODER_BUCKETS = [16 * TILE_ROWS, 40 * TILE_ROWS]
# One cache block holds 729 rows. The image needs 7 dense blocks, block 7 stays
# free and block 8 is the scratch block.
CACHE_BLOCKS = 9

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses blocks 1 to
# 161. The last block (199) stays unused, so a padding write that wraps to the
# last block shows up there.
NUM_KV_BLOCKS = 200
MAX_BLOCKS_PER_SEQ = 180
# The prefill bucket: a multiple of TP, larger than the prompt.
BUCKET = 5120


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_bee"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def image_inputs():
    """Random pixel values of the 16 tiles and the prompt ids of the image turn."""
    generator = torch.Generator().manual_seed(7)
    pixel_values = torch.rand(NUM_TILES, 3, 384, 384, generator=generator) * 2 - 1
    ids = [11, 22, 33] + [IMAGE_TOKEN] * IMAGE_TOKENS + [44, 55, 66, 77]
    return {
        "pixel_values": pixel_values,
        "image_sizes": torch.tensor([list(IMAGE_SIZE)]),
        "ids": ids,
    }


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
                pixel_values=[pixel_values],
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
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    Factory = _local_src.load().BeeForConditionalGeneration
    hf_config = _reference.read_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=ENCODER_BUCKETS,
        encoder_attention_block_size=TILE_ROWS,
        tp_size=TP,
    )
    encoder_config.resolve_tp_dp(TP)
    assert (encoder_config.tp_size, encoder_config.dp_size) == (TP, 1)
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
        block_size=TILE_ROWS,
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
        logical_nc_config=LOGICAL_NC_CONFIG,
    )


@pytest.fixture(scope="module")
def embedded(executor, image_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    return _run(
        executor, "embed", image_inputs["pixel_values"], image_inputs["image_sizes"]
    )


_REFERENCES: dict = {}


def _ref(checkpoint_dir, dtype):
    """Return the tiny reference model in ``dtype``, loaded once per module."""
    if dtype not in _REFERENCES:
        _REFERENCES[dtype] = _reference.load_reference(checkpoint_dir, dtype)
    return _REFERENCES[dtype]


def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors."""
    text = _reference.HF_TEXT_PREFIX
    vision = _reference.HF_VISION_PREFIX
    projector = _reference.HF_PROJECTOR_PREFIX
    tensors = _reference.read_tensors(tiny_checkpoint)

    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_layer = [
        "self_attn.qkv_weight",
        "self_attn.qkv_bias",
        "self_attn.out_proj_weight",
        "self_attn.out_proj_bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
        "layer_norm1.weight",
        "layer_norm1.bias",
        "layer_norm2.weight",
        "layer_norm2.bias",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_embedding_weight",
        "visual.patch_embedding_bias",
        "visual.position_embedding",
        "visual.image_newline",
        "visual.multi_modal_projector.pre_norm.weight",
        "visual.multi_modal_projector.pre_norm.bias",
        "visual.multi_modal_projector.linear_1_weight",
        "visual.multi_modal_projector.linear_1_bias",
        "visual.multi_modal_projector.linear_2_weight",
        "visual.multi_modal_projector.linear_2_bias",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_layer]
    for layer in range(NUM_VISION_LAYERS):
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
        for norm in ("q_norm", "k_norm"):
            same_on_each_rank(
                f"{ours}.self_attn.{norm}.weight",
                tensors[f"{hf}.self_attn.{norm}.weight"],
            )
        for norm in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.mlp.{proj}_weight", dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    # The vision tower: encoder TP 2 splits the heads, the MLP and the projector.
    # The per-rank MLP and projector sizes are zero-padded to a multiple of 128.
    patch = tensors[f"{vision}.embeddings.patch_embedding.weight"]
    same_on_each_rank(
        "visual.patch_embedding_weight", patch.reshape(patch.shape[0], -1).T
    )
    same_on_each_rank(
        "visual.patch_embedding_bias",
        tensors[f"{vision}.embeddings.patch_embedding.bias"],
    )
    same_on_each_rank(
        "visual.position_embedding",
        tensors[f"{vision}.embeddings.position_embedding.weight"],
    )
    same_on_each_rank("visual.image_newline", tensors[_reference.HF_IMAGE_NEWLINE_KEY])

    def unpad_cat(name, dim, shard):
        """Concatenate the rank shards of ``name`` without their zero padding."""
        parts = []
        for shards in per_rank:
            part = shards[name]
            pad = part.narrow(dim, shard, part.shape[dim] - shard)
            assert bool((pad == 0).all()), f"{name} padding is not zero"
            parts.append(part.narrow(dim, 0, shard))
        return torch.cat(parts, dim=dim)

    head_dim = VISION["hidden_size"] // VISION["num_attention_heads"]
    hd = head_dim * VISION["num_attention_heads"] // TP
    mlp_shard = VISION["intermediate_size"] // TP
    for layer in range(NUM_VISION_LAYERS):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.encoder.layers.{layer}"
        for kind, transpose in (("weight", True), ("bias", False)):
            fused = [shards[f"{ours}.self_attn.qkv_{kind}"] for shards in per_rank]
            for i, proj in enumerate("qkv"):
                parts = [
                    (f.T if transpose else f)[i * hd : (i + 1) * hd] for f in fused
                ]
                assert torch.equal(
                    torch.cat(parts, dim=0),
                    tensors[f"{hf}.self_attn.{proj}_proj.{kind}"],
                ), f"{proj}_proj.{kind} of vision layer {layer}"
        assert torch.equal(
            cat(f"{ours}.self_attn.out_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.out_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.out_proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        assert torch.equal(
            unpad_cat(f"{ours}.mlp.fc1_weight", 1, mlp_shard).T,
            tensors[f"{hf}.mlp.fc1.weight"],
        )
        assert torch.equal(
            unpad_cat(f"{ours}.mlp.fc1_bias", 0, mlp_shard),
            tensors[f"{hf}.mlp.fc1.bias"],
        )
        assert torch.equal(
            unpad_cat(f"{ours}.mlp.fc2_weight", 0, mlp_shard).T,
            tensors[f"{hf}.mlp.fc2.weight"],
        )
        same_on_each_rank(f"{ours}.mlp.fc2_bias", tensors[f"{hf}.mlp.fc2.bias"])
        for norm in ("layer_norm1", "layer_norm2"):
            for leaf in ("weight", "bias"):
                same_on_each_rank(
                    f"{ours}.{norm}.{leaf}", tensors[f"{hf}.{norm}.{leaf}"]
                )

    proj_shard = 4 * HIDDEN // TP
    p = "visual.multi_modal_projector"
    for leaf in ("weight", "bias"):
        same_on_each_rank(
            f"{p}.pre_norm.{leaf}", tensors[f"{projector}.pre_norm.{leaf}"]
        )
    assert torch.equal(
        unpad_cat(f"{p}.linear_1_weight", 1, proj_shard).T,
        tensors[f"{projector}.linear_1.weight"],
    )
    assert torch.equal(
        unpad_cat(f"{p}.linear_1_bias", 0, proj_shard),
        tensors[f"{projector}.linear_1.bias"],
    )
    assert torch.equal(
        unpad_cat(f"{p}.linear_2_weight", 0, proj_shard).T,
        tensors[f"{projector}.linear_2.weight"],
    )
    same_on_each_rank(f"{p}.linear_2_bias", tensors[f"{projector}.linear_2.bias"])


def _image_rows(block_ids: list[int]) -> list[int]:
    """The flat cache row of each image row: dense blocks, in token order."""
    return [
        block_ids[j // TILE_ROWS] * TILE_ROWS + j % TILE_ROWS
        for j in range(IMAGE_TOKENS)
    ]


def test_image_encoder_matches_reference(tiny_checkpoint, image_inputs, embedded):
    """The image rows in the encoder cache match the reference anyres features."""
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    block_ids, buffer = embedded
    assert len(block_ids) == len(
        EncoderCacheBlocks.dense_tokens_per_block(IMAGE_TOKENS, TILE_ROWS)
    )
    rows = _image_rows(block_ids.tolist())
    flat = buffer.reshape(-1, HIDDEN)
    ours = flat[rows].float()

    with torch.no_grad():
        ref = {
            dtype: _ref(tiny_checkpoint, dtype)
            .image_features(image_inputs["pixel_values"], IMAGE_SIZE)
            .float()
            for dtype in (torch.float32, torch.bfloat16)
        }
    assert ref[torch.float32].shape == (IMAGE_TOKENS, HIDDEN)

    # The block that is neither the image's nor the scratch block stays zero.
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


def test_image_prefill_and_decode_match_reference(
    tiny_checkpoint, image_inputs, embedded, executor
):
    """A padded image prefill and one decode step give the reference logits."""
    block_ids, _ = embedded
    ids = image_inputs["ids"]
    num_tokens = len(ids)
    assert num_tokens < BUCKET and BUCKET % TP == 0

    # The KV blocks of the sequence: 1, 2, ... (block 0 is the null block).
    seq_blocks = list(range(1, (num_tokens + 1) // KV_BLOCK_SIZE + 2))
    assert len(seq_blocks) <= MAX_BLOCKS_PER_SEQ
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
    text_slot = CACHE_BLOCKS * TILE_ROWS
    image_rows = iter(_image_rows(block_ids.tolist()))
    encoder_slots = torch.tensor(
        [next(image_rows) if t == IMAGE_TOKEN else text_slot for t in ids]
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

    pixel_values = image_inputs["pixel_values"]
    with torch.no_grad():
        ref_prefill = {
            dtype: _ref(tiny_checkpoint, dtype)(ids, pixel_values, IMAGE_SIZE)
            for dtype in (torch.float32, torch.bfloat16)
        }
    # Decode the FP32 reference argmax token.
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
    with torch.no_grad():
        ref_decode = {
            dtype: _ref(tiny_checkpoint, dtype)(ids + [token], pixel_values, IMAGE_SIZE)
            for dtype in (torch.float32, torch.bfloat16)
        }

    assert_close_three_way(
        [ref_prefill[torch.float32], ref_decode[torch.float32]],
        [ref_prefill[torch.bfloat16], ref_decode[torch.bfloat16]],
        [prefill_logits, decode_logits],
        name="tiny/image_prefill_and_decode",
    )
