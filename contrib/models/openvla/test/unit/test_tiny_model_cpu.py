# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny OpenVLA model on 2 CPU ranks (TP 2, encoder TP 2). CPU only.

The test saves a tiny random checkpoint with the OpenVLA key names
(``openvla_reference.save_tiny_checkpoint``). Each rank builds the model of
``src/model.py`` on the meta device, runs the production ``load_weights`` and
moves to the CPU, as the model runner does. The kernels run their torch paths.
The tiny geometry keeps the parts that the real model needs: 2 KV heads on
each rank, a DINOv2-style tower with a class token, 4 register tokens and
LayerScale (41 tokens padded to 128), a SigLIP-style tower whose MLP shard has
an odd width, and the 3-layer projector.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly.
2. ``test_checkpoint_coverage``: the weight map covers every checkpoint key
   except the ones that Prismatic does not read, and an unknown or a missing
   key fails the load check.
3. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   image tokens of two images (one full 2-image bucket) into the encoder
   cache, and they match the vision reference (FP32 and BF16, three-way).
4. ``test_images_of_one_step_split_into_bucket_runs``: three images in one
   ``embed_multimodal`` call run as two encoder runs (2 + 1 images); the pad
   block of the second run writes only the scratch block.
5. ``test_image_prefill_and_decode_match_reference``: one prefill step of an
   image prompt, padded to a 64-token bucket with the write slot -1, with the
   image tokens merged through the encoder slot mapping, then 6 decode steps
   on the paged KV cache. The logits match the transformers
   ``LlamaForCausalLM`` with the reference image tokens (three-way), and the
   padding writes do not reach the last KV block.
6. ``test_text_prefill_and_decode_match_reference``: the same for a text-only
   prompt, with an encoder slot mapping that holds only text positions.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/openvla/test/unit -v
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
    name = "contrib_openvla_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("openvla_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

TP = 2
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = HIDDEN // TEXT["num_attention_heads"]
IMAGE_SIZE = VISION["image_size"]
IMAGE_TOKENS = _reference.TINY_NUM_IMAGE_TOKENS
IMAGE_TOKEN_ID = _reference.TINY_IMAGE_TOKEN_ID

# One image in each encoder attention block, and a 2-image bucket.
ENCODER_BUCKET = 2 * IMAGE_TOKENS
# The model runner gives a contrib model cache blocks of
# encoder_attention_block_size rows: one image in each block.
CACHE_BLOCK_SIZE = IMAGE_TOKENS
CACHE_BLOCKS = 6

KV_BLOCK_SIZE = 16
# Block 0 is the null block of padding writes. The sequence uses blocks 1-4.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4]
BUCKET = 64
DECODE_TOKENS = [11, 857, 93, 602, 7, 388]
TEXT_IDS = [1, 21, 734, 55, 989, 413, 44, 2, 277]


def _tiny_vision_config(encoder_config):
    """The tiny vision config of ``openvla_reference.TINY_VISION``."""
    config = _local_src.load("config")
    towers = [
        config.OpenVLAVisionTowerConfig(
            hidden_size=spec["dim"],
            num_heads=spec["heads"],
            intermediate_size=spec["mlp"],
            depth=spec["depth"],
            num_register_tokens=spec["num_reg"],
            layer_scale=spec["layer_scale"],
            checkpoint_prefix=spec["prefix"],
        )
        for spec in VISION["towers"]
    ]
    return config.OpenVLAVisionConfig(
        text_hidden_size=VISION["text_dim"],
        image_size=IMAGE_SIZE,
        patch_size=VISION["patch_size"],
        featurizer=towers[0],
        fused_featurizer=towers[1],
        neuron_config=encoder_config,
    )


class _Harness(nn.Module):
    """Hold the model, its KV caches and its encoder cache."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "params":
            params = dict(self.model.named_parameters())
            return tuple(params[name].detach().clone() for name in args[0])
        if kind == "coverage":
            return _coverage_flags(self.model, *args)
        if kind == "reset":
            self.encoder_cache.clear()
            self.encoder_cache.buffer.zero_()
            for pair in self.caches.values():
                for cache in pair:
                    cache.zero_()
            return torch.zeros(1)
        if kind == "embed":
            pixels, hashes = args
            self.model.embed_multimodal(
                pixel_values=pixels,
                encoder_cache=self.encoder_cache,
                mm_hashes=list(hashes),
            )
            return (
                torch.tensor([self.encoder_cache.get_block_ids(h) for h in hashes]),
                self.encoder_cache.buffer.clone(),
            )
        if kind == "step":
            input_ids, positions, metadata, sampling, slots = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling,
                encoder_embedding_buffer=self.encoder_cache.buffer,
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


def _coverage_flags(model, keys: list[str], expected_left: list[str]) -> torch.Tensor:
    """Run the checkpoint coverage check of ``load_weights`` on a key set.

    Returns four flags: the check passes on ``keys``; the keys that no
    parameter maps are ``expected_left``; an extra unknown key fails the check;
    a missing mapped key fails the check.
    """
    check = _local_src.load("model").check_checkpoint_coverage
    mappings = model.build_weight_mappings()
    unused = model.visual.unused_checkpoint_prefixes()
    keys = set(keys)
    referenced = {
        k for v in mappings.values() for k in (v if isinstance(v, list) else [v])
    }

    def fails(key_set, message):
        try:
            check(key_set, mappings, unused)
        except ValueError as e:
            return message in str(e)
        return False

    check(keys, mappings, unused)
    return torch.tensor(
        [
            True,
            sorted(keys - referenced) == sorted(expected_left),
            fails(keys | {"vision_backbone.featurizer.head.weight"}, "does not load"),
            fails(keys - {"projector.fc3.bias"}, "does not have"),
        ]
    )


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    config = _local_src.load("config")
    model_cls = _local_src.load("model").OpenVLAForActionPrediction
    hf_config = _reference.read_config(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=IMAGE_TOKENS,
        tp_size=TP,
    )
    model_config = config.OpenVLAConfig(
        text_config=config.OpenVLATextConfig.from_configs(hf_config, neuron_config),
        vision_config=_tiny_vision_config(encoder_config),
        image_token_id=hf_config["image_token_index"],
    )
    with torch.device("meta"):
        model = model_cls(model_config)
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
    path = str(tmp_path_factory.mktemp("tiny_openvla"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def executor(tiny_checkpoint):
    return MPExecutor(
        world_size=TP,
        model_load=partial(_load_tiny_model, tiny_checkpoint),
        device="cpu",
        encoder_tp_size=TP,
        encoder_dp_size=1,
    )


@pytest.fixture
def reset(executor):
    """Start each test with empty KV caches and an empty encoder cache."""
    _run(executor, "reset")
    return executor


def _pixels(num_images: int, seed: int) -> torch.Tensor:
    """Random 6-channel pixels in the range of the two normalizations."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(num_images, 6, IMAGE_SIZE, IMAGE_SIZE, generator=gen)


def _reference_image_tokens(checkpoint_dir, pixel_values, dtype):
    """The reference image tokens ``[n * 16, hidden]`` in FP32."""
    return _reference.image_features(
        checkpoint_dir, pixel_values, dtype, VISION
    ).float()


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _reference.tiny_state()
    lm = "language_model.model"
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.projector.fc1_weight",
        "visual.projector.fc1_bias",
        "visual.projector.fc2_weight",
        "visual.projector.fc2_bias",
        "visual.projector.fc3_weight",
        "visual.projector.fc3_bias",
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
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    towers = {
        "featurizer": VISION["towers"][0],
        "fused_featurizer": VISION["towers"][1],
    }
    vision_leaves = [
        "norm1.weight",
        "norm1.bias",
        "norm2.weight",
        "norm2.bias",
        "attn.qkv_weight",
        "attn.qkv_bias",
        "attn.proj_weight",
        "attn.proj_bias",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
    ]
    for tower, spec in towers.items():
        names += [
            f"visual.{tower}.patch_embed_weight",
            f"visual.{tower}.patch_embed_bias",
            f"visual.{tower}.pos_embed",
        ]
        if spec["num_reg"]:
            names += [f"visual.{tower}.cls_token", f"visual.{tower}.reg_token"]
        for block in range(spec["depth"] - 1):
            leaves = vision_leaves + (
                ["ls1_scale", "ls2_scale"] if spec["layer_scale"] else []
            )
            names += [f"visual.{tower}.blocks.{block}.{leaf}" for leaf in leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0),
        tensors[f"{lm}.embed_tokens.weight"],
    )
    assert torch.equal(
        cat("lm_head.weight", 0), tensors["language_model.lm_head.weight"]
    )
    same_on_each_rank("language_model.norm.weight", tensors[f"{lm}.norm.weight"])

    q = kv = 2 * HEAD_DIM  # per rank at TP 2: 2 query heads and 2 KV heads
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{lm}.layers.{layer}"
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

    for tower, spec in towers.items():
        ours, ckpt = f"visual.{tower}", spec["prefix"]
        conv = tensors[f"{ckpt}.patch_embed.proj.weight"]
        same_on_each_rank(
            f"{ours}.patch_embed_weight", conv.reshape(conv.shape[0], -1).T
        )
        same_on_each_rank(
            f"{ours}.patch_embed_bias", tensors[f"{ckpt}.patch_embed.proj.bias"]
        )
        same_on_each_rank(f"{ours}.pos_embed", tensors[f"{ckpt}.pos_embed"])
        if spec["num_reg"]:
            same_on_each_rank(f"{ours}.cls_token", tensors[f"{ckpt}.cls_token"])
            same_on_each_rank(f"{ours}.reg_token", tensors[f"{ckpt}.reg_token"])
        dim = spec["dim"]
        local = dim // TP
        for block in range(spec["depth"] - 1):
            o, c = f"{ours}.blocks.{block}", f"{ckpt}.blocks.{block}"
            # The fused qkv is [Q_all | K_all | V_all]; each rank holds its
            # heads of each part.
            qkv_w = [s[f"{o}.attn.qkv_weight"] for s in per_rank]
            qkv_b = [s[f"{o}.attn.qkv_bias"] for s in per_rank]
            for part in range(3):
                cols = slice(part * local, (part + 1) * local)
                rows = slice(part * dim, (part + 1) * dim)
                weight = torch.cat([w[:, cols] for w in qkv_w], dim=1).T
                assert torch.equal(weight, tensors[f"{c}.attn.qkv.weight"][rows])
                bias = torch.cat([b[cols] for b in qkv_b])
                assert torch.equal(bias, tensors[f"{c}.attn.qkv.bias"][rows])
            assert torch.equal(
                cat(f"{o}.attn.proj_weight", 0).T, tensors[f"{c}.attn.proj.weight"]
            )
            same_on_each_rank(f"{o}.attn.proj_bias", tensors[f"{c}.attn.proj.bias"])
            assert torch.equal(
                cat(f"{o}.mlp.fc1_weight", 1).T, tensors[f"{c}.mlp.fc1.weight"]
            )
            assert torch.equal(
                cat(f"{o}.mlp.fc1_bias", 0), tensors[f"{c}.mlp.fc1.bias"]
            )
            assert torch.equal(
                cat(f"{o}.mlp.fc2_weight", 0).T, tensors[f"{c}.mlp.fc2.weight"]
            )
            same_on_each_rank(f"{o}.mlp.fc2_bias", tensors[f"{c}.mlp.fc2.bias"])
            for norm in ("norm1", "norm2"):
                same_on_each_rank(f"{o}.{norm}.weight", tensors[f"{c}.{norm}.weight"])
                same_on_each_rank(f"{o}.{norm}.bias", tensors[f"{c}.{norm}.bias"])
            if spec["layer_scale"]:
                same_on_each_rank(f"{o}.ls1_scale", tensors[f"{c}.ls1.scale_factor"])
                same_on_each_rank(f"{o}.ls2_scale", tensors[f"{c}.ls2.scale_factor"])

    p = "visual.projector"
    assert torch.equal(cat(f"{p}.fc1_weight", 1).T, tensors["projector.fc1.weight"])
    assert torch.equal(cat(f"{p}.fc1_bias", 0), tensors["projector.fc1.bias"])
    assert torch.equal(cat(f"{p}.fc2_weight", 0).T, tensors["projector.fc2.weight"])
    same_on_each_rank(f"{p}.fc2_bias", tensors["projector.fc2.bias"])
    same_on_each_rank(f"{p}.fc3_weight", tensors["projector.fc3.weight"].T)
    same_on_each_rank(f"{p}.fc3_bias", tensors["projector.fc3.bias"])


@pytest.mark.timeout(900)
def test_checkpoint_coverage(tiny_checkpoint, executor):
    """Only the keys that Prismatic does not read stay unmapped.

    Those are the last block and the final norm of each tower, and the
    attention-pool head of the SigLIP tower. An unknown key and a missing
    mapped key both fail the load check.
    """
    keys = sorted(_reference.tiny_state())
    expected_left = []
    for spec in VISION["towers"]:
        last = f"{spec['prefix']}.blocks.{spec['depth'] - 1}."
        expected_left += [
            k
            for k in keys
            if k.startswith((last, f"{spec['prefix']}.norm."))
            or (not spec["num_reg"] and k.startswith(f"{spec['prefix']}.attn_pool."))
        ]
    assert any(".attn_pool." in k for k in expected_left)
    flags = _run(executor, "coverage", keys, expected_left)
    assert flags.tolist() == [True, True, True, True]


@pytest.mark.timeout(1800)
def test_image_encoder_matches_reference(tiny_checkpoint, reset):
    """The image tokens in the encoder cache match the vision reference.

    Two images fill the 2-image bucket in one encoder run. Each image owns one
    cache block.
    """
    pixels = _pixels(2, seed=7)
    block_ids, buffer = _run(reset, "embed", pixels, ("first", "second"))
    blocks = block_ids[:, 0].tolist()
    assert len(set(blocks)) == 2
    ours = torch.cat([buffer[b] for b in blocks]).float()

    ref = {
        dtype: _reference_image_tokens(tiny_checkpoint, pixels, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (2 * IMAGE_TOKENS, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours],
        name="tiny/image_encoder",
    )
    # No pad block in this run: the scratch block and the free blocks stay zero.
    for other in range(CACHE_BLOCKS):
        if other not in blocks:
            assert torch.all(buffer[other] == 0), f"block {other} was written"


@pytest.mark.timeout(1800)
def test_images_of_one_step_split_into_bucket_runs(tiny_checkpoint, reset):
    """Three images in one call run as two encoder runs (2 + 1 images).

    The bucket holds 2 images, so the second run pads one block, which writes
    the scratch block. Each image's tokens match the reference of that image
    alone, and the free blocks stay zero.
    """
    pixels = _pixels(3, seed=11)
    hashes = ("one", "two", "three")
    block_ids, buffer = _run(reset, "embed", pixels, hashes)
    blocks = block_ids[:, 0].tolist()
    assert len(set(blocks)) == 3
    scratch = CACHE_BLOCKS - 1
    assert scratch not in blocks
    assert torch.any(buffer[scratch] != 0), "the pad block did not write the scratch"
    for other in range(CACHE_BLOCKS - 1):
        if other not in blocks:
            assert torch.all(buffer[other] == 0), f"free block {other} was written"

    ours = torch.cat([buffer[b] for b in blocks]).float()
    ref = {
        dtype: torch.cat(
            [
                _reference_image_tokens(tiny_checkpoint, pixels[i : i + 1], dtype)
                for i in range(3)
            ]
        )
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [ours],
        name="tiny/three_images_one_step",
    )


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(blocks: list[int]) -> torch.Tensor:
    table = torch.full((1, MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _prefill_and_decode(executor, ids: list[int], encoder_slots: torch.Tensor):
    """One padded prefill step and 6 decode steps. Return the logits rows."""
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1  # the bucket pads the prompt with write slot -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    ours = [
        _run(
            executor,
            "step",
            input_ids,
            positions,
            meta,
            torch.tensor([prompt_len - 1]),
            encoder_slots,
        )[0]
    ]
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"

    text_slot = torch.full((1,), CACHE_BLOCKS * CACHE_BLOCK_SIZE, dtype=torch.int32)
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
            torch.tensor([token]),
            torch.tensor([position]),
            meta,
            torch.tensor([0]),
            text_slot,
        )
        ours.append(logits[0])
    return [row.float() for row in ours]


def _reference_logits(checkpoint_dir, ids, pixels=None):
    """The transformers Llama logits, teacher-forced along DECODE_TOKENS."""
    config = _reference.read_config(checkpoint_dir)
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        image_tokens = (
            _reference.image_features(checkpoint_dir, pixels, dtype, VISION)
            if pixels is not None
            else None
        )
        model = _reference.build_text_model(
            checkpoint_dir, dtype, config["text_config"]
        )
        logits = _reference.text_logits(
            model,
            ids,
            len(DECODE_TOKENS) + 1,
            image_embeds=image_tokens,
            image_token_id=IMAGE_TOKEN_ID,
            teacher=DECODE_TOKENS,
        )
        ref[dtype] = [row[0] for row in logits]
    return ref


@pytest.mark.timeout(1800)
def test_image_prefill_and_decode_match_reference(tiny_checkpoint, reset):
    """A prefill with the image merged, then 6 decode steps, match the reference."""
    pixels = _pixels(1, seed=5)
    block_ids, _ = _run(reset, "embed", pixels, ("image",))
    block = int(block_ids[0, 0])
    # The processor puts the image tokens right after BOS.
    ids = [1] + [IMAGE_TOKEN_ID] * IMAGE_TOKENS + TEXT_IDS[1:]
    image_positions = [p for p, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
    assert image_positions == list(range(1, 1 + IMAGE_TOKENS))

    # The cache row of each image token, in order. A text position holds
    # num_slots, which the merge skips.
    encoder_slots = torch.full(
        (BUCKET,), CACHE_BLOCKS * CACHE_BLOCK_SIZE, dtype=torch.int32
    )
    encoder_slots[torch.tensor(image_positions)] = (
        block * CACHE_BLOCK_SIZE + torch.arange(IMAGE_TOKENS)
    ).to(torch.int32)

    ours = _prefill_and_decode(reset, ids, encoder_slots)
    ref = _reference_logits(tiny_checkpoint, ids, pixels)
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/image_prefill_decode"
    )


@pytest.mark.timeout(1800)
def test_text_prefill_and_decode_match_reference(tiny_checkpoint, reset):
    """A text-only prompt runs the plain Llama path and matches the reference."""
    encoder_slots = torch.full(
        (BUCKET,), CACHE_BLOCKS * CACHE_BLOCK_SIZE, dtype=torch.int32
    )
    ours = _prefill_and_decode(reset, TEXT_IDS, encoder_slots)
    ref = _reference_logits(tiny_checkpoint, TEXT_IDS)
    assert_close_three_way(
        ref[torch.float32], ref[torch.bfloat16], ours, name="tiny/text_prefill_decode"
    )
