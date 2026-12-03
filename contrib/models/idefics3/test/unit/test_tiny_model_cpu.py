# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Idefics3 model on 4 CPU ranks (TP 4), without vLLM. CPU only.

The test saves a tiny random checkpoint with the key layout of the real one
(``idefics3_reference.save_tiny_checkpoint``): 2 text layers with 8 Q heads
and 2 KV heads, so that each of the 4 ranks holds 2 Q heads and 1 KV head that
2 ranks share, as each rank of the 8B model does at TP 16; and 2 SigLIP
layers with the tile geometry of the 8B model (676 patches of 14 x 14 pixels
in a 364 x 364 tile, 169 merged tokens). The vision encoder runs at encoder
TP 2 x encoder DP 2 on the same 4 ranks, the layout of the tested setup at a
smaller size. Each rank builds the model on the meta device, runs the
production ``load_weights`` and moves to the CPU, as the model runner does.

The NKI kernels run in the NKI CPU simulator (``NKI_SIMULATOR=1``), which the
``executor`` fixture turns on for the worker processes. So the test runs the
kernel code of the device path, with its FP32 accumulation, and not the torch
fallbacks of the kernels.

The image has 5 tiles (845 image tokens) in one 5408-patch encoder bucket of
8 blocks, so 3 blocks of the bucket are padding, as in the tested setup.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the ranks put
   back together give the checkpoint tensors exactly, for the text decoder
   (with the shared KV heads), the padded vocabulary, the vision layers (with
   the padded MLP) and the connector.
2. ``test_image_encoder_matches_reference``: ``embed_multimodal`` writes the
   image tokens into 2 encoder-cache blocks of 676 rows, the block size that
   vLLM Neuron gives this model, and the rows that the model runner reads
   (``encoder_cache_item_rows``) match the image features of the
   transformers model in FP32 and BF16 (three-way). The free block and the
   unused rows of the last image block stay zero.
3. ``test_image_prefill_matches_reference``: one prefill step of the image
   prompt, padded to the bucket with the write slot -1, with the image tokens
   merged through the encoder slot mapping. The logits at every 32nd prompt
   position, at the last image token and at the last prompt token match the
   reference (three-way), and the padding writes do not reach the last KV
   block.
4. ``test_decode_matches_reference``: after a second, text-only prefill, two
   decode steps at batch 3 (the two sequences and one padding row) match the
   reference logits (three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/idefics3/test/unit -v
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
    name = "contrib_idefics3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("idefics3_reference")

pytestmark = [
    pytest.mark.skipif(
        not envs.VLLM_NEURON_CPU_MODE,
        reason="This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1).",
    ),
]

# The NKI CPU simulator, for the worker processes. The fused RoPE kernel of
# the simulator needs a platform target.
_SIMULATOR_ENV = {
    "NKI_SIMULATOR": "1",
    "NKI_PRECISE_FP": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}

TP = 4
ENCODER_TP = 2
ENCODER_DP = 2
TEXT = _reference.TINY_TEXT_CONFIG
VISION = _reference.TINY_VISION_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]
VOCAB = TEXT["vocab_size"]
IMAGE_TOKEN_ID = _reference.TINY_IMAGE_TOKEN_ID

TILES = _reference.TILES_PER_IMAGE
TOKENS_PER_TILE = _reference.TOKENS_PER_TILE
PATCHES_PER_TILE = _reference.PATCHES_PER_TILE
IMAGE_TOKENS = TILES * TOKENS_PER_TILE
# The bucket of the tested setup: 8 tiles of 676 patches.
ENCODER_BUCKET = 8 * PATCHES_PER_TILE

# Encoder cache blocks of 676 rows, as vLLM Neuron gives this model
# (``test_config.test_engine_cache_block_size``). Blocks 0-1 get the 845 image
# tokens (676 + 169), block 2 stays free, block 3 is the scratch block of the
# padding rows.
CACHE_BLOCK_SIZE = PATCHES_PER_TILE
IMAGE_BLOCKS = -(-IMAGE_TOKENS // CACHE_BLOCK_SIZE)
CACHE_BLOCKS = IMAGE_BLOCKS + 2

KV_BLOCK_SIZE = 32
# Block 0 is the null block of the padding writes. The image prompt uses
# blocks 1-28 and the text prompt blocks 29-32. The last block (63) stays
# unused by the prefill steps, so a padding write that wraps to the last block
# shows up there.
NUM_KV_BLOCKS = 64
MAX_BLOCKS_PER_SEQ = 32
SEQ_A_BLOCKS = list(range(1, 29))
SEQ_B_BLOCKS = list(range(29, 33))
PREFILL_BUCKET = 896
TEXT_BUCKET = 128

# The image prompt: 3 text tokens, the 845 image tokens, 4 text tokens.
IMAGE_PROMPT = [5, 6, 7] + [IMAGE_TOKEN_ID] * IMAGE_TOKENS + [8, 9, 10, 11]
TEXT_PROMPT = [12, 401, 77, 902, 3, 640, 18, 250, 999, 31, 47, 500]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_idefics3"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def image_inputs():
    """Random pixel values of 5 full tiles, in the range of the processor."""
    generator = torch.Generator().manual_seed(7)
    pixel_values = torch.rand(1, TILES, 3, 364, 364, generator=generator) * 2 - 1
    mask = torch.ones(1, TILES, 364, 364, dtype=torch.bool)
    return {"pixel_values": pixel_values, "pixel_attention_mask": mask}


class _Harness(nn.Module):
    """Hold the model, its KV caches and an encoder cache on one rank."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "embed":
            pixel_values, pixel_attention_mask = args
            self.model.embed_multimodal(
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                num_patches=torch.tensor([pixel_values.shape[0]]),
                encoder_cache=self.encoder_cache,
                mm_hashes=["image"],
            )
            block_ids = self.encoder_cache.get_block_ids("image")
            tokens_per_block = self.encoder_cache.get_tokens_per_block("image")
            return (
                torch.tensor(block_ids),
                torch.tensor(tokens_per_block),
                self.encoder_cache.buffer.clone(),
            )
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

    config_module = _local_src.load("config")
    model_module = _local_src.load("model")
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[ENCODER_BUCKET],
        encoder_attention_block_size=PATCHES_PER_TILE,
        tp_size=ENCODER_TP,
        dp_size=ENCODER_DP,
    )
    config = config_module.Idefics3Config.from_configs(
        _reference.read_config(checkpoint_dir), neuron_config, encoder_config
    )
    with torch.device("meta"):
        model = model_module.Idefics3ForConditionalGeneration(config)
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
    """Start the 4 worker processes with the NKI CPU simulator on."""
    with pytest.MonkeyPatch.context() as patch:
        for key, value in _SIMULATOR_ENV.items():
            patch.setenv(key, value)
        yield MPExecutor(
            world_size=TP,
            model_load=partial(_load_tiny_model, tiny_checkpoint),
            device="cpu",
            encoder_tp_size=ENCODER_TP,
            encoder_dp_size=ENCODER_DP,
        )


@pytest.fixture(scope="module")
def embedded(executor, image_inputs):
    """Run ``embed_multimodal`` once.

    Returns the image's block ids, its ``tokens_per_block`` and the cache
    buffer.
    """
    return _run(
        executor,
        "embed",
        image_inputs["pixel_values"][0],
        image_inputs["pixel_attention_mask"][0],
    )


_HF_MODELS = {}


def _hf(checkpoint_dir: str, dtype: torch.dtype):
    """Return the transformers reference model in ``dtype``, once per dtype."""
    if dtype not in _HF_MODELS:
        _HF_MODELS[dtype] = _reference.load_hf_model(checkpoint_dir, dtype)
    return _HF_MODELS[dtype]


def _read_checkpoint(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    tensors = {}
    for path in sorted(pathlib.Path(checkpoint_dir).glob("*.safetensors")):
        tensors.update(load_file(str(path)))
    return tensors


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    tensors = _read_checkpoint(tiny_checkpoint)
    text = "model.text_model"
    vision = "model.vision_model"

    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.embeddings.patch_weight",
        "visual.embeddings.patch_bias",
        "visual.embeddings.position_embedding.weight",
        "visual.post_layernorm.weight",
        "visual.connector.proj_weight",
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
        "self_attn.qkv_weight",
        "self_attn.qkv_bias",
        "self_attn.proj_weight",
        "self_attn.proj_bias",
        "self_attn.norm.weight",
        "mlp.fc1_weight",
        "mlp.fc1_bias",
        "mlp.fc2_weight",
        "mlp.fc2_bias",
        "mlp.norm.weight",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(VISION["num_hidden_layers"]):
        names += [f"visual.layers.{layer}.{leaf}" for leaf in vision_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    def cat(name, dim, ranks=range(TP)):
        return torch.cat([per_rank[r][name] for r in ranks], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    # The vocabulary (1001) pads to 1004 at TP 4. The pad rows are zero.
    embed = tensors[f"{text}.embed_tokens.weight"]
    full = cat("language_model.embed_tokens.weight", 0)
    assert full.shape[0] == 1004
    assert torch.equal(full[:VOCAB], embed)
    assert torch.all(full[VOCAB:] == 0)
    lm_head = cat("lm_head.weight", 0)
    assert torch.equal(lm_head[:VOCAB], tensors["lm_head.weight"])
    assert torch.all(lm_head[VOCAB:] == 0)
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    q_rank = 2 * HEAD_DIM  # 2 Q heads per rank
    kv_rank = HEAD_DIM  # 1 KV head per rank, shared by 2 ranks
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        q = torch.cat([w[:, :q_rank] for w in qkv], dim=1).T
        assert torch.equal(q, tensors[f"{hf}.self_attn.q_proj.weight"])
        for i, leaf in enumerate(("k_proj", "v_proj")):
            start = q_rank + i * kv_rank
            parts = [w[:, start : start + kv_rank].T for w in qkv]
            expected = tensors[f"{hf}.self_attn.{leaf}.weight"]
            for rank, part in enumerate(parts):
                head = rank // 2
                assert torch.equal(
                    part, expected[head * HEAD_DIM : (head + 1) * HEAD_DIM]
                ), f"{leaf} of layer {layer}, rank {rank}"
        assert torch.equal(
            cat(f"{ours}.self_attn.o_proj_weight", 0).T,
            tensors[f"{hf}.self_attn.o_proj.weight"],
        )
        for leaf in ("input_layernorm", "post_attention_layernorm"):
            same_on_each_rank(f"{ours}.{leaf}.weight", tensors[f"{hf}.{leaf}.weight"])
        for leaf in ("gate_proj", "up_proj"):
            assert torch.equal(
                cat(f"{ours}.mlp.{leaf}_weight", 1).T,
                tensors[f"{hf}.mlp.{leaf}.weight"],
            )
        assert torch.equal(
            cat(f"{ours}.mlp.down_proj_weight", 0).T,
            tensors[f"{hf}.mlp.down_proj.weight"],
        )

    # Vision: replicated across the encoder DP ranks, sharded across the
    # encoder TP ranks. Ranks 0 and 1 form one encoder TP group.
    tp_ranks = range(ENCODER_TP)
    for r in range(TP):
        peer = r % ENCODER_TP
        for name in names:
            if name.startswith("visual."):
                assert torch.equal(per_rank[r][name], per_rank[peer][name]), name

    patch = tensors[f"{vision}.embeddings.patch_embedding.weight"]
    flat = patch.reshape(patch.shape[0], -1).T  # [588, hidden], (c, kh, kw) order
    packed = per_rank[0]["visual.embeddings.patch_weight"]
    assert torch.equal(packed[: flat.shape[0]], flat)
    assert torch.all(packed[flat.shape[0] :] == 0)
    same_on_each_rank(
        "visual.embeddings.patch_bias",
        tensors[f"{vision}.embeddings.patch_embedding.bias"],
    )
    same_on_each_rank(
        "visual.embeddings.position_embedding.weight",
        tensors[f"{vision}.embeddings.position_embedding.weight"],
    )
    same_on_each_rank(
        "visual.post_layernorm.weight", tensors[f"{vision}.post_layernorm.weight"]
    )
    same_on_each_rank(
        "visual.connector.proj_weight",
        tensors["model.connector.modality_projection.proj.weight"].T,
    )

    hd = (VISION["num_attention_heads"] // ENCODER_TP) * (
        VISION["hidden_size"] // VISION["num_attention_heads"]
    )
    inter = VISION["intermediate_size"]
    for layer in range(VISION["num_hidden_layers"]):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.encoder.layers.{layer}"
        qkv = [per_rank[r][f"{ours}.self_attn.qkv_weight"] for r in tp_ranks]
        bias = [per_rank[r][f"{ours}.self_attn.qkv_bias"] for r in tp_ranks]
        for i, leaf in enumerate(("q_proj", "k_proj", "v_proj")):
            weight = torch.cat([w[:, i * hd : (i + 1) * hd] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"])
            b = torch.cat([x[i * hd : (i + 1) * hd] for x in bias], dim=0)
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"])
        assert torch.equal(
            cat(f"{ours}.self_attn.proj_weight", 0, tp_ranks).T,
            tensors[f"{hf}.self_attn.out_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        same_on_each_rank(
            f"{ours}.self_attn.norm.weight", tensors[f"{hf}.layer_norm1.weight"]
        )
        same_on_each_rank(
            f"{ours}.mlp.norm.weight", tensors[f"{hf}.layer_norm2.weight"]
        )
        # The intermediate size (344) pads to 2 x 256 at encoder TP 2.
        fc1 = cat(f"{ours}.mlp.fc1_weight", 1, tp_ranks)
        assert torch.equal(fc1[:, :inter].T, tensors[f"{hf}.mlp.fc1.weight"])
        assert torch.all(fc1[:, inter:] == 0)
        fc1_bias = cat(f"{ours}.mlp.fc1_bias", 0, tp_ranks)
        assert torch.equal(fc1_bias[:inter], tensors[f"{hf}.mlp.fc1.bias"])
        assert torch.all(fc1_bias[inter:] == 0)
        fc2 = cat(f"{ours}.mlp.fc2_weight", 0, tp_ranks)
        assert torch.equal(fc2[:inter].T, tensors[f"{hf}.mlp.fc2.weight"])
        assert torch.all(fc2[inter:] == 0)
        same_on_each_rank(f"{ours}.mlp.fc2_bias", tensors[f"{hf}.mlp.fc2.bias"])


def _image_rows(block_ids: torch.Tensor, tokens_per_block: torch.Tensor):
    """Return the cache rows of the image tokens, as the model runner reads them."""
    from vllm_neuron.vllm.worker.neuron_model_runner import encoder_cache_item_rows

    return encoder_cache_item_rows(
        block_ids.tolist(), tokens_per_block.tolist(), CACHE_BLOCK_SIZE
    )


def _reference_image_features(checkpoint_dir, image_inputs, dtype):
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        out = model.get_image_features(
            pixel_values=image_inputs["pixel_values"].to(dtype),
            pixel_attention_mask=image_inputs["pixel_attention_mask"],
        )
    return out.pooler_output.reshape(-1, HIDDEN).float()


@pytest.mark.timeout(1800)
def test_image_encoder_matches_reference(tiny_checkpoint, image_inputs, embedded):
    """The image tokens in the encoder cache match the reference image features."""
    block_ids, tokens_per_block, buffer = embedded
    assert len(block_ids) == IMAGE_BLOCKS == 2
    assert tokens_per_block.tolist() == [
        CACHE_BLOCK_SIZE,
        IMAGE_TOKENS - CACHE_BLOCK_SIZE,
    ]
    free = sorted(set(range(CACHE_BLOCKS - 1)) - set(block_ids.tolist()))
    assert len(free) == 1

    ref = {
        dtype: _reference_image_features(tiny_checkpoint, image_inputs, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (IMAGE_TOKENS, HIDDEN)
    rows = _image_rows(block_ids, tokens_per_block)
    got = buffer.reshape(-1, HIDDEN)[rows].float()
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [got],
        name="tiny/image_encoder",
    )
    assert torch.all(buffer[free[0]] == 0)
    assert torch.all(buffer[block_ids[-1], int(tokens_per_block[-1]) :] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _attn_metadata(block_table, slot_mapping, max_query_len):
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": KV_BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(entry) for i in range(NUM_LAYERS)}


def _prefill_inputs(ids, blocks, bucket, image_rows=None):
    """Return the inputs of one prefill step, padded to ``bucket``."""
    prompt_len = len(ids)
    assert prompt_len < bucket
    positions = torch.arange(bucket)
    slots = _slots(blocks, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(bucket, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # A text position holds num_slots, which the merge skips. The image
    # tokens read ``image_rows``, the cache rows of the image in order.
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((bucket,), num_slots, dtype=torch.int32)
    if image_rows is not None:
        image_positions = [p for p, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
        assert len(image_positions) == len(image_rows)
        encoder_slots[torch.tensor(image_positions)] = image_rows.to(torch.int32)
    meta = _attn_metadata(_block_table(blocks), slots, bucket)
    return input_ids, positions, meta, encoder_slots


def _reference_logits(checkpoint_dir, ids, image_inputs, dtype):
    """Return the reference logits of every position of ``ids``."""
    model = _hf(checkpoint_dir, dtype)
    kwargs = {}
    if image_inputs is not None:
        kwargs = {
            "pixel_values": image_inputs["pixel_values"].to(dtype),
            "pixel_attention_mask": image_inputs["pixel_attention_mask"],
        }
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), **kwargs).logits[0].float()


@pytest.fixture(scope="module")
def image_prefill(executor, embedded):
    """Run the prefill step of the image prompt once."""
    block_ids, tokens_per_block, _ = embedded
    ids = IMAGE_PROMPT
    image_rows = [p for p, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
    sample_rows = sorted(set(range(0, len(ids), 32)) | {image_rows[-1], len(ids) - 1})
    input_ids, positions, meta, encoder_slots = _prefill_inputs(
        ids, SEQ_A_BLOCKS, PREFILL_BUCKET, _image_rows(block_ids, tokens_per_block)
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
    return sample_rows, logits, last_block


@pytest.mark.timeout(1800)
def test_image_prefill_matches_reference(tiny_checkpoint, image_inputs, image_prefill):
    """One image prefill step gives the reference logits; padding writes go nowhere."""
    rows, logits, last_block = image_prefill
    assert logits.shape == (len(rows), VOCAB)
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        out = _reference_logits(tiny_checkpoint, IMAGE_PROMPT, image_inputs, dtype)
        ref[dtype] = [out[r] for r in rows]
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
    ids_a = IMAGE_PROMPT
    ids_b = TEXT_PROMPT
    _, prefill_logits, _ = image_prefill
    input_ids, positions, meta, encoder_slots = _prefill_inputs(
        ids_b, SEQ_B_BLOCKS, TEXT_BUCKET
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
    assert logits_b.shape == (1, VOCAB)

    # The decode steps feed the FP32 reference greedy tokens of both
    # sequences, so the reference and the model see the same history.
    ref32_a = _reference_logits(tiny_checkpoint, ids_a, image_inputs, torch.float32)
    ref32_b = _reference_logits(tiny_checkpoint, ids_b, None, torch.float32)
    history = {"a": [int(ref32_a[-1].argmax())], "b": [int(ref32_b[-1].argmax())]}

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
        meta = _attn_metadata(table, slots, 1)
        num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
        encoder_slots = torch.full((3,), num_slots, dtype=torch.int32)
        logits = _run(
            executor, "step", tokens, positions, meta, torch.arange(3), encoder_slots
        )
        got_steps += [logits[0].float(), logits[1].float()]

        for dtype in (torch.float32, torch.bfloat16):
            row_a = _reference_logits(
                tiny_checkpoint, ids_a + history["a"], image_inputs, dtype
            )[-1]
            row_b = _reference_logits(
                tiny_checkpoint, ids_b + history["b"], None, dtype
            )[-1]
            ref_steps[dtype] += [row_a, row_b]
            if dtype == torch.float32:
                next_a, next_b = int(row_a.argmax()), int(row_b.argmax())
        history["a"].append(next_a)
        history["b"].append(next_b)

    assert prefill_logits.shape[-1] == VOCAB
    assert_close_three_way(
        ref_steps[torch.float32],
        ref_steps[torch.bfloat16],
        got_steps,
        name="tiny/decode",
    )
