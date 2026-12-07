# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny LightOnOCR model on 2 CPU ranks (TP 2), without vLLM. CPU only.

The test saves a tiny random checkpoint with the LightOnOCR key layout
(``lightonocr_reference.save_tiny_checkpoint``). Each rank builds the model
through the factory on the meta device, runs the production ``load_weights``
and moves to the CPU, as the model runner does. The kernels run their torch
paths.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly, for the text
   decoder, the tied lm_head, the vision tower and the projector.
2. ``test_image_encoder_matches_hf``: ``embed_multimodal`` writes the merged
   image tokens into one block of an encoder cache, and they match the HF
   vision tower and projector (FP32 and BF16, three-way). The rest of the
   block, the scratch block and the free block stay zero.
3. ``test_image_prefill_matches_hf``: one prefill step of the OCR prompt,
   padded to a 320-token bucket with the write slot -1, with the image
   embeddings merged through the encoder slot mapping. The logits at the last
   image token and at the last prompt token match HF (three-way), and the
   padding writes do not reach the last KV block.
4. ``test_decode_mlp_matches_hf``: the decode MLP of layer 0 with the fused
   residual add matches HF's post-attention RMSNorm and MLP (three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/lightonocr/test/unit -v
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
    name = "contrib_lightonocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("lightonocr_reference")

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

# The test image: the page resized to 392 x 504 pixels (multiples of 28), so
# 28 x 36 = 1008 patches fit one 1024-row encoder block, and 252 image tokens.
IMAGE_SIZE = (392, 504)
VISION_BLOCK = 1024
# The model runner sizes the cache block from the encoder attention block (see
# src/README.md), so a block holds VISION_BLOCK rows. Block 0 gets the image,
# block 1 stays free and block 2 is the scratch block.
CACHE_BLOCKS = 3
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
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_lightonocr"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def ocr_inputs(tiny_checkpoint):
    """The test image, its HF pixel values and the OCR prompt ids."""
    processor = _reference.load_processor(tiny_checkpoint)
    image = _reference.make_page_image().resize(IMAGE_SIZE)
    pixel_values, sizes = _reference.preprocess_image(processor, image)
    ids = _reference.image_prompt_ids(processor, image, "Read the text.")
    return pixel_values, sizes, ids


class _Harness(nn.Module):
    """Hold the model, its KV caches and an encoder cache on one rank."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "embed":
            (pixel_values,) = args
            self.model.embed_multimodal(
                pixel_values=[pixel_values],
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
        if kind == "mlp_decode":
            hidden_states, residual = args
            return self.model.language_model.layers[0].mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        raise ValueError(f"Unknown kind {kind!r}")


def _load_tiny_model(checkpoint_dir: str) -> nn.Module:
    """Build the model with the production sequence and bind zeroed caches."""
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
    from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

    Factory = _local_src.load().LightOnOCRForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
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
    pixel_values, _, _ = ocr_inputs
    return _run(executor, "embed", pixel_values[0])


def _hf_models():
    """Return the HF tiny model in FP32 and in BF16, loaded once per module."""
    cache = {}

    def get(checkpoint_dir, dtype):
        if dtype not in cache:
            cache[dtype] = _reference.load_hf_model(checkpoint_dir, dtype)
        return cache[dtype]

    return get


_hf = _hf_models()


@pytest.mark.timeout(1800)
def test_weight_shards_reconstruct_checkpoint(tiny_checkpoint, executor):
    """The rank shards put together give the checkpoint tensors exactly."""
    prefix, vision, projector = (
        _reference.HF_TEXT_PREFIX,
        _reference.HF_VISION_PREFIX,
        _reference.HF_PROJECTOR_PREFIX,
    )
    keys = sorted(_reference.safetensors_keys(tiny_checkpoint))
    tensors = _reference.read_tensors(tiny_checkpoint, keys, torch.bfloat16)

    text_layer = [
        "self_attn.qkv_proj_weight",
        "self_attn.o_proj_weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.input_layernorm.weight",
        "mlp.post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    ]
    vision_layer = [
        "attention.qkv_weight",
        "attention.o_proj_weight",
        "attention_norm.weight",
        "ffn_norm.weight",
        "feed_forward.gate_proj_weight",
        "feed_forward.up_proj_weight",
        "feed_forward.down_proj_weight",
    ]
    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "visual.patch_weight",
        "visual.ln_pre.weight",
        "visual.projector.norm.weight",
        "visual.projector.merging_weight",
        "visual.projector.linear_1_weight",
        "visual.projector.linear_2_weight",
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

    embed = tensors[f"{prefix}.embed_tokens.weight"]
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0)[: len(embed)], embed
    )
    # The tied lm_head reads the embedding, as HF does.
    assert torch.equal(cat("lm_head.weight", 1).T, embed)
    same_on_each_rank("language_model.norm.weight", tensors[f"{prefix}.norm.weight"])

    q, kv = 8 * 128, 4 * 128  # per rank at TP 2
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{prefix}.layers.{layer}"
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

    patch = tensors[f"{vision}.patch_conv.weight"]
    same_on_each_rank("visual.patch_weight", patch.reshape(patch.shape[0], -1).T)
    same_on_each_rank("visual.ln_pre.weight", tensors[f"{vision}.ln_pre.weight"])
    same_on_each_rank(
        "visual.projector.norm.weight", tensors[f"{projector}.norm.weight"]
    )
    for ours, hf in (
        ("merging_weight", "patch_merger.merging_layer.weight"),
        ("linear_1_weight", "linear_1.weight"),
        ("linear_2_weight", "linear_2.weight"),
    ):
        same_on_each_rank(f"visual.projector.{ours}", tensors[f"{projector}.{hf}"].T)

    hd = 8 * 64  # vision heads per rank at TP 2
    for layer in range(NUM_VISION_LAYERS):
        ours = f"visual.layers.{layer}"
        hf = f"{vision}.transformer.layers.{layer}"
        qkv = [shards[f"{ours}.attention.qkv_weight"] for shards in per_rank]
        for i, leaf in enumerate(("q_proj", "k_proj", "v_proj")):
            weight = torch.cat([w[:, i * hd : (i + 1) * hd] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.attention.{leaf}.weight"]), (
                f"vision {leaf} of layer {layer}"
            )
        assert torch.equal(
            cat(f"{ours}.attention.o_proj_weight", 0).T,
            tensors[f"{hf}.attention.o_proj.weight"],
        )
        for norm in ("attention_norm", "ffn_norm"):
            same_on_each_rank(f"{ours}.{norm}.weight", tensors[f"{hf}.{norm}.weight"])
        for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            assert torch.equal(
                cat(f"{ours}.feed_forward.{proj}_weight", dim).T,
                tensors[f"{hf}.feed_forward.{proj}.weight"],
            ), f"vision {proj} of layer {layer}"


def _hf_image_features(checkpoint_dir, pixel_values, sizes, dtype):
    """Run the HF vision tower and projector. Return ``[num_merged, hidden]``."""
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        feats = model.model.vision_encoder(
            pixel_values.to(dtype), image_sizes=sizes, return_dict=True
        ).last_hidden_state
        merged = model.model.vision_projection(feats.squeeze(0), sizes)
    return merged.float()


@pytest.mark.timeout(1800)
def test_image_encoder_matches_hf(tiny_checkpoint, ocr_inputs, embedded):
    """The merged image tokens in the encoder cache match the HF projector output."""
    pixel_values, sizes, _ = ocr_inputs
    block_ids, buffer = embedded
    num_merged = (IMAGE_SIZE[0] // 28) * (IMAGE_SIZE[1] // 28)
    assert block_ids.tolist() == [0]

    ref = {
        dtype: _hf_image_features(tiny_checkpoint, pixel_values, sizes, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (num_merged, HIDDEN)
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [buffer[0, :num_merged].float()],
        name="tiny/image_encoder",
        bc_threshold=0.98,
    )
    # The pad rows of the encoder block write zeros. Block 1 is free and the
    # scratch block takes no rows at encoder DP 1.
    assert torch.all(buffer[0, num_merged:] == 0)
    assert torch.all(buffer[1:] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


@pytest.mark.timeout(1800)
def test_image_prefill_matches_hf(tiny_checkpoint, ocr_inputs, executor, embedded):
    """One OCR prefill step gives the HF logits, and padding writes go nowhere."""
    pixel_values, sizes, ids = ocr_inputs
    block_ids, _ = embedded
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    image_positions = [p for p, t in enumerate(ids) if t == _reference.IMAGE_TOKEN_ID]
    rows = [image_positions[-1], prompt_len - 1]

    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = _hf(tiny_checkpoint, dtype)
        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor([ids]),
                pixel_values=pixel_values.to(dtype),
                image_sizes=sizes,
            ).logits[0]
        ref[dtype] = [logits[r].float() for r in rows]

    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # One cache row per image token, in order, at the start of the image's
    # cache block. A text position holds num_slots, which the merge skips.
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    encoder_slots[torch.tensor(image_positions)] = (
        int(block_ids[0]) * CACHE_BLOCK_SIZE + torch.arange(len(image_positions))
    ).to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    logits = _run(
        executor, "step", input_ids, positions, meta, torch.tensor(rows), encoder_slots
    )
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in logits],
        name="tiny/image_prefill",
    )
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"


@pytest.mark.timeout(1800)
def test_decode_mlp_matches_hf(tiny_checkpoint, executor):
    """The decode MLP with the fused residual add matches HF (three-way)."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm

    torch.manual_seed(0)
    batch = 4
    attn_out = torch.randn(batch, HIDDEN, dtype=torch.bfloat16)
    residual = torch.randn(batch, HIDDEN, dtype=torch.bfloat16)

    prefix = f"{_reference.HF_TEXT_PREFIX}.layers.0"
    leaves = ("gate_proj", "up_proj", "down_proj")
    names = [f"{prefix}.mlp.{leaf}.weight" for leaf in leaves]
    norm_name = f"{prefix}.post_attention_layernorm.weight"
    text_config = _reference.hf_config(tiny_checkpoint).text_config
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        tensors = _reference.read_tensors(tiny_checkpoint, names + [norm_name], dtype)
        mlp = Qwen3MLP(text_config).to(dtype).eval()
        mlp.load_state_dict(
            {f"{leaf}.weight": tensors[n] for leaf, n in zip(leaves, names)}
        )
        norm = Qwen3RMSNorm(HIDDEN, eps=text_config.rms_norm_eps).to(dtype).eval()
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
