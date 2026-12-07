# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tiny Audio Flamingo 3 model on 2 CPU ranks (TP 2, encoder TP 2). CPU only.

The test saves a tiny random checkpoint with the Audio Flamingo 3 key layout
and the head geometry of the real one (``audioflamingo3_reference
.save_tiny_checkpoint``). Each rank builds the model through the factory on
the meta device, runs the production ``load_weights`` and moves to the CPU, as
the model runner does. The kernels run their torch paths.

1. ``test_weight_shards_reconstruct_checkpoint``: the shards of the 2 ranks
   put back together give the checkpoint tensors exactly, for the text
   decoder, the lm_head, the audio encoder and the projector.
2. ``test_audio_encoder_matches_hf``: ``embed_multimodal`` writes the 100
   audio embeddings of the test clip into one block of an encoder cache, and
   they match the HF audio tower and projector (FP32 and BF16, three-way). The
   rest of the block and the free block stay zero.
3. ``test_audio_prefill_and_decode_match_hf``: one prefill step of the audio
   prompt, padded to a 128-token bucket with the write slot -1, with the audio
   embeddings merged through the encoder slot mapping, then one decode step.
   The logits at the last audio token, at the last prompt token and at the
   decode token match HF (three-way), and the padding writes do not reach the
   last KV block.
4. ``test_decode_mlp_matches_hf``: the decode MLP of layer 0 (3 intermediate
   slices on each rank) with the fused residual add matches HF's
   post-attention RMSNorm and MLP (three-way).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/audioflamingo3/test/unit -v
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
    name = "contrib_audioflamingo3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("audioflamingo3_reference")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    """Fail, not skip, outside CPU mode: a skip would hide a wrong setup."""
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail(
            "This test runs the CPU paths of the kernels (VLLM_NEURON_CPU_MODE=1). Set it and run again."
        )


TP = 2
TEXT = _reference.TINY_TEXT_CONFIG
AUDIO = _reference.TINY_AUDIO_CONFIG
NUM_LAYERS = TEXT["num_hidden_layers"]
NUM_AUDIO_LAYERS = AUDIO["num_hidden_layers"]
HIDDEN = TEXT["hidden_size"]
HEAD_DIM = TEXT["head_dim"]

# One encoder block of 1536 tokens holds one 30-second window. The model
# runner sizes a cache block from the encoder attention block (src/README.md),
# so a cache block holds 1536 rows. Block 0 gets the clip, block 1 stays free
# and block 2 is the scratch block.
AUDIO_BLOCK = 1536
CACHE_BLOCKS = 3
CACHE_BLOCK_SIZE = AUDIO_BLOCK
INSTRUCTION = "Describe this audio."

KV_BLOCK_SIZE = 32
# Block 0 is the null block of padding writes. The prompt uses blocks 1-5.
# The last block (7) stays unused, so a padding write that wraps to the last
# block shows up there.
NUM_KV_BLOCKS = 8
MAX_BLOCKS_PER_SEQ = 8
SEQ_BLOCKS = [1, 2, 3, 4, 5]
BUCKET = 128


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_audioflamingo3"))
    return _reference.save_tiny_checkpoint(path)


@pytest.fixture(scope="module")
def audio_inputs(tiny_checkpoint):
    """The HF inputs of the audio prompt: ids, mel windows and mask."""
    processor = _reference.load_processor(tiny_checkpoint)
    return _reference.audio_prompt(processor, _reference.make_audio_clip(), INSTRUCTION)


class _Harness(nn.Module):
    """Hold the model, its KV caches and an encoder cache on one rank."""

    def __init__(self, model: nn.Module, caches: dict, encoder_cache):
        super().__init__()
        self.model = model
        self.caches = caches
        self.encoder_cache = encoder_cache

    def forward(self, kind, *args):
        if kind == "embed":
            features, mask = args
            self.model.embed_multimodal(
                input_features=features,
                feature_attention_mask=mask,
                chunk_counts=torch.tensor([features.shape[0]]),
                encoder_cache=self.encoder_cache,
                mm_hashes=["clip"],
            )
            block_ids = self.encoder_cache.get_block_ids("clip")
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
        if kind == "decode":
            input_ids, positions, metadata, sampling_positions = args
            return self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=metadata,
                sampling_positions=sampling_positions,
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

    Factory = _local_src.load().AudioFlamingo3ForConditionalGeneration
    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    neuron_config = NeuronConfig()
    # Return the full-vocabulary logits instead of sampled tokens.
    neuron_config.on_device_sampling_config = None
    # The form that the platform gives "encoder_graph_shapes": [[1536, 1]].
    encoder_config = EncoderNeuronConfig(
        num_encoder_input_buckets=[1],
        encoder_attention_block_size=AUDIO_BLOCK,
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
def embedded(executor, audio_inputs):
    """Run ``embed_multimodal`` once. Return the block ids and the cache buffer."""
    return _run(
        executor,
        "embed",
        audio_inputs["input_features"],
        audio_inputs["input_features_mask"],
    )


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
    text, audio, projector = (
        _reference.HF_TEXT_PREFIX,
        _reference.HF_AUDIO_PREFIX,
        _reference.HF_PROJECTOR_PREFIX,
    )
    model_module = _local_src.load("model")
    slices = model_module.mlp_intermediate_slices(TEXT["intermediate_size"] // TP)
    assert slices == [(0, 3200), (3200, 6400), (6400, 9472)]
    audio_slices = model_module.mlp_intermediate_slices(
        AUDIO["intermediate_size"] // TP
    )
    assert audio_slices == [(0, 2560)]

    names = [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "lm_head.weight",
        "audio_tower.conv1_weight",
        "audio_tower.conv1_bias",
        "audio_tower.conv2_weight",
        "audio_tower.conv2_bias",
        "audio_tower.embed_positions",
        "audio_tower.layer_norm.weight",
        "audio_tower.layer_norm.bias",
        "audio_tower.projector.linear_1_weight",
        "audio_tower.projector.linear_1_bias",
        "audio_tower.projector.linear_2_weight",
        "audio_tower.projector.linear_2_bias",
    ]
    text_leaves = [
        "self_attn.qkv_proj_weight",
        "self_attn.qkv_proj_bias",
        "self_attn.o_proj_weight",
        "self_attn.input_layernorm.weight",
        "mlp.post_attention_layernorm.weight",
    ]
    for s in range(len(slices)):
        text_leaves += [
            f"mlp.gate_proj_weights.{s}",
            f"mlp.up_proj_weights.{s}",
            f"mlp.down_proj_weights.{s}",
        ]
    audio_leaves = [
        "self_attn.qkv_weight",
        "self_attn.qkv_bias",
        "self_attn.proj_weight",
        "self_attn.proj_bias",
        "self_attn.norm.weight",
        "self_attn.norm.bias",
        "mlp.norm.weight",
        "mlp.norm.bias",
        "mlp.up_proj_weights.0",
        "mlp.up_proj_biases.0",
        "mlp.down_proj_weights.0",
        "mlp.down_proj_bias",
    ]
    for layer in range(NUM_LAYERS):
        names += [f"language_model.layers.{layer}.{leaf}" for leaf in text_leaves]
    for layer in range(NUM_AUDIO_LAYERS):
        names += [f"audio_tower.layers.{layer}.{leaf}" for leaf in audio_leaves]
    executor.dispatch("params", names)
    per_rank = [dict(zip(names, out)) for out in executor.collect(timeout=900)]

    tensors = _reference.read_tensors(
        tiny_checkpoint,
        sorted(_reference_keys(tiny_checkpoint)),
        torch.bfloat16,
    )

    def cat(name, dim):
        return torch.cat([shards[name] for shards in per_rank], dim=dim)

    def same_on_each_rank(name, expected):
        for shards in per_rank:
            assert torch.equal(shards[name], expected), name

    embed = tensors[f"{text}.embed_tokens.weight"]
    assert torch.equal(
        cat("language_model.embed_tokens.weight", 0)[: len(embed)], embed
    )
    assert torch.equal(cat("lm_head.weight", 1).T, tensors[_reference.HF_LM_HEAD_KEY])
    same_on_each_rank("language_model.norm.weight", tensors[f"{text}.norm.weight"])

    q = TEXT["num_attention_heads"] // TP * HEAD_DIM  # 14 heads per rank
    kv = TEXT["num_key_value_heads"] // TP * HEAD_DIM  # 2 KV heads per rank
    for layer in range(NUM_LAYERS):
        ours = f"language_model.layers.{layer}"
        hf = f"{text}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_proj_weight"] for shards in per_rank]
        bias = [shards[f"{ours}.self_attn.qkv_proj_bias"] for shards in per_rank]
        for leaf, start, size in (
            ("q_proj", 0, q),
            ("k_proj", q, kv),
            ("v_proj", q + kv, kv),
        ):
            weight = torch.cat([w[:, start : start + size] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"{leaf} of layer {layer}"
            )
            b = torch.cat([x[start : start + size] for x in bias])
            assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"]), (
                f"{leaf} bias of layer {layer}"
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
            per_rank_full = [
                torch.cat(
                    [shards[f"{ours}.mlp.{proj}_weights.{s}"] for s in range(3)],
                    dim=dim,
                )
                for shards in per_rank
            ]
            assert torch.equal(
                torch.cat(per_rank_full, dim=dim).T,
                tensors[f"{hf}.mlp.{proj}.weight"],
            ), f"{proj} of layer {layer}"

    for i in (1, 2):
        conv = tensors[f"{audio}.conv{i}.weight"]  # [out, in, 3]
        same_on_each_rank(
            f"audio_tower.conv{i}_weight",
            conv.permute(2, 1, 0).reshape(-1, conv.shape[0]),
        )
        same_on_each_rank(f"audio_tower.conv{i}_bias", tensors[f"{audio}.conv{i}.bias"])
    same_on_each_rank(
        "audio_tower.embed_positions", tensors[f"{audio}.embed_positions.weight"]
    )
    for leaf in ("weight", "bias"):
        same_on_each_rank(
            f"audio_tower.layer_norm.{leaf}", tensors[f"{audio}.layer_norm.{leaf}"]
        )
    assert torch.equal(
        cat("audio_tower.projector.linear_1_weight", 1).T,
        tensors[f"{projector}.linear_1.weight"],
    )
    assert torch.equal(
        cat("audio_tower.projector.linear_1_bias", 0),
        tensors[f"{projector}.linear_1.bias"],
    )
    assert torch.equal(
        cat("audio_tower.projector.linear_2_weight", 0).T,
        tensors[f"{projector}.linear_2.weight"],
    )
    same_on_each_rank(
        "audio_tower.projector.linear_2_bias", tensors[f"{projector}.linear_2.bias"]
    )

    hd = AUDIO["num_attention_heads"] // TP * (AUDIO["hidden_size"] // 4)
    for layer in range(NUM_AUDIO_LAYERS):
        ours = f"audio_tower.layers.{layer}"
        hf = f"{audio}.layers.{layer}"
        qkv = [shards[f"{ours}.self_attn.qkv_weight"] for shards in per_rank]
        bias = [shards[f"{ours}.self_attn.qkv_bias"] for shards in per_rank]
        for i, leaf in enumerate(("q_proj", "k_proj", "v_proj")):
            weight = torch.cat([w[:, i * hd : (i + 1) * hd] for w in qkv], dim=1).T
            assert torch.equal(weight, tensors[f"{hf}.self_attn.{leaf}.weight"]), (
                f"audio {leaf} of layer {layer}"
            )
            b = torch.cat([x[i * hd : (i + 1) * hd] for x in bias])
            if leaf == "k_proj":
                # The checkpoint has no k_proj bias. The loader puts zeros.
                assert torch.equal(b, torch.zeros_like(b))
            else:
                assert torch.equal(b, tensors[f"{hf}.self_attn.{leaf}.bias"])
        assert torch.equal(
            cat(f"{ours}.self_attn.proj_weight", 0).T,
            tensors[f"{hf}.self_attn.out_proj.weight"],
        )
        same_on_each_rank(
            f"{ours}.self_attn.proj_bias", tensors[f"{hf}.self_attn.out_proj.bias"]
        )
        for ours_norm, hf_norm in (
            ("self_attn.norm", "self_attn_layer_norm"),
            ("mlp.norm", "final_layer_norm"),
        ):
            for leaf in ("weight", "bias"):
                same_on_each_rank(
                    f"{ours}.{ours_norm}.{leaf}", tensors[f"{hf}.{hf_norm}.{leaf}"]
                )
        assert torch.equal(
            cat(f"{ours}.mlp.up_proj_weights.0", 1).T, tensors[f"{hf}.fc1.weight"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.up_proj_biases.0", 0), tensors[f"{hf}.fc1.bias"]
        )
        assert torch.equal(
            cat(f"{ours}.mlp.down_proj_weights.0", 0).T, tensors[f"{hf}.fc2.weight"]
        )
        same_on_each_rank(f"{ours}.mlp.down_proj_bias", tensors[f"{hf}.fc2.bias"])


def _reference_keys(checkpoint_dir: str) -> set[str]:
    from safetensors import safe_open

    path = pathlib.Path(checkpoint_dir) / "model.safetensors"
    with safe_open(str(path), framework="pt") as f:
        return set(f.keys())


def _hf_audio_features(checkpoint_dir, audio_inputs, dtype):
    """Run the HF audio tower and projector. Return ``[num_embeds, hidden]``."""
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        out = model.get_audio_features(
            audio_inputs["input_features"].to(dtype),
            audio_inputs["input_features_mask"],
            return_dict=True,
        )
    return out.pooler_output.float()


@pytest.mark.timeout(1800)
def test_audio_encoder_matches_hf(tiny_checkpoint, audio_inputs, embedded):
    """The audio embeddings in the encoder cache match the HF projector output."""
    block_ids, buffer = embedded
    num_embeds = _reference.CLIP_AUDIO_TOKENS
    assert block_ids.tolist() == [0]
    assert audio_inputs["ids"].count(_reference.AUDIO_TOKEN_ID) == num_embeds

    ref = {
        dtype: _hf_audio_features(tiny_checkpoint, audio_inputs, dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert ref[torch.float32].shape == (num_embeds, HIDDEN)
    # The encoder rounds to BF16 after each op of the im2col conv stem and of
    # the exact GELU, which HF runs as one fused conv and one GELU each. The
    # measured error of the stem is 1.2x the HF BF16 error, and the projector
    # output is 1.35x (L-inf ratio 1.42, L2 ratio 1.35, BC 0.978). The L-inf
    # and L2 guards stay at their defaults (5x and 3x).
    assert_close_three_way(
        [ref[torch.float32]],
        [ref[torch.bfloat16]],
        [buffer[0, :num_embeds].float()],
        name="tiny/audio_encoder",
        bc_threshold=0.95,
    )
    # The rest of the clip's block and the free block stay zero. The pad rows
    # of the window go to the scratch block (2).
    assert torch.all(buffer[0, num_embeds:] == 0)
    assert torch.all(buffer[1] == 0)


def _slots(blocks: list[int], positions: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(blocks, dtype=torch.long)
    return table[positions // KV_BLOCK_SIZE] * KV_BLOCK_SIZE + positions % KV_BLOCK_SIZE


def _block_table(*rows: list[int]) -> torch.Tensor:
    table = torch.full((len(rows), MAX_BLOCKS_PER_SEQ), -1, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        table[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return table


def _hf_logits(checkpoint_dir, audio_inputs, ids, dtype):
    model = _hf(checkpoint_dir, dtype)
    with torch.no_grad():
        return model(
            input_ids=torch.tensor([ids]),
            input_features=audio_inputs["input_features"].to(dtype),
            input_features_mask=audio_inputs["input_features_mask"],
        ).logits[0]


@pytest.mark.timeout(1800)
def test_audio_prefill_and_decode_match_hf(
    tiny_checkpoint, audio_inputs, executor, embedded
):
    """An audio prefill step and one decode step give the HF logits."""
    ids = audio_inputs["ids"]
    block_ids, _ = embedded
    prompt_len = len(ids)
    assert prompt_len < BUCKET
    audio_positions = [p for p, t in enumerate(ids) if t == _reference.AUDIO_TOKEN_ID]
    rows = [audio_positions[-1], prompt_len - 1]

    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        logits = _hf_logits(tiny_checkpoint, audio_inputs, ids, dtype)
        ref[dtype] = [logits[r].float() for r in rows]
    # The decode token is the FP32 greedy token. Both references are
    # teacher-forced along it.
    next_token = int(ref[torch.float32][1].argmax())
    for dtype in (torch.float32, torch.bfloat16):
        logits = _hf_logits(tiny_checkpoint, audio_inputs, ids + [next_token], dtype)
        ref[dtype].append(logits[prompt_len].float())

    positions = torch.arange(BUCKET)
    slots = _slots(SEQ_BLOCKS, positions)
    slots[prompt_len:] = -1
    input_ids = torch.zeros(BUCKET, dtype=torch.long)
    input_ids[:prompt_len] = torch.tensor(ids)
    # One cache row per audio embedding, in order, at the start of the clip's
    # cache block. A text position holds num_slots, which the merge skips.
    num_slots = CACHE_BLOCKS * CACHE_BLOCK_SIZE
    encoder_slots = torch.full((BUCKET,), num_slots, dtype=torch.int32)
    encoder_slots[torch.tensor(audio_positions)] = (
        int(block_ids[0]) * CACHE_BLOCK_SIZE + torch.arange(len(audio_positions))
    ).to(torch.int32)
    meta = _reference.attn_metadata(
        NUM_LAYERS, _block_table(SEQ_BLOCKS), slots, KV_BLOCK_SIZE, BUCKET
    )
    prefill = _run(
        executor, "step", input_ids, positions, meta, torch.tensor(rows), encoder_slots
    )

    decode_pos = torch.tensor([prompt_len])
    decode_meta = _reference.attn_metadata(
        NUM_LAYERS,
        _block_table(SEQ_BLOCKS),
        _slots(SEQ_BLOCKS, decode_pos),
        KV_BLOCK_SIZE,
        1,
    )
    decode = _run(
        executor,
        "decode",
        torch.tensor([next_token]),
        decode_pos,
        decode_meta,
        torch.tensor([0]),
    )
    # Each rank sums its 3 MLP slices in BF16 before the TP reduce, and the
    # audio embeddings carry the encoder error (test_audio_encoder_matches_hf).
    # Measured: sigma-ratio 1.34, BC 0.980, L-inf ratio 1.53, L2 ratio 1.45.
    # The L-inf and L2 guards stay at their defaults (5x and 3x).
    assert_close_three_way(
        ref[torch.float32],
        ref[torch.bfloat16],
        [row.float() for row in prefill] + [decode[0].float()],
        name="tiny/audio_prefill_decode",
        bc_threshold=0.95,
    )
    last_block = _run(executor, "last_block_abs_max")
    assert torch.all(last_block == 0), "A padding write reached the last KV block"


@pytest.mark.timeout(1800)
def test_decode_mlp_matches_hf(tiny_checkpoint, executor):
    """The decode MLP with the fused residual add matches HF (three-way)."""
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2RMSNorm

    torch.manual_seed(0)
    batch = 4
    attn_out = torch.randn(batch, HIDDEN, dtype=torch.bfloat16)
    residual = torch.randn(batch, HIDDEN, dtype=torch.bfloat16)

    prefix = f"{_reference.HF_TEXT_PREFIX}.layers.0"
    leaves = ("gate_proj", "up_proj", "down_proj")
    names = [f"{prefix}.mlp.{leaf}.weight" for leaf in leaves]
    norm_name = f"{prefix}.post_attention_layernorm.weight"
    text_config = Qwen2Config(**{k: v for k, v in TEXT.items() if k != "model_type"})
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        tensors = _reference.read_tensors(tiny_checkpoint, names + [norm_name], dtype)
        mlp = Qwen2MLP(text_config).to(dtype).eval()
        mlp.load_state_dict(
            {f"{leaf}.weight": tensors[n] for leaf, n in zip(leaves, names)}
        )
        norm = Qwen2RMSNorm(HIDDEN, eps=text_config.rms_norm_eps).to(dtype).eval()
        norm.load_state_dict({"weight": tensors[norm_name]})
        with torch.no_grad():
            summed = attn_out.to(dtype) + residual.to(dtype)
            ref[dtype] = (mlp(norm(summed)).float(), summed.float())

    output, fused_sum = _run(executor, "mlp_decode", attn_out, residual)
    assert torch.equal(fused_sum, attn_out + residual)
    # The output is the sum of 6 BF16 partial products (3 slices on each of 2
    # ranks), where HF rounds one matrix product. Measured: L-inf ratio 3.36,
    # L2 ratio 1.62, BC 0.953. The L-inf and L2 guards stay at their defaults
    # (5x and 3x).
    assert_close_three_way(
        [ref[torch.float32][0]],
        [ref[torch.bfloat16][0]],
        [output.float()],
        name="tiny/decode_mlp",
        bc_threshold=0.9,
    )
