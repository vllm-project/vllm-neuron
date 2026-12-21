# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The model code against HF LLaVA on a tiny random checkpoint. CPU only.

The tiny checkpoint (``llava_test_utils.save_tiny_checkpoint``) has 2 Llama
layers with 4 Q heads and 4 KV heads, 3 CLIP layers, the real vocabulary,
tokenizer and image processor, and float16 weights. The HF reference is
transformers' ``LlavaForConditionalGeneration`` on the same checkpoint. The
checks run in ``MPExecutor`` workers on CPU (``VLLM_NEURON_CPU_MODE=1``), where
every NKI kernel takes its torch path.

These tests check:

1. ``load_weights`` builds every parameter in BF16 and gives each TP rank the
   checkpoint slices of its shard, for the key layout of the pinned checkpoint
   and for the layout that ``save_pretrained`` of transformers 5 writes.
2. The vision tower and the projector match the HF image features three-way
   (FP32 HF, BF16 HF, BF16 model) at encoder TP 1 and 2 and at encoder DP 2,
   and write only the cache blocks of the images.
3. A text decoder layer matches the HF Llama layer three-way for a prefill
   that writes the paged KV cache (with padding tokens at the slot -1), at
   TP 1 (4 KV heads on the rank) and TP 2 (2 KV heads on each rank). A decode
   step of its attention block, which reads that cache, is as accurate against
   the FP32 HF attention as a prefill of the same token. The decode check
   stops at the attention block and uses the prefill path of the model as its
   same-dtype reference: on CPU the torch paths of ``NF.qkv_proj`` and
   ``NF.mlp`` compute their fused RMSNorm in BF16 without an FP32 upcast, so
   the HF BF16 model is more accurate than any CPU run of the model. The
   composed-model check (4.) covers the decode MLP through the logits.
4. The composed model runs a text prompt and an image prompt end to end at
   TP 2: ``embed_multimodal`` writes the image features into an encoder cache,
   the prefill step merges them through ``encoder_slot_mapping``, and the
   decode steps follow the HF greedy tokens. The logits of every step match HF
   three-way.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/llava/test/unit -v
"""

from __future__ import annotations

import functools

import llava_test_utils as utils
import pytest
import torch
import torch.distributed as dist
from _local_src import src_module

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.utils.executor import MPExecutor

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="These tests run in CPU mode (VLLM_NEURON_CPU_MODE=1).",
)

_LOAD_TIMEOUT_S = 600
_RUN_TIMEOUT_S = 900
TEXT_BLOCK_SIZE = 32
NUM_KV_BLOCKS = 64
QUESTION = "What is in the picture?"
TEXT_PROMPT = "The color of the sky is"
DECODE_STEPS = 4
# Alternative next tokens of the decode check of the text layer test.
DECODE_SAMPLES = 16


def _encoder_config(dp_size: int = 1) -> EncoderNeuronConfig:
    config = EncoderNeuronConfig(
        num_encoder_input_buckets=[1152],
        encoder_attention_block_size=utils.NUM_IMAGE_TOKENS,
        dp_size=dp_size,
    )
    return config


@pytest.fixture(scope="module")
def pinned_checkpoint(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("tiny_llava_pinned"))
    return utils.save_tiny_checkpoint(path, layout="pinned")


@pytest.fixture(scope="module")
def saved_checkpoint(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("tiny_llava_save_pretrained"))
    return utils.save_tiny_checkpoint(path, layout="save_pretrained")


@pytest.fixture(scope="module")
def hf_models(pinned_checkpoint):
    """The HF model of the tiny checkpoint in FP32 and in BF16.

    On CPU every attention of the model takes the plugin's torch path, which
    rounds the attention weights to BF16 before the product with the values.
    HF's eager attention does the same, so the BF16 reference has the rounding
    of the computation under test. (HF's SDPA on CPU keeps that product in
    FP32.)
    """
    return {
        dtype: utils.load_hf_model(pinned_checkpoint, dtype, "eager")
        for dtype in (torch.float32, torch.bfloat16)
    }


@pytest.fixture(scope="module")
def image_prompt(pinned_checkpoint) -> dict:
    processor = utils.load_processor(pinned_checkpoint)
    return utils.encode_image_prompt(processor, QUESTION, utils.make_image())


def _build_model(
    checkpoint: str, encoder_dp_size: int = 1, on_device_sampling: bool = True
):
    """Build the model through the factory, as the model runner does.

    Without on-device sampling, the forward returns the logits of the whole
    vocabulary.
    """
    factory = src_module("factory").LlavaForConditionalGeneration
    text_config = (
        NeuronConfig()
        if on_device_sampling
        else NeuronConfig(on_device_sampling_config=None)
    )
    return factory.from_configs(
        utils.read_json(checkpoint, "config.json"),
        text_neuron_config=text_config,
        encoder_neuron_config=_encoder_config(encoder_dp_size),
    )


# ---------------------------------------------------------------------------
# 1. Weight load
# ---------------------------------------------------------------------------


#: The loaded parameters that the load test compares, in the order of the
#: tuple that ``_LoadedSample`` returns.
SAMPLE_NAMES = (
    "qkv",
    "gate",
    "o_proj",
    "lm_head",
    "embed",
    "vision_qkv",
    "vision_fc1",
    "patch",
    "proj_1",
    "proj_2_bias",
)


class _LoadedSample(torch.nn.Module):
    """Return loaded parameters, so that the test can compare them."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self) -> tuple[torch.Tensor, ...]:
        layer = self.model.language_model.layers[1]
        vision = self.model.visual
        return tuple(
            t.float()
            for t in (
                layer.self_attn.qkv_proj_weight,
                layer.mlp.gate_proj_weight,
                layer.self_attn.o_proj_weight,
                self.model.lm_head.weight,
                self.model.language_model.embed_tokens.weight,
                vision.layers[1].self_attn.qkv_weight,
                vision.layers[1].mlp.fc1_weight,
                vision.patch_embed_weight,
                vision.multi_modal_projector.linear_1_weight,
                vision.multi_modal_projector.linear_2_bias,
            )
        )


def _load_full_model(checkpoint: str):
    model = _build_model(checkpoint)
    model.load_weights(checkpoint, torch.device("cpu"))
    for name, param in model.named_parameters():
        assert not param.is_meta, f"Parameter {name} is on the meta device."
        assert param.dtype == torch.bfloat16, f"Parameter {name} is {param.dtype}."
        assert torch.isfinite(param).all(), f"Parameter {name} is not finite."
    return _LoadedSample(model)


def _expected_shards(state: dict, rank: int, world_size: int) -> dict:
    """Slice the HF state dict the way the loaders shard it."""
    t = utils.TINY_TEXT_CONFIG
    v = utils.TINY_VISION_CONFIG
    p = "model.language_model.layers.1"
    q_rows = t["hidden_size"] // world_size
    kv_rows = t["num_key_value_heads"] * (t["hidden_size"] // t["num_attention_heads"])
    kv_rows //= world_size
    inter = t["intermediate_size"] // world_size
    vocab = t["vocab_size"] // world_size

    def rows(name, size):
        return state[name][rank * size : (rank + 1) * size].float()

    qkv = torch.cat(
        [
            rows(f"{p}.self_attn.q_proj.weight", q_rows),
            rows(f"{p}.self_attn.k_proj.weight", kv_rows),
            rows(f"{p}.self_attn.v_proj.weight", kv_rows),
        ]
    ).T
    vp = "model.vision_tower.encoder.layers.1"
    vision_qkv = torch.cat(
        [state[f"{vp}.self_attn.{n}_proj.weight"].float() for n in "qkv"]
    ).T
    patch = state["model.vision_tower.embeddings.patch_embedding.weight"].float()
    return {
        "qkv": qkv,
        "gate": rows(f"{p}.mlp.gate_proj.weight", inter).T,
        "o_proj": state[f"{p}.self_attn.o_proj.weight"][
            :, rank * q_rows : (rank + 1) * q_rows
        ]
        .float()
        .T,
        "lm_head": rows("lm_head.weight", vocab).T,
        "embed": rows("model.language_model.embed_tokens.weight", vocab),
        "vision_qkv": vision_qkv,
        "vision_fc1": state[f"{vp}.mlp.fc1.weight"].float().T,
        "patch": patch.reshape(v["hidden_size"], -1).T,
        "proj_1": state["model.multi_modal_projector.linear_1.weight"].float().T,
        "proj_2_bias": state["model.multi_modal_projector.linear_2.bias"].float(),
    }


@pytest.mark.parametrize(
    "layout, world_size", [("pinned", 1), ("pinned", 2), ("save_pretrained", 2)]
)
@pytest.mark.usefixtures("dist_cleanup")
def test_full_model_load_weights(request, layout, world_size):
    """Every parameter loads in BF16, and each rank holds its checkpoint shard.

    The vision tower runs at encoder TP 1 here, so every rank holds all of it.
    """
    fixture = "pinned_checkpoint" if layout == "pinned" else "saved_checkpoint"
    checkpoint = request.getfixturevalue(fixture)
    hf = utils.load_hf_model(checkpoint, torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in hf.state_dict().items()}

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(_load_full_model, checkpoint),
        device="cpu",
        encoder_tp_size=1,
        encoder_dp_size=world_size,
        load_timeout=_LOAD_TIMEOUT_S,
    )
    executor.dispatch()
    outputs = executor.collect(timeout=_RUN_TIMEOUT_S)
    assert len(outputs) == world_size
    for rank, got in enumerate(outputs):
        expected = _expected_shards(state, rank, world_size)
        assert len(got) == len(SAMPLE_NAMES)
        for name, value in zip(SAMPLE_NAMES, got):
            torch.testing.assert_close(
                value,
                expected[name],
                atol=0,
                rtol=0,
                msg=lambda m, name=name: f"rank {rank} {name}: {m}",
            )


# ---------------------------------------------------------------------------
# 2. Vision tower and projector
# ---------------------------------------------------------------------------


def _load_vision_tower(checkpoint: str):
    from vllm_neuron.parallel.neuron_parallel_state import (
        get_neuron_encoder_dp_group,
    )

    dp_group = get_neuron_encoder_dp_group()
    dp_size = dp_group.world_size if dp_group is not None else 1
    model = _build_model(checkpoint, encoder_dp_size=dp_size)
    model.load_weights(checkpoint, torch.device("cpu"))
    return model.visual


@pytest.mark.parametrize("encoder_tp, encoder_dp", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.usefixtures("dist_cleanup")
def test_vision_tower_matches_hf(
    pinned_checkpoint, hf_models, image_prompt, encoder_tp, encoder_dp
):
    """The vision tower and projector match the HF image features three-way.

    Two images (the test picture and its mirror image) go to cache blocks 1
    and 3 of a 4-block cache. Blocks 0 and 2 must stay zero.
    """
    pixels = image_prompt["pixel_values"]
    pixels = torch.cat([pixels, pixels.flip(-1)], dim=0)
    refs = {
        dtype: utils.hf_image_features(model, pixels).float()
        for dtype, model in hf_models.items()
    }

    vc = (
        src_module("config")
        .LlavaConfig.from_configs(utils.read_json(pinned_checkpoint, "config.json"))
        .vision_config
    )
    patches = utils.patchify(pixels, vc.patch_size).to(torch.bfloat16)
    seq = 640
    bound_min = torch.zeros(2, seq, 1, dtype=torch.int32)
    bound_max = torch.full((2, seq, 1), vc.num_positions, dtype=torch.int32)
    write_block_ids = torch.tensor([1, 3], dtype=torch.int64)
    buffer = torch.zeros(4, vc.num_patches, vc.text_hidden_size, dtype=torch.bfloat16)

    world_size = encoder_tp * encoder_dp
    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(_load_vision_tower, pinned_checkpoint),
        device="cpu",
        encoder_tp_size=encoder_tp,
        encoder_dp_size=encoder_dp,
        load_timeout=_LOAD_TIMEOUT_S,
    )
    # The positional order of LlavaVisionModel.forward.
    executor.dispatch(patches, bound_min, bound_max, buffer, write_block_ids)
    outputs = executor.collect(timeout=_RUN_TIMEOUT_S)
    for r in range(1, len(outputs)):
        torch.testing.assert_close(outputs[0], outputs[r], atol=0, rtol=0)
    result = outputs[0].float()
    assert torch.count_nonzero(result[0]) == 0
    assert torch.count_nonzero(result[2]) == 0
    assert torch.isfinite(result).all()

    assert_close_three_way(
        [refs[torch.float32][0], refs[torch.float32][1]],
        [refs[torch.bfloat16][0], refs[torch.bfloat16][1]],
        [result[1], result[3]],
        name=f"vision_tower_tp{encoder_tp}_dp{encoder_dp}",
    )


# ---------------------------------------------------------------------------
# 3. Text decoder layer: prefill with padding, then one decode step
# ---------------------------------------------------------------------------


def _load_text_layer(checkpoint: str, prefill_len: int):
    model_module = src_module("model")
    config_module = src_module("config")
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    rank = dist.get_rank()
    ws = dist.get_world_size()
    text_config = config_module.LlavaConfig.from_configs(
        utils.read_json(checkpoint, "config.json")
    ).text_config
    layer = model_module.LlavaTextDecoderLayer(text_config, 0)
    full = model_module.LlavaForConditionalGeneration.build_text_weight_mappings(
        1,
        False,
        {"text": "language_model.model", "lm_head": "language_model.lm_head.weight"},
    )
    prefix = "language_model.layers.0."
    mappings = {k[len(prefix) :]: v for k, v in full.items() if k.startswith(prefix)}
    sd = (
        SafetensorsCheckpoint(checkpoint)
        .load_sharded(
            rank=rank, world_size=ws, model=layer, mappings=mappings, device="cpu"
        )
        .state_dict
    )
    layer.load_state_dict(
        {k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True, assign=True
    )

    attn = layer.self_attn
    shape = (NUM_KV_BLOCKS, attn.num_key_value_heads_per_rank, TEXT_BLOCK_SIZE, 64)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)

    per_rank = prefill_len // ws
    original_forward = layer.forward

    def forward(hidden_states, positions, position_embeddings, attn_metadata, phase):
        if phase == "decode_attn":
            # The decode step of the attention block: input RMSNorm, QKV, RoPE,
            # the KV write and the read of the paged cache, attention, O
            # projection.
            return layer.self_attn(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        # Sequence parallelism: this rank owns one slice of the prompt.
        hidden_states = hidden_states[rank * per_rank : (rank + 1) * per_rank]
        if phase == "prefill_attn":
            return layer.self_attn(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        return original_forward(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    layer.forward = forward
    return layer


def _hf_text_layer_reference(hf_models, prompt, decode_tokens):
    """Run the HF Llama layer 0 for the prompt, then its attention for each token.

    Each decode token is one alternative next token after the prompt, so each
    decode step starts from a copy of the prompt's cache.

    Returns, for each dtype, the layer output of the prompt and the attention
    outputs (after the O projection, without the residual) of the decode
    tokens, ``[num_tokens, hidden]``.
    """
    import copy

    from transformers import DynamicCache

    results = {}
    for dtype, model in hf_models.items():
        layer = model.model.language_model.layers[0]
        rotary = model.model.language_model.rotary_emb
        cache = DynamicCache(config=model.config.text_config)
        n = prompt.shape[1]
        x = prompt.to(dtype)
        pos = torch.arange(n).unsqueeze(0)
        mask = torch.full((n, n), float("-inf")).triu(1).to(dtype)[None, None]
        with torch.no_grad():
            out_p = layer(
                x,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.arange(n),
                position_embeddings=rotary(x, pos),
            )
            dpos = torch.tensor([[n]])
            out_d = []
            for token in decode_tokens:
                d = token.view(1, 1, -1).to(dtype)
                out = layer.self_attn(
                    layer.input_layernorm(d),
                    position_embeddings=rotary(d, dpos),
                    attention_mask=None,
                    past_key_values=copy.deepcopy(cache),
                    cache_position=torch.tensor([n]),
                )[0]
                out_d.append(out[0, 0].float())
        out_p = out_p[0] if isinstance(out_p, tuple) else out_p
        results[dtype] = (out_p[0].float(), torch.stack(out_d))
    return results


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_text_layer_prefill_and_decode_attention_match_hf(
    pinned_checkpoint, hf_models, world_size
):
    """A decoder layer matches HF for a padded prefill; a decode step reads its cache.

    1. The layer prefills 100 real tokens, padded to 128 with the slot -1, which
       ``paged_slot_indices`` sends to the null block 0. The real tokens use
       blocks 1 to 4 of an 8-block table (the decode mask needs a context that
       is a multiple of 128 tokens). The output matches HF three-way.
    2. For each of ``DECODE_SAMPLES`` alternative tokens 101, the attention
       block runs one decode step, which reads the 100 cached tokens through
       the block table and writes slot 101.
    3. For each of them, the attention block also prefills all 101 tokens in
       one step.

    Against the FP32 HF attention outputs of the tokens 101, the decode outputs
    of step 2 must be as accurate as the prefill outputs of step 3 (three-way,
    with the prefill path of the model as the same-dtype reference). A wrong
    cache read, a wrong mask or a wrong slot would make the decode outputs much
    less accurate. The check compares the attention block, see the module
    docstring.
    """
    torch.manual_seed(42)
    hidden = utils.TINY_TEXT_CONFIG["hidden_size"]
    real, padded = 100, 128
    prompt = torch.randn(1, real, hidden, dtype=torch.bfloat16)
    decode_tokens = torch.randn(DECODE_SAMPLES, hidden, dtype=torch.bfloat16)
    ref = _hf_text_layer_reference(hf_models, prompt, decode_tokens)

    executor = MPExecutor(
        world_size=world_size,
        model_load=functools.partial(_load_text_layer, pinned_checkpoint, padded),
        device="cpu",
        load_timeout=_LOAD_TIMEOUT_S,
    )

    rotary = hf_models[torch.float32].model.language_model.rotary_emb
    pos = torch.arange(padded + 1).unsqueeze(0)
    cos, sin = rotary(prompt.float(), pos)
    cos, sin = cos[0].to(torch.bfloat16), sin[0].to(torch.bfloat16)

    block_table = torch.arange(1, 9, dtype=torch.int32).unsqueeze(0)
    slots = torch.full((padded,), -1, dtype=torch.long)
    slots[:real] = TEXT_BLOCK_SIZE + torch.arange(real)
    prompt_padded = torch.nn.functional.pad(prompt[0], (0, 0, 0, padded - real))
    executor.dispatch(
        prompt_padded,
        torch.arange(padded),
        (cos[:padded], sin[:padded]),
        utils.attn_metadata(1, block_table, slots, TEXT_BLOCK_SIZE, padded),
        "prefill",
    )
    prefill_out = torch.cat(
        [o.float() for o in executor.collect(timeout=_RUN_TIMEOUT_S)], dim=0
    )

    decode_slot = torch.tensor([TEXT_BLOCK_SIZE + real])
    full_slots = slots.clone()
    full_slots[real] = TEXT_BLOCK_SIZE + real
    decode_outs, prefill_outs = [], []
    for token in decode_tokens:
        # The decode step first, while the cache holds the 100-token prefill.
        executor.dispatch(
            token.view(1, hidden),
            torch.tensor([real]),
            (cos[real : real + 1], sin[real : real + 1]),
            utils.attn_metadata(1, block_table, decode_slot, TEXT_BLOCK_SIZE, 1),
            "decode_attn",
        )
        outputs = executor.collect(timeout=_RUN_TIMEOUT_S)
        for r in range(1, len(outputs)):
            torch.testing.assert_close(outputs[0], outputs[r], atol=0, rtol=0)
        decode_outs.append(outputs[0].float().reshape(hidden))

        # Then the prefill of all 101 tokens. It writes the same 100 cache
        # slots again, with the same values, and slot 101.
        full = torch.cat([prompt[0], token.view(1, hidden)])
        executor.dispatch(
            torch.nn.functional.pad(full, (0, 0, 0, padded - real - 1)),
            torch.arange(padded),
            (cos[:padded], sin[:padded]),
            utils.attn_metadata(1, block_table, full_slots, TEXT_BLOCK_SIZE, padded),
            "prefill_attn",
        )
        prefill_attn = torch.cat(
            [o.float() for o in executor.collect(timeout=_RUN_TIMEOUT_S)], dim=0
        )
        prefill_outs.append(prefill_attn[real])

    assert_close_three_way(
        [ref[torch.float32][0]],
        [ref[torch.bfloat16][0]],
        [prefill_out[:real]],
        name=f"text_layer_prefill_tp{world_size}",
    )
    assert_close_three_way(
        list(ref[torch.float32][1]),
        prefill_outs,
        decode_outs,
        name=f"text_attention_decode_vs_prefill_tp{world_size}",
    )


# ---------------------------------------------------------------------------
# 4. Composed model, end to end
# ---------------------------------------------------------------------------


class _Driver(torch.nn.Module):
    """Run one prompt through the composed model: prefill, then decode steps."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        num_kv = model.language_model.layers[0].self_attn.num_key_value_heads_per_rank
        shape = (NUM_KV_BLOCKS, num_kv, TEXT_BLOCK_SIZE, 64)
        self.caches = {
            f"layers.{i}.self_attn": [
                torch.zeros(shape, dtype=torch.bfloat16),
                torch.zeros(shape, dtype=torch.bfloat16),
            ]
            for i in range(len(model.language_model.layers))
        }
        model.bind_kv_cache(self.caches)

    def forward(self, ids, pixel_values, teacher, padded_len):
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        model = self.model
        num_layers = len(model.language_model.layers)
        world = model.world_size
        rank = torch.tensor(model.rank, dtype=torch.int32)
        n = len(ids)
        block_table = torch.arange(1, 1 + NUM_KV_BLOCKS // 2, dtype=torch.int32)[None]

        mm_kwargs = {}
        if pixel_values is not None:
            cache = EncoderCacheBlocks(
                num_blocks=3,
                block_size=utils.NUM_IMAGE_TOKENS,
                fat_dim=model.text_config.hidden_size,
                device="cpu",
                min_hold_time_ms=0.0,
            )
            model.embed_multimodal(
                pixel_values=pixel_values, encoder_cache=cache, mm_hashes=["image-0"]
            )
            (block,) = cache._slot_map["image-0"].block_ids
            num_slots = cache.num_blocks * cache.block_size
            slots = torch.full((padded_len,), num_slots, dtype=torch.int32)
            image_pos = [i for i, t in enumerate(ids) if t == utils.IMAGE_TOKEN_ID]
            slots[image_pos] = block * cache.block_size + torch.arange(
                len(image_pos), dtype=torch.int32
            )
            mm_kwargs = {
                "encoder_embedding_buffer": cache.buffer,
                "encoder_slot_mapping": slots,
            }

        input_ids = torch.zeros(padded_len, dtype=torch.long)
        input_ids[:n] = torch.tensor(ids)
        kv_slots = torch.full((padded_len,), -1, dtype=torch.long)
        kv_slots[:n] = TEXT_BLOCK_SIZE + torch.arange(n)
        logits = [
            model(
                input_ids,
                torch.arange(padded_len),
                attn_metadata=utils.attn_metadata(
                    num_layers, block_table, kv_slots, TEXT_BLOCK_SIZE, padded_len
                ),
                sampling_positions=torch.tensor([n - 1]),
                rank=rank,
                **mm_kwargs,
            )[0]
        ]
        assert padded_len % world == 0
        for step, token in enumerate(teacher):
            position = n + step
            logits.append(
                model(
                    torch.tensor([token]),
                    torch.tensor([position]),
                    attn_metadata=utils.attn_metadata(
                        num_layers,
                        block_table,
                        torch.tensor([TEXT_BLOCK_SIZE + position]),
                        TEXT_BLOCK_SIZE,
                        1,
                    ),
                    sampling_positions=torch.tensor([0]),
                    rank=rank,
                )[0]
            )
        return torch.stack(logits).float()


def _load_driver(checkpoint: str):
    model = _build_model(checkpoint, on_device_sampling=False)
    model.load_weights(checkpoint, torch.device("cpu"))
    return _Driver(model)


@pytest.mark.usefixtures("dist_cleanup")
def test_composed_model_matches_hf(pinned_checkpoint, hf_models, image_prompt):
    """A text prompt and an image prompt match HF end to end at TP 2.

    Each prompt prefills in one padded step (sequence parallel over the 2
    ranks), then runs ``DECODE_STEPS`` decode steps on the FP32 HF greedy
    tokens. The logits of every step match HF three-way.
    """
    processor = utils.load_processor(pinned_checkpoint)
    text_ids = processor.tokenizer(
        utils.chat_text(processor, TEXT_PROMPT, with_image=False)
    )["input_ids"]
    items = [
        ("text", text_ids, None, 64),
        ("image", image_prompt["ids"], image_prompt["pixel_values"], 640),
    ]
    assert image_prompt["ids"].count(utils.IMAGE_TOKEN_ID) == utils.NUM_IMAGE_TOKENS

    executor = MPExecutor(
        world_size=2,
        model_load=functools.partial(_load_driver, pinned_checkpoint),
        device="cpu",
        encoder_tp_size=2,
        encoder_dp_size=1,
        load_timeout=_LOAD_TIMEOUT_S,
    )
    for name, ids, pixel_values, padded_len in items:
        steps = DECODE_STEPS + 1
        ref32 = utils.hf_logits(hf_models[torch.float32], ids, steps, pixel_values)
        teacher = ref32.argmax(dim=-1).tolist()
        ref16 = utils.hf_logits(
            hf_models[torch.bfloat16], ids, steps, pixel_values, teacher=teacher
        )

        executor.dispatch(ids, pixel_values, teacher[:DECODE_STEPS], padded_len)
        outputs = executor.collect(timeout=_RUN_TIMEOUT_S)
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        got = outputs[0]
        assert got.shape == ref32.shape
        assert torch.isfinite(got).all()

        assert_close_three_way(
            list(ref32),
            list(ref16),
            list(got),
            name=f"composed_{name}_tp2",
        )
