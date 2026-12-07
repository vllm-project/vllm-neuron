# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decoder-layer harness for the IQuest Loop Coder TP 8 CPU test.

The harness runs decoder layer 0 of ``src/model.py`` for loop 0 and then loop
1 of the same layer, as a one-layer model does, with the weights of a
synthetic one-layer checkpoint. ``loopcoder_reference.py`` computes the same
values. ``test/unit/test_decoder_layer_tp8.py`` drives both.

Each ``load_*`` function is a top-level function of this module (on
``sys.path`` through ``test/conftest.py``), so that ``functools.partial`` can
bind its arguments and ``MPExecutor`` can send it to its forked workers.
"""

import json
import os

import torch
from torch import nn

import loopcoder_reference as ref
from _local_src import src_module

LAYER_IDX = 0

# The decode geometry. The context length (64 * 32 = 2048) is a multiple of 128,
# as the decode mask needs. The positions test the window edges:
# 40 (short context), 63 (exactly W keys), 64 (key 0 leaves the window), 700.
DECODE_BLOCK_SIZE = 32
DECODE_BLOCKS_PER_SEQ = 64
DECODE_NUM_BLOCKS = 256
DECODE_POSITIONS = (40, 63, 64, 700)

# The prefill length. It is larger than the window, and a multiple of TP 8.
PREFILL_LEN = 256
PREFILL_BLOCK_SIZE = 32
PREFILL_NUM_BLOCKS = PREFILL_LEN // PREFILL_BLOCK_SIZE

# The NF functionals in CPU mode: the PyTorch implementations.
_TORCH_FUNCTIONALS_ENV = {"NKI_SIMULATOR": "0"}


def layer_keys(i: int) -> list[str]:
    """Return the checkpoint keys of decoder layer ``i`` and its loop gate."""
    p = f"model.layers.{i}"
    return [
        f"{p}.input_layernorm.weight",
        f"{p}.post_attention_layernorm.weight",
        f"{p}.self_attn.q_proj.weight",
        f"{p}.self_attn.k_proj.weight",
        f"{p}.self_attn.v_proj.weight",
        f"{p}.self_attn.o_proj.weight",
        f"{p}.mlp.gate_proj.weight",
        f"{p}.mlp.up_proj.weight",
        f"{p}.mlp.down_proj.weight",
        f"model.gate_projections.{i}.weight",
        f"model.gate_projections.{i}.bias",
    ]


def layer_config(checkpoint_dir: str):
    """Return the ``src`` config with one decoder layer."""
    config = src_module("config").IQuestLoopCoderConfig.from_configs(
        os.path.join(checkpoint_dir, "config.json")
    )
    config.num_hidden_layers = 1
    config.torch_dtype = torch.bfloat16
    return config


def layer_mappings() -> dict:
    """Map the harness parameter names to the checkpoint keys of layer 0."""
    model_cls = src_module("model").IQuestLoopCoderForCausalLM
    prefix = f"model.layers.{LAYER_IDX}."
    return {
        "layers.0." + name[len(prefix) :]: keys
        for name, keys in model_cls.checkpoint_mappings(1).items()
        if name.startswith(prefix)
    }


def reference_layer_weights(checkpoint_dir: str, dtype: torch.dtype) -> dict:
    """Return the layer-0 weights with short names, in ``dtype``."""
    raw = ref.load_checkpoint_tensors(
        checkpoint_dir, layer_keys(LAYER_IDX), dtype=dtype
    )
    p = f"model.layers.{LAYER_IDX}."
    g = f"model.gate_projections.{LAYER_IDX}."
    return {
        (k[len(p) :] if k.startswith(p) else "gate." + k[len(g) :]): v
        for k, v in raw.items()
    }


def reference_constants(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        cfg = json.load(f)
    return {
        "eps": cfg["rms_norm_eps"],
        "theta": cfg.get("rope_theta", 500000.0),
        "head_dim": cfg["head_dim"],
        "window": cfg["loop_window_size"],
        "num_kv_heads": cfg["num_key_value_heads"],
        "hidden_size": cfg["hidden_size"],
    }


# -----------------------------------------------------------------------------
# Harnesses
# -----------------------------------------------------------------------------


def _zero_caches(attn, shape, dtype, device) -> None:
    attn.k_cache = torch.zeros(shape, dtype=dtype, device=device)
    attn.v_cache = torch.zeros(shape, dtype=dtype, device=device)
    attn.k_cache_local = torch.zeros(shape, dtype=dtype, device=device)
    attn.v_cache_local = torch.zeros(shape, dtype=dtype, device=device)


class PrefillLayerHarness(nn.Module):
    """Run layer 0 for loop 0 and loop 1 on one prefill sequence.

    The input is the sequence-parallel chunk of this rank. The output is the
    chunk of each loop, plus the K/V rows that the layer wrote into each cache.
    """

    def __init__(self, config, device: str):
        super().__init__()
        model = src_module("model")
        self.config = config
        self.window = config.loop_window_size
        self.layers = nn.ModuleList(
            [model.IQuestLoopCoderDecoderLayer(config, LAYER_IDX)]
        )
        self.rotary_emb = model.IQuestLoopCoderRotaryEmbedding(config)
        shape = (PREFILL_NUM_BLOCKS, 1, PREFILL_BLOCK_SIZE, config.head_dim)
        _zero_caches(self.layers[0].self_attn, shape, config.torch_dtype, device)

    def forward(self, hidden_chunk, positions, slot_mapping):
        model = src_module("model")
        tokens = positions.shape[0]
        attn_metadata = {
            "layers.0.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": PREFILL_BLOCK_SIZE,
            }
        }
        pe = self.rotary_emb(
            positions, device=hidden_chunk.device, dtype=hidden_chunk.dtype
        )
        bounds = model.IQuestLoopCoderModel._prefill_local_bounds(
            self, tokens, hidden_chunk.device
        )
        layer = self.layers[0]
        h0, kv = layer(hidden_chunk, 0, True, pe, attn_metadata, None)
        h1, _ = layer(
            h0, 1, True, pe, attn_metadata, None, shared_kv=kv, local_bounds=bounds
        )
        attn = layer.self_attn
        blocks = slot_mapping // PREFILL_BLOCK_SIZE
        offsets = slot_mapping % PREFILL_BLOCK_SIZE
        return (
            h0,
            h1,
            attn.k_cache[blocks, 0, offsets].clone(),
            attn.v_cache[blocks, 0, offsets].clone(),
            attn.k_cache_local[blocks, 0, offsets].clone(),
            attn.v_cache_local[blocks, 0, offsets].clone(),
        )


class DecodeLayerHarness(nn.Module):
    """Run layer 0 for loop 0 and loop 1 on one decode step.

    The caller gives the cache contents of this rank (1 KV head) as inputs.
    The harness copies them into the bound caches before the step.
    """

    def __init__(self, config, device: str):
        super().__init__()
        model = src_module("model")
        self.config = config
        self.window = config.loop_window_size
        self.layers = nn.ModuleList(
            [model.IQuestLoopCoderDecoderLayer(config, LAYER_IDX)]
        )
        self.rotary_emb = model.IQuestLoopCoderRotaryEmbedding(config)
        shape = (DECODE_NUM_BLOCKS, 1, DECODE_BLOCK_SIZE, config.head_dim)
        _zero_caches(self.layers[0].self_attn, shape, config.torch_dtype, device)

    def forward(self, hidden, positions, block_table, slot_mapping, k0, v0, kl, vl):
        model = src_module("model")
        attn = self.layers[0].self_attn
        attn.k_cache.copy_(k0)
        attn.v_cache.copy_(v0)
        attn.k_cache_local.copy_(kl)
        attn.v_cache_local.copy_(vl)
        attn_metadata = {
            "layers.0.self_attn": {
                "block_table_tensor": block_table,
                "block_size": DECODE_BLOCK_SIZE,
                "max_blocks_per_seq": DECODE_BLOCKS_PER_SEQ,
                "slot_mapping": slot_mapping,
            }
        }
        pe = self.rotary_emb(positions, device=hidden.device, dtype=hidden.dtype)
        decode_ctx = model.IQuestLoopCoderModel._decode_context(
            self, positions, pe, attn_metadata
        )
        layer = self.layers[0]
        h0, kv = layer(hidden, 0, False, pe, attn_metadata, decode_ctx)
        h1, _ = layer(h0, 1, False, pe, attn_metadata, decode_ctx, shared_kv=kv)
        blocks = slot_mapping // DECODE_BLOCK_SIZE
        offsets = slot_mapping % DECODE_BLOCK_SIZE
        return (
            h0,
            h1,
            attn.k_cache[blocks, 0, offsets].clone(),
            attn.k_cache_local[blocks, 0, offsets].clone(),
        )


def _load_harness(harness: nn.Module, checkpoint_dir: str, device: str) -> nn.Module:
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    attn = harness.layers[0].self_attn
    state = (
        SafetensorsCheckpoint(checkpoint_dir)
        .load_sharded(
            rank=attn.rank,
            world_size=attn.world_size,
            model=harness,
            mappings=layer_mappings(),
            device=device,
            strict=True,
        )
        .state_dict
    )
    missing = set(dict(harness.named_parameters())) - set(state)
    if missing:
        raise RuntimeError(f"Harness parameters have no weight: {sorted(missing)}")
    state = {k: v.to(torch.bfloat16) for k, v in state.items()}
    harness.load_state_dict(state, strict=False, assign=True)
    return harness


def load_prefill_harness(checkpoint_dir: str, device: str) -> nn.Module:
    """``MPExecutor`` model_load for the prefill harness."""
    os.environ.update(_TORCH_FUNCTIONALS_ENV)
    harness = PrefillLayerHarness(layer_config(checkpoint_dir), device)
    return _load_harness(harness, checkpoint_dir, device)


def load_decode_harness(checkpoint_dir: str, device: str) -> nn.Module:
    """``MPExecutor`` model_load for the decode harness."""
    os.environ.update(_TORCH_FUNCTIONALS_ENV)
    harness = DecodeLayerHarness(layer_config(checkpoint_dir), device)
    return _load_harness(harness, checkpoint_dir, device)


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------


def kv_rank(rank: int, world_size: int, num_kv_heads: int) -> int:
    return rank // (world_size // num_kv_heads)


def _embedding_rows(checkpoint_dir: str, token_ids: list[int]) -> torch.Tensor:
    table = ref.load_checkpoint_tensors(checkpoint_dir, ["model.embed_tokens.weight"])[
        "model.embed_tokens.weight"
    ]
    return table[torch.tensor(token_ids)].to(torch.bfloat16)


def prefill_inputs(checkpoint_dir: str, world_size: int, seed: int = 42):
    """Return the full hidden input and the per-rank inputs."""
    torch.manual_seed(seed)
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        vocab = json.load(f)["vocab_size"]
    token_ids = torch.randint(0, vocab, (PREFILL_LEN,)).tolist()
    hidden = _embedding_rows(checkpoint_dir, token_ids)
    positions = torch.arange(PREFILL_LEN, dtype=torch.int32)
    # Use a permuted block order, so that the test covers non-identity slots.
    block_order = torch.randperm(PREFILL_NUM_BLOCKS)
    pos = torch.arange(PREFILL_LEN)
    slot_mapping = (
        block_order[pos // PREFILL_BLOCK_SIZE] * PREFILL_BLOCK_SIZE
        + pos % PREFILL_BLOCK_SIZE
    ).to(torch.int64)
    chunks = hidden.chunk(world_size, dim=0)
    per_rank = [
        (chunks[r].contiguous(), positions, slot_mapping) for r in range(world_size)
    ]
    return hidden, per_rank


def decode_inputs(checkpoint_dir: str, world_size: int, seed: int = 42) -> dict:
    """Return the decode inputs.

    Returns:
        A dict with the hidden input ``[B, H]``, the positions, the block table,
        the slot mapping, the full caches ``[N, KV, bs, D]`` (BF16), and the
        per-rank argument tuples.
    """
    torch.manual_seed(seed)
    consts = reference_constants(checkpoint_dir)
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        vocab = json.load(f)["vocab_size"]
    batch = len(DECODE_POSITIONS)
    token_ids = torch.randint(0, vocab, (batch,)).tolist()
    hidden = _embedding_rows(checkpoint_dir, token_ids)
    positions = torch.tensor(DECODE_POSITIONS, dtype=torch.int32)
    block_order = torch.randperm(DECODE_NUM_BLOCKS)[: batch * DECODE_BLOCKS_PER_SEQ]
    block_table = block_order.view(batch, DECODE_BLOCKS_PER_SEQ).to(torch.int32)
    slot_mapping = (
        block_table[torch.arange(batch), positions.long() // DECODE_BLOCK_SIZE].long()
        * DECODE_BLOCK_SIZE
        + positions.long() % DECODE_BLOCK_SIZE
    )
    shape = (
        DECODE_NUM_BLOCKS,
        consts["num_kv_heads"],
        DECODE_BLOCK_SIZE,
        consts["head_dim"],
    )
    # Random caches. The slots outside the visible window also hold random
    # values, so a mask defect changes the output.
    caches = {
        n: torch.randn(shape).to(torch.bfloat16) for n in ("k0", "v0", "kl", "vl")
    }
    per_rank = []
    for r in range(world_size):
        h = kv_rank(r, world_size, consts["num_kv_heads"])
        per_rank.append(
            (
                hidden,
                positions,
                block_table,
                slot_mapping,
                *(
                    caches[n][:, h : h + 1].contiguous()
                    for n in ("k0", "v0", "kl", "vl")
                ),
            )
        )
    return {
        "hidden": hidden,
        "positions": positions,
        "block_table": block_table,
        "slot_mapping": slot_mapping,
        "caches": caches,
        "per_rank": per_rank,
    }


# -----------------------------------------------------------------------------
# Reference computations
# -----------------------------------------------------------------------------


def _attention_block(w, x, cos, sin, c):
    return ref.project_qkv(
        x,
        w["self_attn.q_proj.weight"],
        w["self_attn.k_proj.weight"],
        w["self_attn.v_proj.weight"],
        cos,
        sin,
        c["head_dim"],
    )


def _finish(w, residual, attn, c):
    h = residual + ref.mix_heads(attn) @ w["self_attn.o_proj.weight"].T
    x = ref.rms_norm(h, w["post_attention_layernorm.weight"], c["eps"])
    return h + ref.mlp(
        x, w["mlp.gate_proj.weight"], w["mlp.up_proj.weight"], w["mlp.down_proj.weight"]
    )


@torch.no_grad()
def reference_prefill(w: dict, hidden: torch.Tensor, c: dict, dtype: torch.dtype):
    """Return ``(h0, h1, k0, v0, kl, vl)``. The K/V are ``[KV, T, D]`` post-RoPE."""
    h = hidden.to(dtype)
    tokens = h.shape[0]
    positions = torch.arange(tokens)
    cos, sin = ref.rope_cos_sin(positions, c["head_dim"], c["theta"], dtype)
    scale = c["head_dim"] ** -0.5
    g_mask = ref.global_mask(positions, tokens)
    l_mask = ref.window_mask(positions, tokens, c["window"])

    x = ref.rms_norm(h, w["input_layernorm.weight"], c["eps"])
    q, k0, v0 = _attention_block(w, x, cos, sin, c)
    h0 = _finish(w, h, ref.attend(q, k0, v0, g_mask, scale), c)

    x = ref.rms_norm(h0, w["input_layernorm.weight"], c["eps"])
    q1, kl, vl = _attention_block(w, x, cos, sin, c)
    a_global = ref.attend(q1, k0, v0, g_mask, scale)
    a_local = ref.attend(q1, kl, vl, l_mask, scale)
    g = ref.loop_gate(q1, w["gate.weight"], w["gate.bias"])
    h1 = _finish(w, h0, a_global * g + a_local * (1 - g), c)
    return h0, h1, k0, v0, kl, vl


def _history(cache: torch.Tensor, block_row: torch.Tensor, length: int, dtype):
    """Return ``[KV, length, D]`` from a ``[N, KV, bs, D]`` cache."""
    rows = cache[block_row.long()]  # [MB, KV, bs, D]
    rows = rows.permute(1, 0, 2, 3).reshape(cache.shape[1], -1, cache.shape[-1])
    return rows[:, :length].to(dtype)


@torch.no_grad()
def reference_decode(w: dict, inputs: dict, c: dict, dtype: torch.dtype):
    """Return ``(h0, h1, k0_new, kl_new)``. The new K rows are ``[B, KV, D]``."""
    scale = c["head_dim"] ** -0.5
    caches = inputs["caches"]
    out = {"h0": [], "h1": [], "k0": [], "kl": []}
    for b, p in enumerate(inputs["positions"].tolist()):
        row = inputs["block_table"][b]
        h = inputs["hidden"][b : b + 1].to(dtype)
        pos = torch.tensor([p])
        cos, sin = ref.rope_cos_sin(pos, c["head_dim"], c["theta"], dtype)
        all_keys = torch.ones(1, p + 1, dtype=torch.bool)
        win = ref.window_mask(pos, p + 1, c["window"])

        x = ref.rms_norm(h, w["input_layernorm.weight"], c["eps"])
        q, k, v = _attention_block(w, x, cos, sin, c)
        k0 = torch.cat([_history(caches["k0"], row, p, dtype), k], dim=1)
        v0 = torch.cat([_history(caches["v0"], row, p, dtype), v], dim=1)
        h0 = _finish(w, h, ref.attend(q, k0, v0, all_keys, scale), c)

        x = ref.rms_norm(h0, w["input_layernorm.weight"], c["eps"])
        q1, k1, v1 = _attention_block(w, x, cos, sin, c)
        kl = torch.cat([_history(caches["kl"], row, p, dtype), k1], dim=1)
        vl = torch.cat([_history(caches["vl"], row, p, dtype), v1], dim=1)
        a_global = ref.attend(q1, k0, v0, all_keys, scale)
        a_local = ref.attend(q1, kl, vl, win, scale)
        g = ref.loop_gate(q1, w["gate.weight"], w["gate.bias"])
        h1 = _finish(w, h0, a_global * g + a_local * (1 - g), c)

        out["h0"].append(h0[0])
        out["h1"].append(h1[0])
        out["k0"].append(k[:, 0])
        out["kl"].append(k1[:, 0])
    return tuple(torch.stack(out[n]) for n in ("h0", "h1", "k0", "kl"))


# -----------------------------------------------------------------------------
# Assembly of the per-rank outputs
# -----------------------------------------------------------------------------


def assemble_prefill(outputs: list, world_size: int, num_kv_heads: int) -> dict:
    """Join the per-rank prefill outputs.

    The hidden chunks are joined along the tokens. The K/V rows of each KV head
    come from the first rank that holds the head. All replicas must be equal.
    """
    h0 = torch.cat([o[0] for o in outputs], dim=0)
    h1 = torch.cat([o[1] for o in outputs], dim=0)
    kv = []
    for idx in range(2, 6):
        heads = []
        for head in range(num_kv_heads):
            ranks = [
                r
                for r in range(world_size)
                if kv_rank(r, world_size, num_kv_heads) == head
            ]
            first = outputs[ranks[0]][idx]
            for r in ranks[1:]:
                torch.testing.assert_close(outputs[r][idx], first, rtol=0, atol=0)
            heads.append(first)
        kv.append(torch.stack(heads))  # [KV, T, D]
    return {"h0": h0, "h1": h1, "k0": kv[0], "v0": kv[1], "kl": kv[2], "vl": kv[3]}


def assemble_decode(outputs: list, world_size: int, num_kv_heads: int) -> dict:
    """Join the per-rank decode outputs.

    The hidden outputs are all-reduced, so every rank must give the same value.
    """
    h0, h1 = outputs[0][0], outputs[0][1]
    for r in range(1, world_size):
        torch.testing.assert_close(outputs[r][0], h0, rtol=0, atol=0)
        torch.testing.assert_close(outputs[r][1], h1, rtol=0, atol=0)
    k0, kl = [], []
    for head in range(num_kv_heads):
        r = next(
            r for r in range(world_size) if kv_rank(r, world_size, num_kv_heads) == head
        )
        k0.append(outputs[r][2])
        kl.append(outputs[r][3])
    return {
        "h0": h0,
        "h1": h1,
        "k0": torch.stack(k0, dim=1),
        "kl": torch.stack(kl, dim=1),
    }
