# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ZDTaichu5.0 GDN mixer and attention layer tests (CPU, TP 1).

Each test builds one layer of the tiny checkpoint at TP 1, drives it with the
step metadata of Model Runner V2 and compares the output of each real token
three ways against the same HF layer in FP32 and BF16
(``vllm_neuron.accuracy.testing.assert_close_three_way``). The HF layer runs
each full sequence at once, with no cache. Two requests prefill in their own
steps, right-padded to a 128-token bucket, then decode three steps in one
batch with a padding row.

1. ``test_gdn_mixer_matches_hf``: the GDN mixer with its state pages in one
   mixed-dtype allocation per page, as the runner allocates them. The decode
   steps read the state that the prefill wrote, so a wrong conv or recurrent
   state shows up in the decode outputs. A padding token gives a zero output
   (its row does not change the state), and the null page 0 stays zero.
2. ``test_attention_matches_hf``: the gated attention layer with a paged KV
   cache: the QK norm, the partial RoPE, the output gate and the KV writes,
   including a padding slot (-1) that must go to the null block.

Each test runs the torch paths (``torch``) and the NKI kernels in the NKI
simulator (``nki``). In the ``nki`` case the torch paths are replaced with
functions that raise, so the test fails if a kernel does not run.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/zdtaichu5_0/test/unit/test_components.py -v
"""

import json
import os

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way

from _local_src import src_module
from zdtaichu_test_utils import (
    attention_metadata,
    load_hf_config,
    load_hf_text_model,
    make_tiny_checkpoint,
    recurrent_metadata,
)

GDN_LAYER = 1
ATTN_LAYER = 3
BUCKET = 128
BLOCK_SIZE = 32
PREFILL_LENS = (37, 20)
NUM_DECODE = 3


class _TP1Group:
    world_size = 1
    rank_in_group = 0
    device_group = None


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_zdtaichu_layers")))


@pytest.fixture(scope="module")
def references(tiny_checkpoint):
    return (
        load_hf_text_model(tiny_checkpoint, torch.float32),
        load_hf_text_model(tiny_checkpoint, torch.bfloat16),
    )


@pytest.fixture(params=["torch", "nki"])
def kernel_mode(request, monkeypatch):
    """Select the torch paths, or the NKI kernels in the NKI simulator."""
    monkeypatch.setenv("NKI_SIMULATOR", "1" if request.param == "nki" else "0")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    return request.param


def _forbid(name: str):
    def forbidden(*args, **kwargs):
        raise RuntimeError(f"The torch path {name} ran. The NKI kernel must run.")

    return forbidden


def _load_layer(module: torch.nn.Module, mappings: dict, checkpoint: str) -> None:
    """Load the parameters of one layer through their weight loaders (TP 1)."""
    from safetensors import safe_open

    from vllm_neuron.utils.weight_loader import get_weight_loader

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    handles = {}
    for name, param in module.named_parameters():
        keys = mappings[name]
        keys = [keys] if isinstance(keys, str) else keys
        slices = []
        for key in keys:
            file_name = weight_map[key]
            if file_name not in handles:
                handles[file_name] = safe_open(
                    os.path.join(checkpoint, file_name), framework="pt", device="cpu"
                )
            slices.append(handles[file_name].get_slice(key))
        tensor = get_weight_loader(param).load(slices, 0)
        assert tuple(tensor.shape) == tuple(param.shape), name
        param.data = tensor.to(param.dtype)


def _layer_mappings(config, layer: int) -> dict:
    """Return the checkpoint mappings of one layer, relative to the layer module."""
    kind = (
        "self_attn" if config.layer_types[layer] == "full_attention" else "linear_attn"
    )
    prefix = f"model.layers.{layer}.{kind}."
    mappings = src_module("model").checkpoint_mappings(config)
    return {k[len(prefix) :]: v for k, v in mappings.items() if k.startswith(prefix)}


def _build(monkeypatch, checkpoint: str, layer: int):
    model_module = src_module("model")
    monkeypatch.setattr(model_module, "get_tp_group", lambda: _TP1Group())
    config = src_module("config").ZDTaichu5_0Config.from_configs(
        load_hf_config(checkpoint)
    )
    if config.layer_types[layer] == "full_attention":
        module = model_module.ZDTaichuAttention(config, layer)
    else:
        module = model_module.ZDTaichuGatedDeltaNet(config, layer)
    _load_layer(module, _layer_mappings(config, layer), checkpoint)
    return module, config


def _hidden(config, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(n + NUM_DECODE, config.hidden_size, generator=gen).bfloat16()
        for n in PREFILL_LENS
    ]


# =============================================================================
# 1. GDN mixer
# =============================================================================


def _state_views(gdn, num_pages: int) -> list[torch.Tensor]:
    """Allocate the state pages as the runner does: one mixed-dtype allocation."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_neuron.model.kv_cache import carve_mamba_state_views

    spec = MambaSpec(shapes=gdn.state_shapes, dtypes=gdn.state_dtypes, block_size=1)
    raw = torch.zeros(num_pages * spec.page_size_bytes, dtype=torch.int8)
    return carve_mamba_state_views(raw, spec)


@torch.no_grad()
def _hf_gdn(model, hidden: torch.Tensor) -> torch.Tensor:
    layer = model.model.layers[GDN_LAYER].linear_attn
    dtype = next(layer.parameters()).dtype
    return layer(hidden.to(dtype).unsqueeze(0), cache_params=None)[0].float()


@torch.no_grad()
def test_gdn_mixer_matches_hf(monkeypatch, tiny_checkpoint, references, kernel_mode):
    from vllm_neuron.functional.recurrent_state import prepare_mamba_state_cache_access

    gdn, config = _build(monkeypatch, tiny_checkpoint, GDN_LAYER)
    if kernel_mode == "nki":
        model_module = src_module("model")
        monkeypatch.setattr(model_module, "_torch_causal_conv", _forbid("conv"))
        for name in ("chunked_gated_delta_rule", "recurrent_gated_delta_rule"):
            monkeypatch.setattr(model_module.GDN, name, _forbid(name))
    views = _state_views(gdn, num_pages=4)
    bases, layout = prepare_mamba_state_cache_access(views)
    gdn.state_cache_bases, gdn.state_cache_layout = tuple(bases), layout
    pages = [2, 3]
    hidden = _hidden(config, seed=0)

    got = [[], []]
    for i, n in enumerate(PREFILL_LENS):
        x = torch.zeros(BUCKET, config.hidden_size, dtype=torch.bfloat16)
        x[:n] = hidden[i][:n]
        valid = torch.arange(BUCKET) < n
        meta = {gdn.layer_name: recurrent_metadata(BUCKET, [0], [pages[i]], [True])}
        out = gdn(x, valid, meta, is_decode=False)
        assert out[n:].abs().max() == 0, "a padding token has a nonzero output"
        got[i].append(out[:n])

    # Decode rows: request 0, a padding row (null page 0), request 1.
    for step in range(NUM_DECODE):
        x = torch.stack(
            [
                hidden[0][PREFILL_LENS[0] + step],
                torch.randn(config.hidden_size).bfloat16(),
                hidden[1][PREFILL_LENS[1] + step],
            ]
        )
        valid = torch.tensor([True, False, True])
        meta = {
            gdn.layer_name: recurrent_metadata(
                1,
                [pages[0], 0, pages[1]],
                [pages[0], 0, pages[1]],
                [False, True, False],
            )
        }
        out = gdn(x, valid, meta, is_decode=True)
        got[0].append(out[0:1])
        got[1].append(out[2:3])

    for view in views:
        assert not view[0].any(), "the null page 0 was written"
    ref32, ref16 = references
    for i in range(2):
        assert_close_three_way(
            _hf_gdn(ref32, hidden[i]),
            _hf_gdn(ref16, hidden[i]),
            torch.cat(got[i]).float(),
            name=f"gdn.request{i}.{kernel_mode}",
        )


# =============================================================================
# 2. Attention layer
# =============================================================================


@torch.no_grad()
def _hf_attention(model, hidden: torch.Tensor) -> torch.Tensor:
    layer = model.model.layers[ATTN_LAYER].self_attn
    dtype = next(layer.parameters()).dtype
    x = hidden.to(dtype).unsqueeze(0)
    T = x.shape[1]
    positions = torch.arange(T).view(1, 1, T).expand(3, 1, T)
    cos, sin = model.model.rotary_emb(x, positions)
    mask = torch.full((T, T), float("-inf")).triu(1).to(dtype)[None, None]
    return layer(x, position_embeddings=(cos, sin), attention_mask=mask)[0][0].float()


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


@torch.no_grad()
def test_attention_matches_hf(monkeypatch, tiny_checkpoint, references, kernel_mode):
    attn, config = _build(monkeypatch, tiny_checkpoint, ATTN_LAYER)
    model_module = src_module("model")
    if kernel_mode == "nki":
        monkeypatch.setattr(
            model_module.ZDTaichuAttention,
            "_torch_decode_attention",
            _forbid("decode attention"),
        )
    num_blocks = 12
    shape = (num_blocks, attn.num_kv_heads_per_rank, BLOCK_SIZE, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16)
    rotary = model_module.ZDTaichuRotaryEmbedding(config)
    blocks = [[1, 2, 3, 4], [5, 6, 7, 8]]
    hidden = _hidden(config, seed=1)

    got = [[], []]
    for i, n in enumerate(PREFILL_LENS):
        x = torch.zeros(BUCKET, config.hidden_size, dtype=torch.bfloat16)
        x[:n] = hidden[i][:n]
        positions = torch.zeros(BUCKET, dtype=torch.int32)
        positions[:n] = torch.arange(n, dtype=torch.int32)
        slots = torch.zeros(BUCKET, dtype=torch.int64)  # padding: null block 0
        slots[:n] = torch.tensor(_slots(blocks[i], list(range(n))))
        slots[n] = -1  # a PAD_SLOT_ID entry goes to the null block too
        meta = {
            attn.layer_name: attention_metadata(
                BUCKET, slots, torch.tensor([blocks[i]]), BLOCK_SIZE
            )
        }
        emb = rotary(positions, x.device, x.dtype)
        got[i].append(attn(x, positions, emb, meta)[:n])

    table = torch.tensor([blocks[0], [-1, -1, -1, -1], blocks[1]], dtype=torch.int32)
    for step in range(NUM_DECODE):
        pos = [PREFILL_LENS[0] + step, 0, PREFILL_LENS[1] + step]
        x = torch.stack(
            [
                hidden[0][pos[0]],
                torch.randn(config.hidden_size).bfloat16(),
                hidden[1][pos[2]],
            ]
        )
        slots = torch.tensor(
            [_slots(blocks[0], [pos[0]])[0], 0, _slots(blocks[1], [pos[2]])[0]]
        )
        positions = torch.tensor(pos, dtype=torch.int32)
        meta = {attn.layer_name: attention_metadata(1, slots, table, BLOCK_SIZE)}
        emb = rotary(positions, x.device, x.dtype)
        out = attn(x, positions, emb, meta)
        got[0].append(out[0:1])
        got[1].append(out[2:3])

    # The cache of each request holds the K of its tokens; blocks 9 to 11
    # (owned by no request) stay zero.
    assert not attn.k_cache[9:].any() and not attn.v_cache[9:].any()
    ref32, ref16 = references
    for i in range(2):
        assert_close_three_way(
            _hf_attention(ref32, hidden[i]),
            _hf_attention(ref16, hidden[i]),
            torch.cat(got[i]).float(),
            name=f"attention.request{i}.{kernel_mode}",
        )
