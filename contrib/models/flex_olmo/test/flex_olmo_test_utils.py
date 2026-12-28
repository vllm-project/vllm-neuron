# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the FlexOlmo (FlexOlmo-7x7B-1T) contrib tests.

- The pinned ``config.json`` of ``allenai/FlexOlmo-7x7B-1T`` and its checkpoint
  key list, so that the config and mapping tests need no download.
- Seeded synthetic checkpoints in the per-expert layout of the published
  checkpoint (one ``gate_proj``, ``up_proj`` and ``down_proj`` tensor for each
  expert), for one decoder layer or a small full model, and a writer that
  saves a small model as a safetensors checkpoint directory.
- Independent references from the HuggingFace ``transformers.models.flex_olmo``
  modules (FP32 and BF16). They do not use the code under ``src/``.
- Picklable ``model_load`` functions and runners for ``MPExecutor`` CPU ranks:
  each worker builds the code under ``src/``, loads the synthetic weights
  through the real weight loaders, and binds a paged KV cache.

Every function that a worker calls is a top-level function, and each test
gives it to ``MPExecutor`` through ``functools.partial``, so that the worker
pool can pickle it. Each worker makes the weights again from the seed, so the
parent process does not send large tensors to the workers.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist

from vllm_neuron import envs

from _local_src import src_module

MODEL_ID = "allenai/FlexOlmo-7x7B-1T"
HF_REVISION = "0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096"
CHECKPOINT_ENV = "FLEX_OLMO_CHECKPOINT_DIR"
ARCHITECTURE = "FlexOlmoForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["FlexOlmoForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 100257,
    "dtype": "float32",
    "eos_token_id": 100257,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 11008,
    "max_position_embeddings": 4096,
    "model_type": "flex_olmo",
    "norm_topk_prob": False,
    "num_attention_heads": 32,
    "num_experts": 7,
    "num_experts_per_tok": 7,
    "num_hidden_layers": 32,
    "num_key_value_heads": 32,
    "output_router_logits": False,
    "pad_token_id": 100277,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 500000,
    "router_aux_loss_coef": 0.01,
    "tie_word_embeddings": False,
    "transformers_version": "4.57.1",
    "use_cache": True,
    "vocab_size": 100352,
}

# model.safetensors.index.json of MODEL_ID at HF_REVISION has 963 tensors:
# 30 in each of the 32 layers (q, k, v, o, the Q and K norms, 2 RMSNorms, the
# router and 3 projections of each of the 7 experts) and 3 outside the layers
# (embedding, final RMSNorm, lm_head).
CHECKPOINT_TENSOR_COUNT = 963

# The tensor-parallel degree and the LNC degree of the integration test. 32 Q
# heads and 32 KV heads: TP 8 gives 4 Q heads and 4 KV heads on each rank, so
# decode runs the GQA layout (4D cache, shared 2D block table).
DEVICE_TP = 8
DEVICE_LNC = 2

BLOCK_SIZE = 32
# The decode attention mask needs num_blocks * BLOCK_SIZE to be a multiple of
# 128, and the decode kernel needs num_blocks to be a multiple of LNC * 128.
BLOCKS_ALIGNMENT = 2 * 128
COLLECT_TIMEOUT_S = 600.0


# =============================================================================
# Checkpoint
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned FlexOlmo-7x7B-1T checkpoint.

    ``FLEX_OLMO_CHECKPOINT_DIR`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace hub
    (27 safetensors files, about 133 GB of FP32 weights).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set it to the "
                f"local directory of {MODEL_ID} at revision {HF_REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def layer_checkpoint_keys(num_experts: int, layer_idx: int) -> list[str]:
    """Return the HF checkpoint keys of one decoder layer (per-expert layout)."""
    p = f"model.layers.{layer_idx}"
    keys = [
        f"{p}.self_attn.q_proj.weight",
        f"{p}.self_attn.k_proj.weight",
        f"{p}.self_attn.v_proj.weight",
        f"{p}.self_attn.o_proj.weight",
        f"{p}.self_attn.q_norm.weight",
        f"{p}.self_attn.k_norm.weight",
        f"{p}.post_attention_layernorm.weight",
        f"{p}.post_feedforward_layernorm.weight",
        f"{p}.mlp.gate.weight",
    ]
    for e in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            keys.append(f"{p}.mlp.experts.{e}.{proj}.weight")
    return keys


def checkpoint_keys(num_experts: int, num_layers: int) -> list[str]:
    """Return every HF checkpoint key of the model."""
    keys = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        keys.extend(layer_checkpoint_keys(num_experts, i))
    return keys


class TensorSlice:
    """An in-memory stand-in for a safetensors slice (``get_shape`` + indexing)."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self._tensor.shape)

    def __getitem__(self, index) -> torch.Tensor:
        return self._tensor[index]


# =============================================================================
# Geometry and synthetic weights
# =============================================================================


@dataclass(frozen=True)
class LayerDims:
    """Geometry of a FlexOlmo model."""

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 500000.0
    vocab_size: int = 1024
    max_position_embeddings: int = 4096

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def config_dict(self, num_layers: int) -> dict:
        """Return a config dict for ``FlexOlmoConfig.from_configs``."""
        d = asdict(self)
        d["num_hidden_layers"] = num_layers
        d["norm_topk_prob"] = False
        d["torch_dtype"] = "bfloat16"
        return d


# The geometry of allenai/FlexOlmo-7x7B-1T.
FLEXOLMO_7X7B_DIMS = LayerDims(
    hidden_size=4096,
    intermediate_size=11008,
    num_attention_heads=32,
    num_key_value_heads=32,
    num_experts=7,
    num_experts_per_tok=7,
    vocab_size=100352,
)

# Small geometries for the CPU tests. head_dim stays 128. At TP 2 the expert
# intermediate shard (224) is not a multiple of 128, so the zero pad to 256
# applies, as it does for FlexOlmo-7x7B-1T (1376 padded to 1408 at TP 8).
# TINY_DIMS has 1 KV head on each rank at TP 2 (the 3D-cache decode path).
# TINY_GQA_DIMS has 2 KV heads on each rank at TP 2: the 4D-cache decode path
# with the shared 2D block table, which FlexOlmo-7x7B-1T takes at TP 8 (4 KV
# heads on each rank).
TINY_DIMS = LayerDims(
    hidden_size=256,
    intermediate_size=448,
    num_attention_heads=2,
    num_key_value_heads=2,
    num_experts=3,
    num_experts_per_tok=3,
)
TINY_GQA_DIMS = LayerDims(
    hidden_size=512,
    intermediate_size=448,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_experts=3,
    num_experts_per_tok=3,
)
TINY_TP = 2


def make_layer_checkpoint(
    dims: LayerDims, layer_idx: int, seed: int
) -> dict[str, torch.Tensor]:
    """Make a seeded FP32 checkpoint for one layer.

    The projections use a std of 1 / sqrt(fan_in), so the activations keep a
    std near 1. The norm weights are near 1 and not equal to 1, so a shard
    error in a norm weight changes the output.
    """
    gen = torch.Generator().manual_seed(seed)
    H = dims.hidden_size
    inter = dims.intermediate_size
    q = dims.num_attention_heads * dims.head_dim
    kv = dims.num_key_value_heads * dims.head_dim
    p = f"model.layers.{layer_idx}"

    def proj(out_f: int, in_f: int) -> torch.Tensor:
        return torch.randn(out_f, in_f, generator=gen) / (in_f**0.5)

    def norm(n: int) -> torch.Tensor:
        return 1.0 + 0.1 * torch.randn(n, generator=gen)

    ckpt = {
        f"{p}.self_attn.q_proj.weight": proj(q, H),
        f"{p}.self_attn.k_proj.weight": proj(kv, H),
        f"{p}.self_attn.v_proj.weight": proj(kv, H),
        f"{p}.self_attn.o_proj.weight": proj(H, q),
        f"{p}.self_attn.q_norm.weight": norm(q),
        f"{p}.self_attn.k_norm.weight": norm(kv),
        f"{p}.post_attention_layernorm.weight": norm(H),
        f"{p}.post_feedforward_layernorm.weight": norm(H),
        f"{p}.mlp.gate.weight": proj(dims.num_experts, H),
    }
    for e in range(dims.num_experts):
        ckpt[f"{p}.mlp.experts.{e}.gate_proj.weight"] = proj(inter, H)
        ckpt[f"{p}.mlp.experts.{e}.up_proj.weight"] = proj(inter, H)
        ckpt[f"{p}.mlp.experts.{e}.down_proj.weight"] = proj(H, inter)
    return ckpt


def make_model_checkpoint(
    dims: LayerDims, num_layers: int, seed: int
) -> dict[str, torch.Tensor]:
    """Make a seeded FP32 checkpoint for a full model with ``num_layers`` layers."""
    gen = torch.Generator().manual_seed(seed)
    V, H = dims.vocab_size, dims.hidden_size
    ckpt = {
        "model.embed_tokens.weight": torch.randn(V, H, generator=gen),
        "model.norm.weight": 1.0 + 0.1 * torch.randn(H, generator=gen),
        "lm_head.weight": torch.randn(V, H, generator=gen) / (H**0.5),
    }
    for i in range(num_layers):
        ckpt.update(make_layer_checkpoint(dims, i, seed + 1 + i))
    return ckpt


def make_hidden_states(dims: LayerDims, num_tokens: int, seed: int) -> torch.Tensor:
    """Return seeded BF16 layer inputs [num_tokens, H]."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(num_tokens, dims.hidden_size, generator=gen).to(torch.bfloat16)


def make_input_ids(dims: LayerDims, num_tokens: int, seed: int) -> torch.Tensor:
    """Return seeded token IDs [num_tokens]."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, dims.vocab_size, (num_tokens,), generator=gen)


# =============================================================================
# HuggingFace references
# =============================================================================


def hf_config_for(dims: LayerDims, num_layers: int):
    """Return the HF FlexOlmoConfig of the geometry, with eager kernels."""
    from transformers.models.flex_olmo.configuration_flex_olmo import (
        FlexOlmoConfig as HFFlexOlmoConfig,
    )

    return HFFlexOlmoConfig(
        vocab_size=dims.vocab_size,
        hidden_size=dims.hidden_size,
        intermediate_size=dims.intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=dims.num_attention_heads,
        num_key_value_heads=dims.num_key_value_heads,
        max_position_embeddings=dims.max_position_embeddings,
        rms_norm_eps=dims.rms_norm_eps,
        rope_parameters={"rope_type": "default", "rope_theta": dims.rope_theta},
        num_experts=dims.num_experts,
        num_experts_per_tok=dims.num_experts_per_tok,
        norm_topk_prob=False,
        tie_word_embeddings=False,
        # The default pad_token_id (100277) is out of range for a small
        # vocabulary. The forward pass does not use the padding index.
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
        experts_implementation="eager",
    )


def hf_layer_state(
    ckpt: dict[str, torch.Tensor], layer_idx: int, num_experts: int
) -> dict[str, torch.Tensor]:
    """Convert the per-expert checkpoint keys of one layer to the HF module keys."""
    p = f"model.layers.{layer_idx}."
    state = {
        name: ckpt[p + name]
        for name in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "post_attention_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "mlp.gate.weight",
        )
    }
    # The HF module fuses the experts: gate_up_proj [E, 2I, H] (gate rows
    # first) and down_proj [E, H, I].
    state["mlp.experts.gate_up_proj"] = torch.stack(
        [
            torch.cat(
                [
                    ckpt[f"{p}mlp.experts.{e}.gate_proj.weight"],
                    ckpt[f"{p}mlp.experts.{e}.up_proj.weight"],
                ],
                dim=0,
            )
            for e in range(num_experts)
        ]
    )
    state["mlp.experts.down_proj"] = torch.stack(
        [ckpt[f"{p}mlp.experts.{e}.down_proj.weight"] for e in range(num_experts)]
    )
    return state


def hf_model_state(
    ckpt: dict[str, torch.Tensor], num_layers: int, num_experts: int
) -> dict[str, torch.Tensor]:
    """Convert a full per-expert checkpoint to the HF module keys."""
    state = {
        k: ckpt[k]
        for k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
    }
    for i in range(num_layers):
        for k, v in hf_layer_state(ckpt, i, num_experts).items():
            state[f"model.layers.{i}.{k}"] = v
    return state


def hf_layer_goldens(
    dims: LayerDims, layer_idx: int, seed: int, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the HF decoder-layer output [S, H] in FP32 and in BF16.

    The forward uses a causal mask over all S tokens. Row t equals the output
    of an incremental decode at position t, so the same call gives the prefill
    goldens and the decode goldens.
    """
    from transformers.models.flex_olmo.modeling_flex_olmo import (
        FlexOlmoDecoderLayer as HFFlexOlmoDecoderLayer,
    )
    from transformers.models.flex_olmo.modeling_flex_olmo import (
        FlexOlmoRotaryEmbedding as HFFlexOlmoRotaryEmbedding,
    )

    hf_config = hf_config_for(dims, layer_idx + 1)
    layer32 = HFFlexOlmoDecoderLayer(hf_config, layer_idx=layer_idx).float()
    ckpt = make_layer_checkpoint(dims, layer_idx, seed)
    layer32.load_state_dict(
        hf_layer_state(ckpt, layer_idx, dims.num_experts), strict=True
    )
    layer32.eval()
    rotary = HFFlexOlmoRotaryEmbedding(hf_config)
    S = hidden_states.shape[0]
    position_ids = torch.arange(S, dtype=torch.long).unsqueeze(0)

    def run(layer, x: torch.Tensor) -> torch.Tensor:
        mask = torch.full((S, S), torch.finfo(x.dtype).min, dtype=x.dtype).triu(1)
        cos, sin = rotary(x, position_ids)
        with torch.no_grad():
            out = layer(
                x.unsqueeze(0),
                attention_mask=mask[None, None],
                position_ids=position_ids,
                position_embeddings=(cos, sin),
            )
        return out[0].detach()

    out32 = run(layer32, hidden_states.float())
    layer16 = copy.deepcopy(layer32).to(torch.bfloat16)
    del layer32
    out16 = run(layer16, hidden_states)
    return out32, out16


def hf_model_goldens(
    dims: LayerDims, num_layers: int, seed: int, input_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the HF full-model logits [S, V] in FP32 and in BF16.

    The HF model uses a causal mask, so row t equals the logits of an
    incremental decode at position t.
    """
    from transformers.models.flex_olmo.modeling_flex_olmo import (
        FlexOlmoForCausalLM as HFFlexOlmoForCausalLM,
    )

    model32 = HFFlexOlmoForCausalLM(hf_config_for(dims, num_layers)).float()
    ckpt = make_model_checkpoint(dims, num_layers, seed)
    model32.load_state_dict(
        hf_model_state(ckpt, num_layers, dims.num_experts), strict=True
    )
    model32.eval()

    def run(model) -> torch.Tensor:
        with torch.no_grad():
            out = model(input_ids=input_ids.unsqueeze(0), use_cache=False)
        return out.logits[0].detach().float()

    logits32 = run(model32)
    model16 = copy.deepcopy(model32).to(torch.bfloat16)
    del model32
    logits16 = run(model16)
    return logits32, logits16


def write_tiny_checkpoint(
    directory: str, dims: LayerDims, num_layers: int, seed: int
) -> str:
    """Save a seeded small model as an FP32 safetensors checkpoint directory.

    The tensors use the per-expert key layout of the published checkpoint,
    and ``config.json`` is the HF config of the geometry, so that both the
    vLLM loader and ``transformers`` load the directory.
    """
    from safetensors.torch import save_file

    hf_config = hf_config_for(dims, num_layers)
    hf_config.architectures = [ARCHITECTURE]
    hf_config.dtype = "float32"
    hf_config.save_pretrained(directory)
    ckpt = make_model_checkpoint(dims, num_layers, seed)
    save_file(
        {k: v.contiguous() for k, v in ckpt.items()},
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    with open(os.path.join(directory, "config.json")) as f:
        assert json.load(f)["architectures"] == [ARCHITECTURE]
    return directory


# =============================================================================
# MPExecutor workers and runners (code under src/)
# =============================================================================


def _device() -> str:
    return "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron:0"


def num_cache_blocks(total_tokens: int) -> int:
    """Return the KV cache block count, aligned for the decode kernel."""
    min_blocks = -(-total_tokens // BLOCK_SIZE)
    return max(
        BLOCKS_ALIGNMENT,
        -(-min_blocks // BLOCKS_ALIGNMENT) * BLOCKS_ALIGNMENT,
    )


def model_weight_mappings(num_experts: int, num_layers: int) -> dict:
    """Return ``FlexOlmoForCausalLM.get_weight_mappings()`` without a model build."""
    from types import SimpleNamespace

    model_cls = src_module("model").FlexOlmoForCausalLM
    stub = SimpleNamespace(
        model=SimpleNamespace(layers=[None] * num_layers),
        config=SimpleNamespace(num_experts=num_experts),
    )
    return model_cls.get_weight_mappings(stub)


def layer_weight_mappings(num_experts: int, layer_idx: int) -> dict:
    """Return the mappings for one decoder layer, with layer-local names."""
    prefix = f"model.layers.{layer_idx}."
    mappings = model_weight_mappings(num_experts, layer_idx + 1)
    return {
        name[len(prefix) :]: keys
        for name, keys in mappings.items()
        if name.startswith(prefix)
    }


def load_params(module, slices: dict, mappings: dict, rank: int) -> dict:
    """Load each parameter of ``module`` through its weight loader."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    out = {}
    for name, param in module.named_parameters():
        keys = mappings[name]
        keys = keys if isinstance(keys, list) else [keys]
        tensor = get_weight_loader(param).load([slices[k] for k in keys], rank)
        assert tuple(tensor.shape) == tuple(param.shape), (
            f"{name}: the loader gives shape {tuple(tensor.shape)}, "
            f"but the parameter shape is {tuple(param.shape)}."
        )
        out[name] = tensor.to(param.dtype)
    return out


def _cache_shape(dims: LayerDims, world_size: int, num_blocks: int) -> tuple:
    return (
        num_blocks,
        dims.num_key_value_heads // world_size,
        BLOCK_SIZE,
        dims.head_dim,
    )


def layer_model_load(
    dims: LayerDims,
    layer_idx: int,
    seed: int,
    num_blocks: int,
    per_rank_prefill_tokens: int,
):
    """Build one decoder layer of ``src/model.py`` in an ``MPExecutor`` worker.

    The function loads the synthetic weights through the real weight loaders,
    allocates the KV cache, and selects the sequence-parallel prefill rows of
    this rank.
    """
    config_cls = src_module("config").FlexOlmoConfig
    layer_cls = src_module("model").FlexOlmoDecoderLayer
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = _device()

    config = config_cls.from_configs(dims.config_dict(layer_idx + 1))
    layer = layer_cls(config, layer_idx=layer_idx)
    slices = {
        k: TensorSlice(v)
        for k, v in make_layer_checkpoint(dims, layer_idx, seed).items()
    }
    state = load_params(
        layer, slices, layer_weight_mappings(dims.num_experts, layer_idx), rank
    )
    layer.load_state_dict(
        {k: v.to(device) for k, v in state.items()}, strict=True, assign=True
    )

    shape = _cache_shape(dims, world_size, num_blocks)
    layer.self_attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    layer.self_attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)

    original_forward = layer.forward
    meta_name = f"layers.{layer_idx}.self_attn"

    def forward(hidden_states, positions, position_embeddings, attn_metadata):
        meta = attn_metadata[meta_name]
        if meta["max_query_len"] > meta["decode_token_threshold"]:
            start = rank * per_rank_prefill_tokens
            hidden_states = hidden_states[start : start + per_rank_prefill_tokens]
        return original_forward(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    layer.forward = forward
    return layer


def full_model_load(dims: LayerDims, num_layers: int, seed: int, num_blocks: int):
    """Build a small full model of ``src/model.py`` in an ``MPExecutor`` worker."""
    config_cls = src_module("config").FlexOlmoConfig
    model_cls = src_module("model").FlexOlmoForCausalLM
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = _device()

    config = config_cls.from_configs(dims.config_dict(num_layers))
    model = model_cls(config)
    slices = {
        k: TensorSlice(v)
        for k, v in make_model_checkpoint(dims, num_layers, seed).items()
    }
    state = load_params(model, slices, model.get_weight_mappings(), rank)
    model.load_state_dict(
        {k: v.to(device) for k, v in state.items()}, strict=True, assign=True
    )

    shape = _cache_shape(dims, world_size, num_blocks)
    model.bind_kv_cache(
        {
            f"layers.{i}.self_attn": [
                torch.zeros(shape, dtype=torch.bfloat16, device=device),
                torch.zeros(shape, dtype=torch.bfloat16, device=device),
            ]
            for i in range(num_layers)
        }
    )
    return model


def prefill_metadata(layer_indices: list[int], num_tokens: int, num_blocks: int):
    """Return the attention metadata of a single-sequence, single-step prefill."""
    meta = {
        "block_table_tensor": torch.arange(num_blocks, dtype=torch.int32)[None],
        "slot_mapping": torch.arange(num_tokens, dtype=torch.long),
        "max_query_len": num_tokens,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": num_blocks,
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in layer_indices}


def decode_metadata(layer_indices: list[int], position: int, num_blocks: int):
    """Return the attention metadata of a one-token decode step."""
    meta = {
        "block_table_tensor": torch.arange(num_blocks, dtype=torch.int32)[None],
        "slot_mapping": torch.tensor([position], dtype=torch.long),
        "max_query_len": 1,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": num_blocks,
        "decode_token_threshold": 1,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in layer_indices}


def rope_inputs(dims: LayerDims, positions: torch.Tensor):
    """Return int32 positions and the FP32 (cos, sin) that the model uses."""
    config_cls = src_module("config").FlexOlmoConfig
    rotary_cls = src_module("model").FlexOlmoRotaryEmbedding
    rotary = rotary_cls(config_cls.from_configs(dims.config_dict(1)))
    positions = positions.to(torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.float32)
    return positions, (cos, sin)


def run_layer_prefill_decode(
    executor,
    dims: LayerDims,
    layer_idx: int,
    hidden_states: torch.Tensor,
    num_prefill_tokens: int,
    num_blocks: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run one prefill and then one decode step for each remaining token.

    Returns:
        The prefill outputs of the ranks (one sequence-parallel shard each),
        and the decode output [1, H] of rank 0 for each decode step.
    """
    T = num_prefill_tokens
    positions, (cos, sin) = rope_inputs(dims, torch.arange(hidden_states.shape[0]))

    executor.dispatch(
        hidden_states[:T].contiguous(),
        positions[:T].contiguous(),
        (cos[:T].contiguous(), sin[:T].contiguous()),
        prefill_metadata([layer_idx], T, num_blocks),
    )
    prefill_outputs = [
        o.detach().cpu() for o in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]

    decode_outputs = []
    for pos in range(T, hidden_states.shape[0]):
        executor.dispatch(
            hidden_states[pos : pos + 1].contiguous(),
            positions[pos : pos + 1].contiguous(),
            (cos[pos : pos + 1].contiguous(), sin[pos : pos + 1].contiguous()),
            decode_metadata([layer_idx], pos, num_blocks),
        )
        outputs = executor.collect(timeout=COLLECT_TIMEOUT_S)
        decode_outputs.append(outputs[0].detach().cpu())
    return prefill_outputs, decode_outputs


def run_model_prefill_decode(
    executor,
    num_layers: int,
    input_ids: torch.Tensor,
    num_prefill_tokens: int,
    num_blocks: int,
) -> torch.Tensor:
    """Run one prefill and one decode step for each remaining token.

    Returns:
        The logits [S, V] of rank 0. Rows [:T] come from the prefill, and each
        later row comes from one decode step.
    """
    T = num_prefill_tokens
    layers = list(range(num_layers))
    positions = torch.arange(input_ids.shape[0], dtype=torch.int32)

    def call(ids, pos, meta, sampling_positions):
        executor.dispatch(
            ids.contiguous(),
            pos.contiguous(),
            None,
            None,
            meta,
            sampling_positions,
        )
        return executor.collect(timeout=COLLECT_TIMEOUT_S)[0].detach().cpu()

    rows = [
        call(
            input_ids[:T],
            positions[:T],
            prefill_metadata(layers, T, num_blocks),
            torch.arange(T, dtype=torch.long),
        )
    ]
    for pos in range(T, input_ids.shape[0]):
        rows.append(
            call(
                input_ids[pos : pos + 1],
                positions[pos : pos + 1],
                decode_metadata(layers, pos, num_blocks),
                torch.zeros(1, dtype=torch.long),
            )
        )
    return torch.cat(rows, dim=0)
