# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Bloom contrib tests.

The helpers give:
- The pinned checkpoint (``bigscience/bloom-560m`` at a fixed revision) and its
  ``config.json``.
- A tiny random Bloom checkpoint in the layout of the published checkpoints,
  for the CPU tests of the full load and forward paths.
- Attention metadata builders for prefill and decode.
- Picklable ``model_load`` functions and harness modules for ``MPExecutor``.

The references use the HuggingFace ``transformers`` Bloom classes only. They do
not use the code in ``src/``, which the tests reach through ``_local_src``.

The checkpoint comes from the environment: ``BLOOM_CHECKPOINT_PATH`` points at
a local copy of the pinned revision. Without it, the files come from the
HuggingFace Hub at the pinned revision.
"""

from __future__ import annotations

import json
import os

import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "bigscience/bloom-560m"
HF_REVISION = "ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971"
ARCHITECTURE = "BloomForCausalLM"
CHECKPOINT_ENV = "BLOOM_CHECKPOINT_PATH"

PADDED_HEAD_DIM = 128
BLOCK_SIZE = 32
# The decode attention mask works on groups of 128 slots, and at LNC 2 the
# decode kernel splits the context over the two physical cores. A context of a
# multiple of 256 slots (8 blocks of 32) suits both LNC 1 and LNC 2, so the
# unit tests run whatever NEURON_LOGICAL_NC_CONFIG the environment sets.
TABLE_ALIGNMENT = 256 // BLOCK_SIZE
COLLECT_TIMEOUT_S = 1800

# A tiny Bloom geometry: 4 heads of 64 dims, 2 layers. Every dimension divides
# by 2, so the same checkpoint loads at TP 1 and TP 2.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "bloom",
    "vocab_size": 1024,
    "n_embed": 256,
    "n_layer": 2,
    "num_attention_heads": 4,
    "layer_norm_epsilon": 1e-5,
    "apply_residual_connection_post_layernorm": False,
    "pretraining_tp": 1,
    "slow_but_exact": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 3,
}


# =============================================================================
# Pinned checkpoint
# =============================================================================


def get_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint revision.

    ``BLOOM_CHECKPOINT_PATH`` points at a checkpoint that is already on disk.
    Without it, download the JSON files and ``model.safetensors`` of the pinned
    revision (about 1.1 GB) from the HuggingFace Hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path} has no config.json. Set the variable to "
                "a Bloom checkpoint directory."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )


def get_config_dict() -> dict:
    """Return ``config.json`` of the pinned checkpoint revision as a dict.

    Read it from ``BLOOM_CHECKPOINT_PATH`` when the variable is set. Otherwise
    download ``config.json`` alone at the pinned revision.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        config_path = os.path.join(path, "config.json")
    else:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(MODEL_ID, "config.json", revision=HF_REVISION)
    with open(config_path) as f:
        return json.load(f)


# =============================================================================
# Tiny random checkpoint
# =============================================================================


def write_tiny_checkpoint(path: str, seed: int = 0, **overrides) -> dict:
    """Write a tiny random Bloom checkpoint in the published layout.

    The published Bloom checkpoints store the ``BloomModel`` tensors with no
    ``transformer.`` prefix and no ``lm_head`` key (the head is tied). This
    function writes the same layout: ``config.json`` and one
    ``model.safetensors`` in float16. Every weight, bias and LayerNorm
    parameter gets a random value, so each bias path counts.

    Args:
        path: The output directory.
        seed: The random seed of the values.
        **overrides: Fields that replace the ``TINY_CONFIG`` values.

    Returns:
        The config dict that was written.
    """
    from safetensors.torch import save_file
    from transformers import BloomConfig as HFBloomConfig
    from transformers import BloomModel

    config_dict = {**TINY_CONFIG, **overrides}
    torch.manual_seed(seed)
    model = BloomModel(HFBloomConfig(**config_dict))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name or name.startswith("ln_f"):
                base = 1.0 if name.endswith("weight") else 0.0
                param.copy_(base + 0.1 * torch.randn_like(param))
            else:
                param.copy_(0.05 * torch.randn_like(param))
    state = {k: v.to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({**config_dict, "torch_dtype": "float16"}, f, indent=1)
    return config_dict


def read_checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of ``model.safetensors`` in the checkpoint."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint, "model.safetensors"))


def hf_causal_lm(checkpoint: str, dtype: torch.dtype):
    """Load the HF Bloom causal LM with eager attention on CPU."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


# =============================================================================
# Attention metadata
# =============================================================================


def attn_metadata(
    layer_names: list[str],
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
) -> dict:
    """Build the per-layer attention metadata of one forward step."""
    entry = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[-1],
        "cached_seq_len": None,
        "kv_segment_size": None,
    }
    return {name: dict(entry) for name in layer_names}


def sequence_slots(blocks: list[int], start: int, count: int) -> torch.Tensor:
    """Return the cache slots of positions ``start .. start + count - 1``.

    Position ``p`` of the sequence is in block ``blocks[p // BLOCK_SIZE]`` at
    offset ``p % BLOCK_SIZE``.
    """
    return torch.tensor(
        [
            blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE
            for p in range(start, start + count)
        ],
        dtype=torch.int64,
    )


# =============================================================================
# MPExecutor harnesses (top-level, picklable model_load functions)
# =============================================================================


class LoadReport(nn.Module):
    """Return the counts of the load check of one rank as a tensor."""

    def __init__(self, report: torch.Tensor):
        super().__init__()
        self.report = report

    def forward(self, _unused):
        return self.report


def check_loaded_model(model: nn.Module, raw: dict, config: dict) -> torch.Tensor:
    """Check every loaded parameter of one rank against the raw checkpoint.

    The expected slices come from the raw HF tensors with explicit indices.
    They do not use the loader transforms of ``src/model.py``.

    Returns:
        ``[number of parameters, number of mapped checkpoint keys]``.

    Raises:
        AssertionError: If a mapping, a dtype or a value is wrong.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    params = dict(model.named_parameters())
    mappings = model.checkpoint_mappings()
    # The mappings cover every parameter and every checkpoint key. The
    # checkpoint has no lm_head key, because the head is tied.
    assert set(mappings) == set(params), sorted(set(mappings) ^ set(params))[:5]
    assert set(mappings.values()) == set(raw), sorted(
        set(mappings.values()) ^ set(raw)
    )[:5]
    assert mappings["lm_head.weight"] == "word_embeddings.weight"
    for name, value in params.items():
        assert not value.is_meta, f"rank {rank}: {name} is on the meta device"
        assert value.dtype == torch.bfloat16, f"rank {rank}: {name} is {value.dtype}"
        assert torch.isfinite(value.float()).all(), f"rank {rank}: {name} is not set"

    hidden = config["n_embed"]
    n_head = config["num_attention_heads"]
    head_dim = hidden // n_head
    pad = PADDED_HEAD_DIM
    nh = n_head // world_size
    inter = 4 * hidden // world_size
    vocab = config["vocab_size"] // world_size

    def eq(name, expected):
        actual = params[name].detach()
        expected = expected.to(torch.bfloat16)
        assert actual.shape == expected.shape, f"rank {rank}: {name} {actual.shape}"
        assert torch.equal(actual, expected), f"rank {rank}: {name} differs"

    def eq_part(what, actual, expected):
        expected = expected.to(torch.bfloat16)
        assert torch.equal(actual, expected), f"rank {rank}: {what} differs"

    rows = slice(rank * vocab, (rank + 1) * vocab)
    eq("model.embed_tokens.weight", raw["word_embeddings.weight"][rows])
    eq("lm_head.weight", raw["word_embeddings.weight"][rows])
    for norm in ("word_embeddings_layernorm", "ln_f"):
        for kind in ("weight", "bias"):
            eq(f"model.{norm}.{kind}", raw[f"{norm}.{kind}"])

    for i in range(config["n_layer"]):
        p, c = f"model.layers.{i}", f"h.{i}"
        w = raw[f"{c}.self_attention.query_key_value.weight"]
        w = w.view(n_head, 3, head_dim, hidden)
        b = raw[f"{c}.self_attention.query_key_value.bias"].view(n_head, 3, head_dim)
        qkv_w = params[f"{p}.self_attention.qkv_proj_weight"].detach()
        qkv_b = params[f"{p}.self_attention.qkv_proj_bias"].detach()[0]
        assert qkv_w.shape == (hidden + 256, 3 * nh * pad), qkv_w.shape
        for part in range(3):
            for j in range(nh):
                g = rank * nh + j
                col = (part * nh + j) * pad
                eq_part(
                    f"L{i} qkv w", qkv_w[:hidden, col : col + head_dim], w[g, part].t()
                )
                eq_part(f"L{i} qkv b", qkv_b[col : col + head_dim], b[g, part])
                if part == 2:
                    # The V' pad dims are zero, so they add nothing.
                    assert (
                        torch.count_nonzero(qkv_w[:, col + head_dim : col + pad]) == 0
                    )
                    assert torch.count_nonzero(qkv_b[col + head_dim : col + pad]) == 0
        dense = raw[f"{c}.self_attention.dense.weight"]
        o = params[f"{p}.self_attention.o_proj_weight"].detach().view(nh, pad, hidden)
        for j in range(nh):
            g = rank * nh + j
            o_ref = dense[:, g * head_dim : (g + 1) * head_dim].t()
            eq_part(f"L{i} o", o[j, :head_dim], o_ref)
            assert torch.count_nonzero(o[j, head_dim:]) == 0, f"L{i} O pad rows"
        eq(f"{p}.self_attention.o_proj_bias", raw[f"{c}.self_attention.dense.bias"])
        cols = slice(rank * inter, (rank + 1) * inter)
        eq(f"{p}.mlp.up_proj_weight", raw[f"{c}.mlp.dense_h_to_4h.weight"][cols].t())
        eq(
            f"{p}.mlp.up_proj_bias",
            raw[f"{c}.mlp.dense_h_to_4h.bias"][cols].unsqueeze(0),
        )
        eq(
            f"{p}.mlp.down_proj_weight",
            raw[f"{c}.mlp.dense_4h_to_h.weight"][:, cols].t(),
        )
        eq(f"{p}.mlp.down_proj_bias", raw[f"{c}.mlp.dense_4h_to_h.bias"])
        for norm in ("input_layernorm", "post_attention_layernorm"):
            for kind in ("weight", "bias"):
                eq(f"{p}.{norm}.{kind}", raw[f"{c}.{norm}.{kind}"])

    return torch.tensor([len(params), len(set(mappings.values()))])


def load_and_check_model(checkpoint: str, config_dict: dict) -> nn.Module:
    """model_load for MPExecutor: load the model and check every parameter.

    Each parameter is filled with NaN before the load, so a parameter that the
    load skips fails the finite check.
    """
    from transformers import BloomConfig as HFBloomConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_module("factory").BloomForCausalLM
    model = factory.from_configs(
        HFBloomConfig(**config_dict), NeuronConfig(on_device_sampling_config=None)
    )
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(float("nan"))
    model.load_weights(checkpoint, torch.device("cpu"), None)
    report = check_loaded_model(model, read_checkpoint_tensors(checkpoint), config_dict)
    return LoadReport(report)


class TinyEngine(nn.Module):
    """Run one sequence through prefill and decode steps, as the runner does.

    The sequence uses the cache blocks ``blocks``. Block 0 is the null block of
    the KV cache, so no sequence uses it. The block table pads the row with
    the null block to a multiple of ``TABLE_ALIGNMENT`` entries, because the
    decode attention mask needs a context of a multiple of 256 slots at LNC 2
    (128 at LNC 1).

    ``forward(prompt_ids, decode_ids, prefill_pad, decode_pad_rows)``:
    - Prefill the prompt in one step. ``prefill_pad`` extra tokens follow the
      prompt with the pad slot -1, as a bucket-padded prefill has.
    - Then decode ``decode_ids`` one token per step. ``decode_pad_rows`` extra
      batch rows follow the sequence with the slot -1 and a block table of -1.

    It returns the logits of the prompt positions, the logits of each decode
    step, and the K and V caches of the first layer.
    """

    def __init__(self, model: nn.Module, num_blocks: int, blocks: list[int]):
        super().__init__()
        self.model = model
        self.blocks = blocks
        spec = model.get_kv_spec()
        caches = {}
        for layer in spec.layers:
            shape = (num_blocks, layer.num_kv_heads, BLOCK_SIZE, layer.head_size)
            caches[layer.name] = [
                torch.zeros(shape, dtype=torch.bfloat16),
                torch.zeros(shape, dtype=torch.bfloat16),
            ]
        model.bind_kv_cache(caches)
        self.caches = caches
        self.layer_names = [layer.name for layer in spec.layers]

    def forward(self, prompt_ids, decode_ids, prefill_pad: int, decode_pad_rows: int):
        T = prompt_ids.shape[0]
        width = -(-len(self.blocks) // TABLE_ALIGNMENT) * TABLE_ALIGNMENT
        row = self.blocks + [0] * (width - len(self.blocks))
        table = torch.tensor([row], dtype=torch.int32)
        slots = sequence_slots(self.blocks, 0, T)
        ids = prompt_ids
        positions = torch.arange(T, dtype=torch.int32)
        if prefill_pad:
            ids = torch.cat([ids, torch.zeros(prefill_pad, dtype=ids.dtype)])
            positions = torch.cat(
                [positions, torch.zeros(prefill_pad, dtype=torch.int32)]
            )
            slots = torch.cat([slots, torch.full((prefill_pad,), -1)])
        meta = attn_metadata(self.layer_names, ids.shape[0], slots, table)
        prefill_logits = self.model(
            input_ids=ids,
            positions=positions,
            attn_metadata=meta,
            sampling_positions=torch.arange(T, dtype=torch.int64),
        )

        decode_logits = []
        pad_table = torch.full((decode_pad_rows, width), -1)
        decode_table = torch.cat([table, pad_table.to(torch.int32)])
        for step, token in enumerate(decode_ids.tolist()):
            pos = T + step
            ids = torch.tensor([token] + [0] * decode_pad_rows, dtype=prompt_ids.dtype)
            positions = torch.tensor([pos] + [0] * decode_pad_rows, dtype=torch.int32)
            slots = torch.cat(
                [
                    sequence_slots(self.blocks, pos, 1),
                    torch.full((decode_pad_rows,), -1),
                ]
            )
            meta = attn_metadata(self.layer_names, 1, slots, decode_table)
            logits = self.model(
                input_ids=ids,
                positions=positions,
                attn_metadata=meta,
                sampling_positions=torch.arange(1 + decode_pad_rows, dtype=torch.int64),
            )
            decode_logits.append(logits[:1])

        k_cache, v_cache = self.caches[self.layer_names[0]]
        return (
            prefill_logits.float(),
            torch.cat(decode_logits).float(),
            k_cache.clone(),
            v_cache.clone(),
        )


def load_tiny_engine(
    checkpoint: str, config_dict: dict, num_blocks: int, blocks: list[int]
) -> nn.Module:
    """model_load for MPExecutor: the full model with logits output (no sampler)."""
    from transformers import BloomConfig as HFBloomConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    assert dist.is_initialized()
    factory = src_module("factory").BloomForCausalLM
    model = factory.from_configs(
        HFBloomConfig(**config_dict), NeuronConfig(on_device_sampling_config=None)
    )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return TinyEngine(model, num_blocks, blocks)
