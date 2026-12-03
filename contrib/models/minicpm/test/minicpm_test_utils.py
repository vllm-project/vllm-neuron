# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiniCPM (openbmb/MiniCPM-2B-sft-bf16) tests.

This file holds the checkpoint helpers, the remote-code stand-ins, the
random-weight checkpoints and the component harness that the tests in this
folder share. It sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

Checkpoint resolution
---------------------
``MINICPM_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the integration test downloads the pinned revision (about 5.5 GB),
and the CPU tests download only its metadata (``config.json``, the tokenizer
and the remote config and modeling code, about 5 MB).

Every function that an ``MPExecutor`` worker calls is a top-level function,
and each test gives it to the worker through ``functools.partial``, so that the
worker pool can pickle it.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import minicpm_reference as ref
from _local_src import src_module

MODEL_ID = "openbmb/MiniCPM-2B-sft-bf16"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "4ec16344ac13e6ef5010aeecaa533369ac8eb53c"
ARCHITECTURE = "MiniCPMForCausalLM"
CHECKPOINT_ENV = "MINICPM_CHECKPOINT_PATH"

# The goldens come from the torch reference in minicpm_reference.py, not from
# the remote modeling code. The variant ties the cached goldens to that
# reference and to the pinned checkpoint revision.
GOLDEN_VARIANT = f"minicpm_torch_reference_rev_{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "_name_or_path": "openbmb/CPM-2B",
    "architectures": ["MiniCPMForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_minicpm.MiniCPMConfig",
        "AutoModel": "modeling_minicpm.MiniCPMModel",
        "AutoModelForCausalLM": "modeling_minicpm.MiniCPMForCausalLM",
        "AutoModelForSeq2SeqLM": "modeling_minicpm.MiniCPMForCausalLM",
        "AutoModelForSequenceClassification": (
            "modeling_minicpm.MiniCPMForSequenceClassification"
        ),
    },
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 2304,
    "initializer_range": 0.1,
    "intermediate_size": 5760,
    "max_position_embeddings": 4096,
    "num_attention_heads": 36,
    "num_hidden_layers": 40,
    "num_key_value_heads": 36,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.36.0",
    "use_cache": True,
    "vocab_size": 122753,
    "scale_emb": 12,
    "dim_model_base": 256,
    "scale_depth": 1.4,
}

# 9 tensors in each layer (q, k, v, o, gate, up, down, 2 RMSNorms) and 2
# outside the layers (embedding, final RMSNorm). The LM head is tied.
TENSORS_PER_LAYER = 9
TOP_LEVEL_TENSORS = 2

# The tensor-parallel degree of the integration test: 36 heads give each rank
# 18 query heads and 18 KV heads.
DEVICE_TP = 2

# The config, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

# The tiny checkpoint of the end-to-end and loading tests: head_dim 64 (as in
# the checkpoint), MHA, the MiniCPM scale factors and a tied LM head. At TP 2
# each rank holds 4 query and 4 KV heads. The vocabulary (515) does not divide
# by 2, as 122753 does not, so the embedding and the LM head are padded.
TINY_OVERRIDES = {
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "vocab_size": 515,
}

# The layer checkpoint of the component tests keeps the attention and MLP
# geometry of the checkpoint (hidden 2304, 36 heads, MLP 5760). At TP 2 each
# rank holds 18 heads, which the prefill o_proj splits into 2 kernel calls.
LAYER_OVERRIDES = {"num_hidden_layers": 1, "vocab_size": 515}

LAYER_IDX = 0
LAYER_NAME = f"layers.{LAYER_IDX}.self_attn"
BLOCK_SIZE = 32
# The attention mask of the decode path needs num_blocks * BLOCK_SIZE to be a
# multiple of 128, and the decode kernel needs num_blocks to be a multiple of
# LNC * 128. The CPU tests use 256 blocks.
NUM_BLOCKS = 256
# Segmented prefill: the smallest KV segment size of the segmented-attention
# kernel. Each prefill chunk has this many tokens (padded), and the chunk
# attends to the earlier chunks through the KV cache.
SEGMENT_SIZE = 512
# The model runner keeps cache block 0 as a null block: padding tokens write
# their K/V there, and no sequence reads it. The tests use the same layout, so
# sequence block i is cache block i + 1.
NULL_BLOCK = 0
COLLECT_TIMEOUT_S = 3600.0


# =============================================================================
# Checkpoints
# =============================================================================


def _checked(path: str) -> str:
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def metadata_path() -> str:
    """Return a directory with the checkpoint metadata of the pinned revision.

    The directory holds ``config.json``, the tokenizer files and the remote
    code, and possibly the weights. Without ``MINICPM_CHECKPOINT_PATH``,
    download those files (about 5 MB) from the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
    )


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``MINICPM_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 5.5 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=_METADATA_PATTERNS + ["pytorch_model*.bin"],
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read ``config.json`` of a checkpoint as a dictionary."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def load_remote_config(checkpoint: str):
    """Load the HF config with the checkpoint's remote config code."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def src_config(config_dict: dict):
    """Return the ``MiniCPMConfig`` of ``src/config.py`` for a config dict."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").MiniCPMConfig
    return config_cls.from_configs(copy.deepcopy(config_dict), NeuronConfig())


# =============================================================================
# Remote modeling code
# =============================================================================


@contextlib.contextmanager
def remote_modeling_code():
    """Make the remote modeling code of the pinned revision run on transformers 5.

    The remote code imports ``is_torch_fx_available`` from
    ``transformers.utils.import_utils``, which transformers 5 no longer has.
    The stand-in returns False, so the module skips its torch.fx wrap. The
    name is removed again at exit, so the stand-in stays inside the test that
    uses it.
    """
    import transformers.utils.import_utils as import_utils

    added = not hasattr(import_utils, "is_torch_fx_available")
    if added:
        import_utils.is_torch_fx_available = lambda: False
    try:
        yield
    finally:
        if added:
            del import_utils.is_torch_fx_available


def remote_causal_lm(metadata_dir: str, config_dict: dict, state: dict, dtype):
    """Build the remote ``MiniCPMForCausalLM`` with ``state`` as its weights.

    Two more changes let the remote class build on transformers 5, and
    neither changes the math:

    - The remote config code reads ``rope_scaling["type"]`` when
      ``rope_scaling`` is not None, and transformers 5 fills ``rope_scaling``
      with ``{"rope_type": "default", ...}``. The config gets
      ``rope_scaling=None``, the value in config.json.
    - transformers 5 expects ``_tied_weights_keys`` to be a dict. The class
      gets the dict form of its list ``["lm_head.weight"]``.

    The model runs the eager attention path. Call it without a KV cache
    (``use_cache=False``).
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    with remote_modeling_code():
        cls = get_class_from_dynamic_module(
            "modeling_minicpm.MiniCPMForCausalLM", metadata_dir
        )
    overrides = {
        k: v
        for k, v in config_dict.items()
        if k not in ("architectures", "auto_map", "_name_or_path", "torch_dtype")
    }
    config = AutoConfig.from_pretrained(
        metadata_dir, trust_remote_code=True, **overrides
    )
    config.rope_scaling = None
    config._attn_implementation = "eager"
    tied_keys = cls._tied_weights_keys
    cls._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    try:
        model = cls(config)
    finally:
        cls._tied_weights_keys = tied_keys
    model.load_state_dict(state, strict=False)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    # Cast the parameters only. The rotary embedding builds its cos/sin buffers
    # in fp32, and they stay in fp32, as in a BF16 ``from_pretrained`` load.
    for param in model.parameters():
        param.data = param.data.to(dtype)
    return model.eval()


# =============================================================================
# Random-weight checkpoints
# =============================================================================


def config_with(**overrides) -> dict:
    """Return the pinned ``config.json`` with ``overrides`` applied."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(overrides)
    return config


def random_state(config_dict: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return a seeded random BF16 MiniCPM state dict with the HF tensor names.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The projections have a scale that keeps
    the activations near 1, and the embedding has a larger scale, which gives
    logits with clear margins through the tied LM head.
    """
    g = torch.Generator().manual_seed(seed)
    hidden = config_dict["hidden_size"]
    inter = config_dict["intermediate_size"]
    heads = config_dict["num_attention_heads"]
    kv_heads = config_dict["num_key_value_heads"]
    head_dim = hidden // heads

    def randn(*shape, std):
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def norm():
        return (1.0 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16)

    state = {
        "model.embed_tokens.weight": randn(config_dict["vocab_size"], hidden, std=0.2),
        "model.norm.weight": norm(),
    }
    proj_std = hidden**-0.5
    for i in range(config_dict["num_hidden_layers"]):
        p = f"model.layers.{i}"
        state[f"{p}.self_attn.q_proj.weight"] = randn(
            heads * head_dim, hidden, std=proj_std
        )
        state[f"{p}.self_attn.k_proj.weight"] = randn(
            kv_heads * head_dim, hidden, std=proj_std
        )
        state[f"{p}.self_attn.v_proj.weight"] = randn(
            kv_heads * head_dim, hidden, std=proj_std
        )
        state[f"{p}.self_attn.o_proj.weight"] = randn(
            hidden, heads * head_dim, std=proj_std
        )
        state[f"{p}.mlp.gate_proj.weight"] = randn(inter, hidden, std=proj_std)
        state[f"{p}.mlp.up_proj.weight"] = randn(inter, hidden, std=proj_std)
        state[f"{p}.mlp.down_proj.weight"] = randn(hidden, inter, std=inter**-0.5)
        state[f"{p}.input_layernorm.weight"] = norm()
        state[f"{p}.post_attention_layernorm.weight"] = norm()
    return state


def make_checkpoint(directory: str, config_dict: dict, seed: int = 42) -> str:
    """Save a random-weight MiniCPM checkpoint in the ``.bin`` format.

    The directory gets ``config.json``, one ``pytorch_model.bin`` (the format
    of the pinned checkpoint) and the remote config code of the pinned
    revision, so that vLLM loads it with ``trust_remote_code=True`` as it
    loads the real checkpoint.
    """
    torch.save(
        random_state(config_dict, seed), os.path.join(directory, "pytorch_model.bin")
    )
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    shutil.copy(os.path.join(metadata_path(), "configuration_minicpm.py"), directory)
    return directory


def make_tiny_checkpoint(directory: str, seed: int = 42) -> str:
    """Save the tiny 2-layer checkpoint (``TINY_OVERRIDES``)."""
    config = config_with(**TINY_OVERRIDES)
    # The tiny checkpoint ships only the remote config code.
    config["auto_map"] = {"AutoConfig": "configuration_minicpm.MiniCPMConfig"}
    return make_checkpoint(directory, config, seed)


def make_layer_checkpoint(directory: str, seed: int = 7) -> str:
    """Save the 1-layer checkpoint with the real layer geometry."""
    return make_checkpoint(directory, config_with(**LAYER_OVERRIDES), seed)


# =============================================================================
# Accuracy rule
# =============================================================================


def assert_within_bf16_error(
    name: str,
    got: torch.Tensor,
    fp32: torch.Tensor,
    bf16: torch.Tensor,
    ratio: float = 5.0,
    floor_fraction: float = 0.01,
) -> None:
    """Assert that ``got`` is as close to FP32 as a BF16 reference is.

    The L-inf error of ``got`` against the FP32 reference must be at most
    ``ratio`` times the L-inf error of the BF16 reference against FP32. That
    error has a floor of ``floor_fraction`` of the largest FP32 value, about
    one BF16 ULP at that scale, so that a BF16 reference that happens to be
    very close does not make the bound unreachable.
    """
    got = got.float()
    fp32 = fp32.float()
    assert got.shape == fp32.shape, f"{name}: shape {got.shape} vs {fp32.shape}"
    tgt_err = (got - fp32).abs().max().item()
    base_err = max(
        (bf16.float() - fp32).abs().max().item(),
        floor_fraction * fp32.abs().max().item(),
    )
    print(f"{name}: tgt_linf={tgt_err:.5f} base_linf={base_err:.5f}")
    assert tgt_err <= ratio * base_err, (
        f"{name}: the L-inf error {tgt_err:.5f} against FP32 is more than "
        f"{ratio}x the BF16 reference error {base_err:.5f}."
    )


# =============================================================================
# References of one layer
# =============================================================================


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    g = torch.Generator().manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, generator=g).to(torch.bfloat16)


def attention_goldens(checkpoint: str, total_len: int, n_samples: int) -> dict:
    """Run the reference causal attention of layer 0 over ``total_len`` tokens.

    Row t is the reference output of token t, which attends to tokens 0..t.
    """
    cfg = ref.load_reference_config(checkpoint)
    state = ref.load_checkpoint_state(checkpoint)
    prefix = f"model.layers.{LAYER_IDX}.self_attn"
    weights = [state[f"{prefix}.{n}_proj.weight"] for n in ("q", "k", "v", "o")]
    positions = torch.arange(total_len)
    out = {"fp32": [], "bf16": []}
    for s in range(n_samples):
        h = sample_hidden(s, total_len, cfg.hidden_size)[None]
        for key, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            o, _ = ref.attention_ref(
                h.to(dtype),
                *[w.to(dtype) for w in weights],
                positions,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            )
            out[key].append(o[0])
    return out


def mlp_goldens(checkpoint: str, inputs: list[torch.Tensor]) -> dict:
    """Run the reference MLP of layer 0 on each input."""
    state = ref.load_checkpoint_state(checkpoint)
    prefix = f"model.layers.{LAYER_IDX}.mlp"
    weights = [state[f"{prefix}.{n}_proj.weight"] for n in ("gate", "up", "down")]
    out = {"fp32": [], "bf16": []}
    for x in inputs:
        for key, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            out[key].append(ref.mlp_ref(x.to(dtype), *[w.to(dtype) for w in weights]))
    return out


# =============================================================================
# src/ modules on MPExecutor CPU ranks
# =============================================================================

# Worker environment of the two kernel paths in CPU mode. The NKI simulator
# needs a platform target.
NKI_SIMULATOR_ENV = {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"}
TORCH_FALLBACK_ENV = {"NKI_SIMULATOR": "0"}


def attention_mappings(layer_idx: int = LAYER_IDX) -> dict:
    prefix = f"model.layers.{layer_idx}.self_attn"
    return {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
    }


def mlp_mappings(layer_idx: int = LAYER_IDX) -> dict:
    prefix = f"model.layers.{layer_idx}.mlp"
    return {
        f"{n}_proj_weight": f"{prefix}.{n}_proj.weight" for n in ("gate", "up", "down")
    }


def _load_shards(checkpoint: str, module: nn.Module, mappings: dict) -> None:
    checkpoint_cls = src_module("bin_checkpoint").TorchBinCheckpoint
    shards = checkpoint_cls(checkpoint).load_sharded(
        dist.get_rank(), dist.get_world_size(), module, mappings, "cpu"
    )
    assert not shards.missing_keys, shards.missing_keys
    module.load_state_dict(shards.state_dict, strict=False, assign=True)


class _AttentionHarness(nn.Module):
    """Run the attention of one rank. Each rank gets the full input."""

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.attn = attn

    def forward(self, hidden_states, positions, cos, sin, attn_metadata):
        out = self.attn(hidden_states, positions, (cos, sin), attn_metadata)
        return out.reshape(-1, out.shape[-1])


def load_attention(
    checkpoint: str, num_blocks: int, worker_env: dict[str, str] | None = None
):
    """Load the layer-0 attention with its KV cache on one CPU rank.

    ``worker_env`` updates the environment of the worker process before the
    load. ``MPExecutor`` restores the environment at the next load, so the
    setting stays with this test.
    """
    if worker_env:
        os.environ.update(worker_env)
    cfg = src_config(read_raw_config(checkpoint))
    attn = src_module("model").MiniCPMAttention(cfg, layer_idx=LAYER_IDX)
    _load_shards(checkpoint, attn, attention_mappings())
    cache_shape = (
        num_blocks,
        attn.num_key_value_heads_per_rank,
        BLOCK_SIZE,
        cfg.head_dim,
    )
    attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    return _AttentionHarness(attn)


def load_mlp(checkpoint: str, worker_env: dict[str, str] | None = None):
    """Load the layer-0 MLP on one CPU rank."""
    if worker_env:
        os.environ.update(worker_env)
    cfg = src_config(read_raw_config(checkpoint))
    mlp = src_module("model").MiniCPMMLP(cfg)
    _load_shards(checkpoint, mlp, mlp_mappings())
    return mlp


def _prefill_metadata(
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    cached_seq_len: int | None = None,
) -> dict:
    """Metadata of one prefill step, as the model runner builds it.

    ``cached_seq_len`` selects the segmented prefill: the step is one chunk
    after ``cached_seq_len`` earlier tokens.
    """
    return {
        LAYER_NAME: {
            "max_query_len": slot_mapping.shape[0],
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": block_table,
            "max_blocks_per_seq": block_table.shape[1],
            "cached_seq_len": (
                None
                if cached_seq_len is None
                else torch.tensor([[cached_seq_len]], dtype=torch.int32)
            ),
            "kv_segment_size": None if cached_seq_len is None else SEGMENT_SIZE,
        }
    }


def _decode_metadata(slot: int, block_table: torch.Tensor) -> dict:
    return {
        LAYER_NAME: {
            "max_query_len": 1,
            "decode_token_threshold": 1,
            "slot_mapping": torch.tensor([slot], dtype=torch.long),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": block_table,
            "max_blocks_per_seq": block_table.shape[1],
        }
    }


def _rope_tables(checkpoint: str, positions: torch.Tensor):
    rotary = src_module("model").MiniCPMRotaryEmbedding(
        src_config(read_raw_config(checkpoint))
    )
    return rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)


def _collect_same(executor) -> torch.Tensor:
    """Collect one step. The all-reduce gives the same output on each rank."""
    outs = [torch.as_tensor(o) for o in executor.collect(timeout=COLLECT_TIMEOUT_S)]
    for rank in range(1, len(outs)):
        torch.testing.assert_close(outs[rank], outs[0], rtol=0, atol=0)
    return outs[0]


def run_attention(
    checkpoint: str,
    world_size: int,
    prefill_len: int,
    decode_steps: int,
    n_samples: int,
    nki_simulator: bool,
    segmented: bool = False,
):
    """Run a prefill, then ``decode_steps`` decode steps, for each sample.

    The prefill runs in one step, or with ``segmented`` in chunks of
    ``SEGMENT_SIZE`` tokens. Each chunk attends to the earlier chunks through
    the paged KV cache, and the last chunk is padded: a padding token has
    position 0 and the padding slot -1, which ``paged_slot_indices`` sends to
    the null block. The decode steps then read the KV cache that the prefill
    wrote. Sequence block i is cache block i + 1 (block 0 is the null block),
    so token t has the slot ``BLOCK_SIZE + t``.

    Returns:
        (prefill outputs, each [prefill_len, H]; decode outputs, each
        [decode_steps, H])
    """
    from vllm_neuron.utils.executor import MPExecutor

    seq_blocks = NUM_BLOCKS // 2
    total = prefill_len + decode_steps
    assert total <= seq_blocks * BLOCK_SIZE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_attention,
            checkpoint,
            NUM_BLOCKS,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    positions = torch.arange(total, dtype=torch.int32)
    cos, sin = _rope_tables(checkpoint, positions)
    block_table = torch.arange(1, 1 + seq_blocks, dtype=torch.int32)[None]
    slot_offset = (NULL_BLOCK + 1) * BLOCK_SIZE
    hidden_size = read_raw_config(checkpoint)["hidden_size"]
    chunk = SEGMENT_SIZE if segmented else prefill_len

    prefill_out, decode_out = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, hidden_size)
        rows = []
        for start in range(0, prefill_len, chunk):
            n = min(chunk, prefill_len - start)
            pad = chunk - n
            chunk_pos = torch.cat(
                [positions[start : start + n], torch.zeros(pad, dtype=torch.int32)]
            )
            chunk_cos, chunk_sin = _rope_tables(checkpoint, chunk_pos)
            chunk_h = torch.cat(
                [h[start : start + n], torch.zeros(pad, hidden_size, dtype=h.dtype)]
            )
            slots = torch.cat(
                [
                    slot_offset + torch.arange(start, start + n, dtype=torch.long),
                    torch.full((pad,), -1, dtype=torch.long),
                ]
            )
            executor.dispatch(
                chunk_h,
                chunk_pos,
                chunk_cos,
                chunk_sin,
                _prefill_metadata(
                    slots, block_table, cached_seq_len=start if segmented else None
                ),
            )
            rows.append(_collect_same(executor)[:n])
        prefill_out.append(torch.cat(rows, dim=0))

        steps = []
        for i in range(decode_steps):
            p = prefill_len + i
            executor.dispatch(
                h[p : p + 1],
                positions[p : p + 1],
                cos[p : p + 1],
                sin[p : p + 1],
                _decode_metadata(slot_offset + p, block_table),
            )
            steps.append(_collect_same(executor))
        decode_out.append(torch.cat(steps, dim=0))
    return prefill_out, decode_out


def run_mlp(
    checkpoint: str,
    world_size: int,
    inputs: list[torch.Tensor],
    nki_simulator: bool,
) -> list[torch.Tensor]:
    """Run the layer-0 MLP on each input. Return the all-reduced outputs."""
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_mlp,
            checkpoint,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    outputs = []
    for x in inputs:
        executor.dispatch(x)
        outputs.append(_collect_same(executor))
    return outputs
