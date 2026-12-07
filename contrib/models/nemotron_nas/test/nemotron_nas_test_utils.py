# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Nemotron-NAS (Llama-3.3-Nemotron-Super-49B-v1) tests.

- The pinned ``config.json`` of ``nvidia/Llama-3_3-Nemotron-Super-49B-v1``, so
  that the config, mapping and construction tests need no download.
- Checkpoint helpers that read the safetensors files directly with
  ``safe_open``. They do not import the code under ``src/``, so the tests use
  them as an independent source of the expected values.
- A random-weight tiny checkpoint that keeps the Nemotron-NAS layer kinds: an
  attention layer with 2 KV heads, a no-op attention layer and an attention
  layer with 1 KV head, each with its own MLP width, head_dim 128, Llama-3 RoPE
  scaling and an untied ``lm_head``.
- The tiny-model runner: the full ``src/`` model on ``MPExecutor`` CPU ranks,
  with a paged KV cache, for single-step prefill, segmented (chunked) prefill
  and decode steps.

Every function that a worker calls is a top-level function, and each test
gives it to ``MPExecutor`` through ``functools.partial``, so that the worker
pool can pickle it.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "nvidia/Llama-3_3-Nemotron-Super-49B-v1"
HF_REVISION = "387156d8d6868c19f3472fa607aa9bfc4f662333"
CHECKPOINT_ENV = "NEMOTRON_NAS_CHECKPOINT_DIR"
ARCHITECTURE = "DeciLMForCausalLM"

# The tensor-parallel degree and the LNC degree of the integration test. Each
# attention layer has 64 Q heads and 8 KV heads: TP 8 gives 8 Q heads and 1 KV
# head per rank. At LNC 2 a rank has 24 GiB of HBM, and the 99.7 GB of BF16
# weights give about 12.5 GB per rank.
DEVICE_TP = 8
DEVICE_LNC = 2

# =============================================================================
# The pinned config.json
# =============================================================================

# (n_heads_in_group, ffn_mult) of each of the 80 layers at HF_REVISION. None
# is a no-op attention block.
_PINNED_BLOCKS = (
    [(8, 2.625)]
    + [(8, 5.25)] * 5
    + [(None, 2.625)] * 2
    + [(8, 5.25)] * 3
    + [(None, 3.28125)]
    + [(8, 5.25)] * 30
    + [
        (None, 1.3125),
        (None, 2.625),
        (None, 2.625),
        (None, 1.3125),
        (None, 5.25),
        (None, 1.3125),
        (None, 2.625),
        (None, 1.3125),
        (None, 1.3125),
        (None, 1.3125),
        (8, 5.25),
        (None, 1.3125),
        (None, 1.0),
        (None, 1.0),
        (None, 1.3125),
        (None, 1.0),
        (None, 1.0),
        (None, 1.0),
        (None, 1.3125),
        (None, 1.3125),
        (None, 0.5),
        (None, 0.5),
        (None, 1.0),
        (None, 1.0),
        (None, 0.5),
        (None, 0.5),
        (None, 1.0),
        (None, 0.5),
        (None, 0.5),
    ]
    + [(8, 5.25)] * 9
)


def _block_config(n_heads_in_group: int | None, ffn_mult: float) -> dict:
    """Return one ``block_configs`` entry with every key of the checkpoint."""
    return {
        "attention": {
            "n_heads_in_group": n_heads_in_group,
            "no_op": n_heads_in_group is None,
            "num_sink_tokens": None,
            "replace_with_linear": False,
            "sparsify": None,
            "unshifted_sink": False,
            "use_prefill_window_in_sink_attention": False,
            "window_length": None,
        },
        "ffn": {
            "ffn_mult": ffn_mult,
            "no_op": False,
            "replace_with_linear": False,
            "sparsify": None,
        },
    }


# config.json of MODEL_ID at HF_REVISION, for the CPU tests that need the
# real geometry without a download.
PINNED_CONFIG = {
    "_name_or_path": "llama_nemotron_super",
    "architectures": [ARCHITECTURE],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_decilm.DeciLMConfig",
        "AutoModelForCausalLM": "modeling_decilm.DeciLMForCausalLM",
    },
    "block_configs": [_block_config(g, m) for g, m in _PINNED_BLOCKS],
    "bos_token_id": 128000,
    "eos_token_id": [128001, 128008, 128009],
    "hidden_act": "silu",
    "hidden_size": 8192,
    "initializer_range": 0.02,
    "intermediate_size": None,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "model_type": "nemotron-nas",
    "num_attention_heads": 64,
    "num_hidden_layers": 80,
    "num_key_value_heads": None,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "factor": 8.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3",
    },
    "rope_theta": 500000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.48.3",
    "use_cache": True,
    "vocab_size": 128256,
}

# The layers of PINNED_CONFIG with a no-op attention block.
NO_OP_ATTENTION_LAYERS = frozenset({6, 7, 11, *range(42, 52), *range(53, 71)})
NUM_ATTENTION_LAYERS = 49
# The tensors of the checkpoint (model.safetensors.index.json at HF_REVISION):
# 9 in each attention layer, 4 in each no-op attention layer, and the
# embedding, the final norm and the lm_head.
CHECKPOINT_TENSORS = 568
PINNED_INTERMEDIATE_SIZES = frozenset({2816, 5632, 7168, 14336, 17920, 28672})


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``NEMOTRON_NAS_CHECKPOINT_DIR`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace hub
    (about 100 GB). The download includes the ``*.py`` files of the checkpoint,
    because vLLM reads the config through them (``trust_remote_code``).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a directory with the checkpoint."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.py"],
    )


def load_config_dict(checkpoint: str) -> dict:
    """Return the raw ``config.json`` of the checkpoint."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def reference_intermediate_size(ffn_mult: float, hidden_size: int) -> int:
    """Return the MLP width with the formula of ``modeling_decilm.py``."""
    n = int(2 * ffn_mult * hidden_size / 3)
    return n if n % 256 == 0 else n + 256 - (n % 256)


def reference_layer_geometry(config: dict) -> list[dict]:
    """Return the attention and MLP geometry of each layer from ``block_configs``."""
    out = []
    for block in config["block_configs"]:
        attention = block["attention"]
        no_op = bool(attention.get("no_op", False))
        out.append(
            {
                "has_attention": not no_op,
                "num_kv_heads": (
                    None
                    if no_op
                    else config["num_attention_heads"] // attention["n_heads_in_group"]
                ),
                "intermediate_size": reference_intermediate_size(
                    block["ffn"]["ffn_mult"], config["hidden_size"]
                ),
            }
        )
    return out


def hf_tensor_names(config: dict) -> list[str]:
    """Return the HF tensor names of a checkpoint with this config."""
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for idx, layer in enumerate(reference_layer_geometry(config)):
        p = f"model.layers.{idx}"
        if layer["has_attention"]:
            names += [f"{p}.input_layernorm.weight"]
            names += [f"{p}.self_attn.{n}_proj.weight" for n in ("q", "k", "v", "o")]
        names += [f"{p}.post_attention_layernorm.weight"]
        names += [f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
    return names


def checkpoint_index(checkpoint: str) -> dict[str, str]:
    """Return the map from each checkpoint tensor name to its shard file."""
    index_path = Path(checkpoint) / "model.safetensors.index.json"
    with open(index_path) as f:
        return json.load(f)["weight_map"]


class CheckpointReader:
    """Read single tensors or tensor slices from the safetensors shards."""

    def __init__(self, checkpoint: str):
        self.checkpoint = Path(checkpoint)
        self.weight_map = checkpoint_index(checkpoint)
        self._handles = {}

    def _handle(self, key: str):
        from safetensors import safe_open

        filename = self.weight_map[key]
        if filename not in self._handles:
            self._handles[filename] = safe_open(
                str(self.checkpoint / filename), framework="pt"
            )
        return self._handles[filename]

    def get(self, key: str) -> torch.Tensor:
        """Return the full tensor ``key``."""
        return self._handle(key).get_tensor(key)

    def rows(self, key: str, start: int, end: int) -> torch.Tensor:
        """Return the rows ``[start, end)`` of the 2D tensor ``key``."""
        return self._handle(key).get_slice(key)[start:end]

    def cols(self, key: str, start: int, end: int) -> torch.Tensor:
        """Return the columns ``[start, end)`` of the 2D tensor ``key``."""
        return self._handle(key).get_slice(key)[:, start:end]


def expected_rank_shards(
    reader: CheckpointReader, config: dict, rank: int, world_size: int
) -> dict[str, torch.Tensor]:
    """Return the expected per-rank value of each model parameter.

    This function uses the HuggingFace weight layout ``[out, in]`` and these
    TP rules: the heads, the MLP intermediate dimension and the vocab are
    sharded, and a KV head is replicated on ``world_size // num_kv_heads``
    ranks. The model parameters keep the transposed layout ``[in, out]``.
    """
    hidden = config["hidden_size"]
    num_heads = config["num_attention_heads"]
    head_dim = hidden // num_heads
    vocab_per_rank = config["vocab_size"] // world_size
    heads_per_rank = num_heads // world_size

    out = {
        "model.embed_tokens.weight": reader.rows(
            "model.embed_tokens.weight",
            rank * vocab_per_rank,
            (rank + 1) * vocab_per_rank,
        ),
        "model.norm.weight": reader.get("model.norm.weight"),
        "lm_head.weight": reader.rows(
            "lm_head.weight", rank * vocab_per_rank, (rank + 1) * vocab_per_rank
        ),
    }
    for idx, layer in enumerate(reference_layer_geometry(config)):
        hf = f"model.layers.{idx}"
        if layer["has_attention"]:
            num_kv = layer["num_kv_heads"]
            kv_head = rank // (world_size // num_kv)
            kv_rows = (kv_head * head_dim, (kv_head + 1) * head_dim)
            q_rows = (
                rank * heads_per_rank * head_dim,
                (rank + 1) * heads_per_rank * head_dim,
            )
            q = reader.rows(f"{hf}.self_attn.q_proj.weight", *q_rows)
            k = reader.rows(f"{hf}.self_attn.k_proj.weight", *kv_rows)
            v = reader.rows(f"{hf}.self_attn.v_proj.weight", *kv_rows)
            out[f"{hf}.self_attn.qkv_proj_weight"] = torch.cat([q, k, v], dim=0).T
            out[f"{hf}.self_attn.o_proj_weight"] = reader.cols(
                f"{hf}.self_attn.o_proj.weight", *q_rows
            ).T
            out[f"{hf}.input_layernorm.weight"] = reader.get(
                f"{hf}.input_layernorm.weight"
            )
        per_rank = layer["intermediate_size"] // world_size
        ffn_rows = (rank * per_rank, (rank + 1) * per_rank)
        out[f"{hf}.post_attention_layernorm.weight"] = reader.get(
            f"{hf}.post_attention_layernorm.weight"
        )
        out[f"{hf}.mlp.gate_proj_weight"] = reader.rows(
            f"{hf}.mlp.gate_proj.weight", *ffn_rows
        ).T
        out[f"{hf}.mlp.up_proj_weight"] = reader.rows(
            f"{hf}.mlp.up_proj.weight", *ffn_rows
        ).T
        out[f"{hf}.mlp.down_proj_weight"] = reader.cols(
            f"{hf}.mlp.down_proj.weight", *ffn_rows
        ).T
    return out


# =============================================================================
# The tiny checkpoint
# =============================================================================

# Layer 0: 2 KV heads (1 per rank at TP 2). Layer 1: no-op attention. Layer 2:
# 1 KV head (replicated on both ranks at TP 2). head_dim is 128, as in the
# checkpoint. The MLP widths are 512, 1024 and 768. The RoPE scaling keeps the
# Llama-3 type with 64 original positions, so the prompts of the tests reach
# positions past it.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "nemotron-nas",
    "vocab_size": 512,
    "hidden_size": 512,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": None,
    "intermediate_size": None,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "rope_scaling": {
        "factor": 8.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 64,
        "rope_type": "llama3",
    },
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "block_configs": [
        _block_config(2, 1.5),
        _block_config(None, 3.0),
        _block_config(4, 2.0),
    ],
}
TINY_TP = 2
TINY_ATTENTION_LAYERS = (0, 2)


def make_tiny_checkpoint(directory: str, seed: int = 42, extra: dict | None = None):
    """Write a random BF16 checkpoint with the HF tensor names into ``directory``.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs.

    Args:
        directory: The output directory.
        seed: The seed of the random weights.
        extra: Extra tensors to write, by name (for the unused-tensor check).

    Returns:
        ``directory``.
    """
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    hidden = TINY_CONFIG["hidden_size"]
    head_dim = hidden // TINY_CONFIG["num_attention_heads"]
    vocab = TINY_CONFIG["vocab_size"]
    tensors = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden),
        "model.norm.weight": 1.0 + 0.1 * torch.randn(hidden),
        "lm_head.weight": torch.randn(vocab, hidden) * 0.05,
    }
    for idx, layer in enumerate(reference_layer_geometry(TINY_CONFIG)):
        p = f"model.layers.{idx}"
        inter = layer["intermediate_size"]
        if layer["has_attention"]:
            kv = layer["num_kv_heads"] * head_dim
            tensors[f"{p}.input_layernorm.weight"] = 1.0 + 0.1 * torch.randn(hidden)
            tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(hidden, hidden) * 0.05
            tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(kv, hidden) * 0.05
            tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(kv, hidden) * 0.05
            tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(hidden, hidden) * 0.05
        tensors[f"{p}.post_attention_layernorm.weight"] = 1.0 + 0.1 * torch.randn(
            hidden
        )
        tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn(inter, hidden) * 0.05
        tensors[f"{p}.mlp.up_proj.weight"] = torch.randn(inter, hidden) * 0.05
        tensors[f"{p}.mlp.down_proj.weight"] = torch.randn(hidden, inter) * 0.05
    tensors.update(extra or {})
    tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()}

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    with open(path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)
    with open(path / "config.json", "w") as f:
        json.dump(TINY_CONFIG, f)
    return directory


# =============================================================================
# The tiny model on MPExecutor CPU ranks
# =============================================================================

BLOCK_SIZE = 32
# The attention mask of the decode path needs num_blocks * BLOCK_SIZE to be a
# multiple of 128.
NUM_BLOCKS = 256
# Segmented prefill: the smallest KV segment size of the segmented-attention
# kernel. Each prefill chunk has this many tokens (padded), and the chunk
# attends to the earlier chunks through the KV cache.
SEGMENT_SIZE = 512
# The model runner keeps cache block 0 as a null block: padding tokens write
# their K/V there, and no sequence reads it. Sequence block i is cache block
# i + 1 in the segmented-prefill runner.
NULL_BLOCK = 0
PAD_SLOT_ID = -1
COLLECT_TIMEOUT_S = 1200.0


def tiny_model_load(checkpoint: str):
    """Load the full ``src/`` model on one CPU rank and bind its KV caches."""
    from _local_src import src_package

    with torch.device("meta"):
        model = src_package().DeciLMForCausalLM.from_configs(
            load_config_dict(checkpoint), None
        )
    model.load_weights(checkpoint, torch.device("cpu"), None)
    caches = {}
    for layer in model.get_kv_spec().layers:
        shape = (NUM_BLOCKS, layer.num_kv_heads, BLOCK_SIZE, layer.head_size)
        caches[layer.name] = [
            torch.zeros(shape, dtype=layer.dtype),
            torch.zeros(shape, dtype=layer.dtype),
        ]
    model.bind_kv_cache(caches)
    model.eval()
    return model


def layer_metadata(
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    cached_seq_len: int | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Return the attention metadata of every attention layer of the tiny model."""
    meta = {
        "block_table_tensor": block_table,
        "slot_mapping": slot_mapping,
        "max_query_len": max_query_len,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[-1],
        "decode_token_threshold": 1,
        "cached_seq_len": (
            None
            if cached_seq_len is None
            else torch.tensor([[cached_seq_len]], dtype=torch.int32)
        ),
        "kv_segment_size": kv_segment_size,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in TINY_ATTENTION_LAYERS}


def _collect_logits(executor) -> torch.Tensor:
    """Collect the logits of every rank, check that they agree, return rank 0."""
    outputs = [torch.as_tensor(o) for o in executor.collect(timeout=COLLECT_TIMEOUT_S)]
    for rank in range(1, len(outputs)):
        torch.testing.assert_close(outputs[rank], outputs[0], rtol=1e-3, atol=1e-3)
    return outputs[0].float()


def run_tiny_decode(
    executor,
    tokens: torch.Tensor,
    first_pos: int,
    block_table: torch.Tensor,
    slot_offset: int,
) -> list[torch.Tensor]:
    """Run one decode step per token, from position ``first_pos``.

    Returns:
        The logits row of each step, shape ``[vocab]``.
    """
    rows = []
    for step, token in enumerate(tokens):
        pos = first_pos + step
        executor.dispatch(
            token.view(1),
            torch.tensor([pos]),
            None,
            layer_metadata(1, torch.tensor([slot_offset + pos]), block_table),
            torch.tensor([0]),
        )
        rows.append(_collect_logits(executor)[0])
    return rows


def run_tiny_prefill(executor, prompt: torch.Tensor) -> torch.Tensor:
    """Prefill ``prompt`` in one step at slots ``0..T-1``. Return the last logits."""
    num_tokens = prompt.numel()
    executor.dispatch(
        prompt,
        torch.arange(num_tokens),
        None,
        layer_metadata(
            num_tokens,
            torch.arange(num_tokens),
            torch.arange(NUM_BLOCKS, dtype=torch.int32),
        ),
        torch.tensor([num_tokens - 1]),
    )
    return _collect_logits(executor)[0]


def run_tiny_segmented_prefill(executor, prompt: torch.Tensor) -> torch.Tensor:
    """Prefill ``prompt`` in chunks of ``SEGMENT_SIZE`` tokens through the cache.

    This is the segmented (chunked) prefill of the model runner: each chunk
    runs the ``kv_segment_size`` branch of ``forward_prefill`` with
    ``cached_seq_len`` set to the number of earlier tokens, and attends to the
    earlier chunks through the paged KV cache. The last chunk is padded to
    ``SEGMENT_SIZE`` tokens. A padding token has position 0 and the slot
    ``PAD_SLOT_ID`` (-1), as in the model runner. Sequence block i is cache
    block i + 1, so token t has slot ``BLOCK_SIZE + t``.

    Returns:
        The logits of the last prompt token.
    """
    block_table = segmented_block_table()
    slot_offset = (NULL_BLOCK + 1) * BLOCK_SIZE
    num_tokens = prompt.numel()
    logits = None
    for start in range(0, num_tokens, SEGMENT_SIZE):
        n = min(SEGMENT_SIZE, num_tokens - start)
        pad = SEGMENT_SIZE - n
        chunk_ids = torch.cat([prompt[start : start + n], torch.zeros(pad).long()])
        chunk_pos = torch.cat(
            [torch.arange(start, start + n), torch.zeros(pad, dtype=torch.long)]
        )
        slots = torch.cat(
            [
                slot_offset + torch.arange(start, start + n),
                torch.full((pad,), PAD_SLOT_ID, dtype=torch.long),
            ]
        )
        executor.dispatch(
            chunk_ids,
            chunk_pos,
            None,
            layer_metadata(
                SEGMENT_SIZE,
                slots,
                block_table,
                cached_seq_len=start,
                kv_segment_size=SEGMENT_SIZE,
            ),
            torch.tensor([n - 1]),
        )
        logits = _collect_logits(executor)[0]
    return logits


def segmented_block_table() -> torch.Tensor:
    """Return the block table of the segmented runner: cache blocks 1 to 128.

    128 blocks of 32 tokens are 4096 tokens, a multiple of 128.
    """
    return torch.arange(1, 1 + NUM_BLOCKS // 2, dtype=torch.int32)[None]
