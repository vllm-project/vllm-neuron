# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Step1 contrib tests.

The helpers give:
- The pinned checkpoint (``stepfun-ai/Step-Audio-EditX`` at a fixed revision)
  and its ``config.json``.
- A tiny random Step1 checkpoint in the layout of the published checkpoint,
  for the CPU tests of the full load and forward paths.
- An independent PyTorch transcription of the Hugging Face Step1 forward pass
  (``modeling_step1.py`` of the checkpoint: ``build_alibi_cache``,
  ``StepRMSNorm``, ``StepAttention`` and ``StepMLP``). It reads the checkpoint
  tensors directly and does not use the code in ``src/``, which the tests reach
  through ``_local_src``. The unit tests use it as the reference, so they run
  no remote code.
- Attention metadata builders, and picklable ``model_load`` functions and
  harness modules for ``MPExecutor``.

The checkpoint comes from the environment: ``STEP1_CHECKPOINT_PATH`` points at
a local copy of the pinned revision. Without it, the files come from the
Hugging Face Hub at the pinned revision.
"""

from __future__ import annotations

import json
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from _local_src import src_module

MODEL_ID = "stepfun-ai/Step-Audio-EditX"
HF_REVISION = "5fe2f8a05c2353301ad47d3c1747b262115da138"
ARCHITECTURE = "Step1ForCausalLM"
CHECKPOINT_ENV = "STEP1_CHECKPOINT_PATH"
# The LLM files of the checkpoint: the config, the remote code of the config
# and the model, the weights and the tokenizer. The repository also holds the
# audio decoder in CosyVoice-300M-25Hz/, which this model does not use.
CHECKPOINT_PATTERNS = ["*.json", "*.py", "*.safetensors", "tokenizer.model"]

BLOCK_SIZE = 32
COLLECT_TIMEOUT_S = 1800

# A tiny Step1 geometry: 12 heads of 64 dims on 2 KV heads, 2 layers. Twelve
# heads is not a power of two, so the slopes use both branches of the ALiBi
# slope formula, as the 48 heads of Step-Audio-EditX do. Every dimension
# divides by 4, so the same checkpoint loads at TP 1, 2 and 4. At TP 4 each KV
# head is on two ranks.
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "step1",
    "hidden_size": 768,
    "intermediate_size": 1024,
    "num_attention_heads": 12,
    "num_attention_groups": 2,
    "num_hidden_layers": 2,
    "max_seq_len": 4096,
    "vocab_size": 1024,
    "rms_norm_eps": 1e-5,
    "bos_token_id": 1,
    "eos_token_id": 3,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}


# =============================================================================
# Pinned checkpoint
# =============================================================================


def get_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint revision.

    ``STEP1_CHECKPOINT_PATH`` points at a checkpoint that is already on disk.
    Without it, download the LLM files of the pinned revision (about 7.1 GB,
    see ``CHECKPOINT_PATTERNS``) from the Hugging Face Hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path} has no config.json. Set the variable to "
                "a Step-Audio-EditX checkpoint directory."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def get_config_dict() -> dict:
    """Return ``config.json`` of the pinned checkpoint revision as a dict.

    Read it from ``STEP1_CHECKPOINT_PATH`` when the variable is set. Otherwise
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


def hf_config_object(config_dict: dict):
    """Return a ``PretrainedConfig`` with the fields of ``config_dict``.

    The Step1 config class is remote code of the checkpoint. A plain
    ``PretrainedConfig`` carries the same fields, so the tests need no remote
    code.
    """
    from transformers import PretrainedConfig

    fields = {k: v for k, v in config_dict.items() if k != "auto_map"}
    return PretrainedConfig(**fields)


# =============================================================================
# Tiny random checkpoint
# =============================================================================


def checkpoint_keys(num_layers: int) -> list[str]:
    """Return the tensor names of a Step1 checkpoint with ``num_layers`` layers."""
    keys = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys += [f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"]
        keys += [f"{p}.self_attn.{n}_proj.weight" for n in ("q", "k", "v", "o")]
        keys += [f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
    return keys


def write_tiny_checkpoint(path: str, seed: int = 0, **overrides) -> dict:
    """Write a tiny random Step1 checkpoint in the published layout.

    The layout is the one of ``model.safetensors.index.json`` of the pinned
    checkpoint: ``model.*`` tensors and an untied ``lm_head.weight``, each
    linear weight as ``[out_features, in_features]``, in bfloat16. The norm
    weights get random values around 1, so each norm weight counts.

    Args:
        path: The output directory.
        seed: The random seed of the values.
        **overrides: Fields that replace the ``TINY_CONFIG`` values.

    Returns:
        The config dict that was written.
    """
    from safetensors.torch import save_file

    config = {**TINY_CONFIG, **overrides}
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    heads = config["num_attention_heads"]
    groups = config["num_attention_groups"]
    head_dim = hidden // heads
    vocab = config["vocab_size"]
    shapes = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        shapes[f"{p}.input_layernorm.weight"] = (hidden,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{p}.self_attn.q_proj.weight"] = (heads * head_dim, hidden)
        shapes[f"{p}.self_attn.k_proj.weight"] = (groups * head_dim, hidden)
        shapes[f"{p}.self_attn.v_proj.weight"] = (groups * head_dim, hidden)
        shapes[f"{p}.self_attn.o_proj.weight"] = (hidden, heads * head_dim)
        shapes[f"{p}.mlp.gate_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.up_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.down_proj.weight"] = (hidden, inter)
    assert sorted(shapes) == sorted(checkpoint_keys(config["num_hidden_layers"]))

    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in sorted(shapes.items()):
        noise = torch.randn(shape, generator=generator)
        if name.endswith("norm.weight"):
            value = 1.0 + 0.1 * noise
        elif name == "model.embed_tokens.weight":
            value = 0.5 * noise
        else:
            value = 0.05 * noise
        state[name] = value.to(torch.bfloat16).contiguous()

    os.makedirs(path, exist_ok=True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({**config, "torch_dtype": "bfloat16"}, f, indent=1)
    return config


def read_checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of ``model.safetensors`` in the checkpoint."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint, "model.safetensors"))


# =============================================================================
# Independent reference (a transcription of the HF modeling_step1.py)
# =============================================================================


def reference_alibi_slopes(n_heads: int) -> torch.Tensor:
    """Return the slopes of ``build_alibi_cache`` in the HF Step1 code."""
    n = 2 ** math.floor(math.log2(n_heads))
    m0 = 2.0 ** (-8.0 / n)
    slopes = torch.pow(m0, torch.arange(1, n + 1))
    if n < n_heads:
        m1 = 2.0 ** (-4.0 / n)
        extra = torch.pow(m1, torch.arange(1, 1 + 2 * (n_heads - n), 2))
        slopes = torch.cat([slopes, extra])
    return slopes


def reference_alibi_bias(length: int, n_heads: int, dtype: torch.dtype) -> torch.Tensor:
    """Return the HF ``build_alibi_cache`` bias ``[n_heads, length, length]``.

    Row ``i`` and column ``j`` hold ``-slope * sqrt(i - j)`` for ``j <= i``
    and ``-inf`` above the diagonal.
    """
    slopes = reference_alibi_slopes(n_heads)
    tril = torch.tril(torch.ones(1, 1, length, length))
    bias_rows = torch.arange(length).view(1, -1)
    bias_cols = torch.arange(length).view(-1, 1)
    bias = -torch.sqrt(bias_cols - bias_rows)
    bias = bias.view(1, length, length) * slopes.view(-1, 1, 1)
    bias = bias.masked_fill(tril == 0, float("-inf"))
    return bias.type(dtype)[0]


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float):
    """The HF ``StepRMSNorm``: the variance in FP32, the scale in the input dtype."""
    var = x.float().pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps).to(x.dtype)
    return x * weight


@torch.no_grad()
def reference_logits(
    tensors: dict[str, torch.Tensor],
    config: dict,
    token_ids: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Run the HF Step1 forward pass on one sequence. Return FP32 logits.

    The computation is that of ``Step1ForCausalLM`` in ``modeling_step1.py``
    without a KV cache: each row ``t`` of the result is the next-token logits
    of position ``t``. The attention is the fallback branch of the HF
    ``StepAttention`` (SDPA with the ALiBi bias as a float mask, the bias in
    the compute dtype).

    Args:
        tensors: The checkpoint tensors (``read_checkpoint_tensors``).
        config: The checkpoint config dict.
        token_ids: ``[T]`` token ids.
        dtype: The compute dtype (``torch.float32`` or ``torch.bfloat16``).

    Returns:
        ``[T, vocab_size]`` logits in FP32.
    """
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    groups = config["num_attention_groups"]
    head_dim = hidden // heads
    eps = config["rms_norm_eps"]
    w = {k: v.to(dtype) for k, v in tensors.items()}

    x = w["model.embed_tokens.weight"][token_ids]  # [T, H]
    length = x.shape[0]
    bias = reference_alibi_bias(length, heads, dtype).unsqueeze(0)  # [1, h, T, T]
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        h = _reference_rms_norm(x, w[f"{p}.input_layernorm.weight"], eps)
        q = h @ w[f"{p}.self_attn.q_proj.weight"].T
        k = h @ w[f"{p}.self_attn.k_proj.weight"].T
        v = h @ w[f"{p}.self_attn.v_proj.weight"].T
        q = q.view(length, heads, head_dim).transpose(0, 1)
        k = k.view(length, groups, head_dim).repeat_interleave(heads // groups, dim=1)
        v = v.view(length, groups, head_dim).repeat_interleave(heads // groups, dim=1)
        k, v = k.transpose(0, 1), v.transpose(0, 1)
        attn = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attn_mask=bias
        )[0]
        attn = attn.transpose(0, 1).reshape(length, heads * head_dim)
        x = x + attn @ w[f"{p}.self_attn.o_proj.weight"].T

        h = _reference_rms_norm(x, w[f"{p}.post_attention_layernorm.weight"], eps)
        gate = h @ w[f"{p}.mlp.gate_proj.weight"].T
        up = h @ w[f"{p}.mlp.up_proj.weight"].T
        x = x + (F.silu(gate) * up) @ w[f"{p}.mlp.down_proj.weight"].T

    x = _reference_rms_norm(x, w["model.norm.weight"], eps)
    return (x @ w["lm_head.weight"].T).float()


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


def make_model(config_dict: dict) -> nn.Module:
    """Make the Step1 model of ``src/`` through the factory, with no sampler.

    The model is built on the meta device, as the Neuron model runner does,
    so ``load_weights`` must place every parameter and buffer.
    """
    from vllm_neuron.model.neuron_config import NeuronConfig

    factory = src_module("factory").Step1ForCausalLM
    with torch.device("meta"):
        return factory.from_configs(
            hf_config_object(config_dict),
            NeuronConfig(on_device_sampling_config=None),
        )


class LoadReport(nn.Module):
    """Return the counts of the load check of one rank as a tensor."""

    def __init__(self, report: torch.Tensor):
        super().__init__()
        self.report = report

    def forward(self, _unused):
        return self.report


def check_loaded_model(model: nn.Module, raw: dict, config: dict) -> torch.Tensor:
    """Check every loaded parameter of one rank against the raw checkpoint.

    The expected slices come from the raw HF tensors with explicit indices:
    Q head ``h`` reads KV head ``h // (heads // groups)``. They do not use the
    loader transforms of ``src/model.py``.

    Returns:
        ``[number of parameters, number of mapped checkpoint keys]``.

    Raises:
        AssertionError: If a mapping, a dtype or a value is wrong.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    params = dict(model.named_parameters())
    mappings = model.checkpoint_mappings(config["num_hidden_layers"])
    covered = set()
    for name in params:
        keys = mappings.get(name, name)
        covered.update([keys] if isinstance(keys, str) else keys)
    assert covered == set(raw), sorted(covered ^ set(raw))[:5]
    for name, value in params.items():
        assert not value.is_meta, f"rank {rank}: {name} is on the meta device"
        assert value.dtype == torch.bfloat16, f"rank {rank}: {name} is {value.dtype}"
        assert torch.isfinite(value.float()).all(), f"rank {rank}: {name} is not set"
    for name, buf in model.named_buffers():
        assert not buf.is_meta, f"rank {rank}: buffer {name} is on the meta device"

    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    groups = config["num_attention_groups"]
    head_dim = hidden // heads
    heads_r = heads // world_size
    q_cols = heads_r * head_dim
    kv_heads_r = max(groups // world_size, 1)
    first_kv = (rank * heads_r) // (heads // groups)
    inter = config["intermediate_size"] // world_size
    vocab = config["vocab_size"] // world_size

    def eq(name, expected):
        actual = params[name].detach()
        expected = expected.to(torch.bfloat16)
        assert actual.shape == expected.shape, f"rank {rank}: {name} {actual.shape}"
        assert torch.equal(actual, expected), f"rank {rank}: {name} differs"

    rows = slice(rank * vocab, (rank + 1) * vocab)
    eq("model.embed_tokens.weight", raw["model.embed_tokens.weight"][rows])
    eq("lm_head.weight", raw["lm_head.weight"][rows])
    eq("model.norm.weight", raw["model.norm.weight"])
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        q = raw[f"{p}.self_attn.q_proj.weight"][rank * q_cols : (rank + 1) * q_cols]
        kv = slice(first_kv * head_dim, (first_kv + kv_heads_r) * head_dim)
        k = raw[f"{p}.self_attn.k_proj.weight"][kv]
        v = raw[f"{p}.self_attn.v_proj.weight"][kv]
        eq(f"{p}.self_attn.qkv_proj_weight", torch.cat([q, k, v]).T)
        o = raw[f"{p}.self_attn.o_proj.weight"][:, rank * q_cols : (rank + 1) * q_cols]
        eq(f"{p}.self_attn.o_proj_weight", o.T)
        cols = slice(rank * inter, (rank + 1) * inter)
        eq(f"{p}.mlp.gate_proj_weight", raw[f"{p}.mlp.gate_proj.weight"][cols].T)
        eq(f"{p}.mlp.up_proj_weight", raw[f"{p}.mlp.up_proj.weight"][cols].T)
        eq(f"{p}.mlp.down_proj_weight", raw[f"{p}.mlp.down_proj.weight"][:, cols].T)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            eq(f"{p}.{norm}.weight", raw[f"{p}.{norm}.weight"])

    # The ALiBi slopes of the Q heads of this rank, from the HF formula.
    slopes = reference_alibi_slopes(heads)[rank * heads_r : (rank + 1) * heads_r]
    torch.testing.assert_close(
        model.model.alibi_slopes.float(), slopes.float(), rtol=1e-6, atol=0
    )
    return torch.tensor([len(params), len(covered)])


def check_kv_spec(model: nn.Module, config: dict) -> None:
    """Check the KV cache spec of one rank and the ``bind_kv_cache`` guard.

    Each layer has one full-attention cache entry with the KV heads of the rank
    (one replicated KV head when TP is larger than the KV head count).

    Raises:
        AssertionError: If the spec or the guard is wrong.
    """
    world_size = dist.get_world_size()
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    kv_heads_r = max(config["num_attention_groups"] // world_size, 1)
    spec = model.get_kv_spec()
    names = [layer.name for layer in spec.layers]
    assert names == [
        f"layers.{i}.self_attn" for i in range(config["num_hidden_layers"])
    ], names
    for layer in spec.layers:
        assert layer.num_kv_heads == kv_heads_r, layer
        assert layer.head_size == head_dim, layer
        assert layer.dtype == torch.bfloat16, layer
        assert layer.sliding_window_size is None and layer.chunk_size is None, layer
    try:
        model.bind_kv_cache({})
    except RuntimeError as e:
        assert "layers.0.self_attn" in str(e), e
    else:
        raise AssertionError("bind_kv_cache accepted a cache with no layers")


def load_and_check_model(checkpoint: str, config_dict: dict) -> nn.Module:
    """model_load for MPExecutor: load the model and check every parameter."""
    model = make_model(config_dict)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    report = check_loaded_model(model, read_checkpoint_tensors(checkpoint), config_dict)
    check_kv_spec(model, config_dict)
    return LoadReport(report)


class TinyEngine(nn.Module):
    """Run sequences through prefill and decode steps, as the model runner does.

    Sequence ``s`` uses the cache blocks ``blocks[s]``. Block 0 is the null
    block of the KV cache, so no sequence uses it.

    ``forward(prompt_ids, prompt_lens, decode_ids, prefill_pad, decode_pad_rows)``,
    where ``prompt_ids`` holds the prompts one after the other and
    ``prompt_lens`` their lengths:
    - Prefill each prompt in its own step (the scheduler runs one prefill at a
      time). ``prefill_pad`` extra tokens follow the prompt with the pad slot
      -1 and the last position, as a bucket-padded prefill has.
    - Then decode all sequences together, one token per step: step ``j``
      feeds ``decode_ids[s, j]`` to sequence ``s``. ``decode_pad_rows`` extra
      batch rows follow the sequences with the slot -1, position 0 and a block
      table of -1, as a padded decode batch has.

    It returns the logits of all prompt positions (the prompts one after the
    other), the logits of each decode step (``[steps * sequences, vocab]``,
    step-major), and the K and V caches of the first layer.
    """

    def __init__(self, model: nn.Module, num_blocks: int, blocks: list[list[int]]):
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

    def _table(self) -> torch.Tensor:
        width = max(len(b) for b in self.blocks)
        rows = [b + [-1] * (width - len(b)) for b in self.blocks]
        return torch.tensor(rows, dtype=torch.int32)

    def forward(
        self,
        prompt_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        decode_ids: torch.Tensor,
        prefill_pad: int,
        decode_pad_rows: int,
    ):
        table = self._table()
        prompt_lens = [int(n) for n in prompt_lens.tolist()]
        prefill_logits = []
        for s, ids in enumerate(torch.split(prompt_ids, prompt_lens)):
            T = ids.shape[0]
            slots = sequence_slots(self.blocks[s], 0, T)
            positions = torch.arange(T, dtype=torch.int32)
            if prefill_pad:
                ids = torch.cat([ids, torch.zeros(prefill_pad, dtype=ids.dtype)])
                positions = torch.cat(
                    [positions, torch.full((prefill_pad,), T - 1, dtype=torch.int32)]
                )
                slots = torch.cat([slots, torch.full((prefill_pad,), -1)])
            meta = attn_metadata(
                self.layer_names, ids.shape[0], slots, table[s : s + 1]
            )
            prefill_logits.append(
                self.model(
                    input_ids=ids,
                    positions=positions,
                    attn_metadata=meta,
                    sampling_positions=torch.arange(T, dtype=torch.int64),
                )
            )

        n_seq, steps = decode_ids.shape
        pad_table = torch.full((decode_pad_rows, table.shape[1]), -1, dtype=torch.int32)
        decode_table = torch.cat([table, pad_table])
        decode_logits = []
        for step in range(steps):
            pos = [prompt_lens[s] + step for s in range(n_seq)]
            ids = torch.cat(
                [
                    decode_ids[:, step],
                    torch.zeros(decode_pad_rows, dtype=decode_ids.dtype),
                ]
            )
            positions = torch.tensor(pos + [0] * decode_pad_rows, dtype=torch.int32)
            slots = torch.cat(
                [sequence_slots(self.blocks[s], pos[s], 1) for s in range(n_seq)]
                + [torch.full((decode_pad_rows,), -1)]
            )
            meta = attn_metadata(self.layer_names, 1, slots, decode_table)
            logits = self.model(
                input_ids=ids,
                positions=positions,
                attn_metadata=meta,
                sampling_positions=torch.arange(n_seq + decode_pad_rows),
            )
            decode_logits.append(logits[:n_seq])

        k_cache, v_cache = self.caches[self.layer_names[0]]
        return (
            torch.cat(prefill_logits).float(),
            torch.cat(decode_logits).float(),
            k_cache.clone(),
            v_cache.clone(),
        )


def load_tiny_engine(
    checkpoint: str, config_dict: dict, num_blocks: int, blocks: list[list[int]]
) -> nn.Module:
    """model_load for MPExecutor: the full model with logits output (no sampler)."""
    assert dist.is_initialized()
    model = make_model(config_dict)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return TinyEngine(model, num_blocks, blocks)
