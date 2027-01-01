# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiMo-V2-Flash tests.

* ``PUBLISHED_CONFIG``: the architecture fields of the ``config.json`` of
  ``XiaomiMiMo/MiMo-V2-Flash`` at the pinned revision, so the config tests run
  without a download.
* ``TINY_CONFIG`` and ``write_tiny_checkpoint``: a seeded 3-layer checkpoint in
  the layout of the published one: FP8 e4m3 weights with fp32
  ``weight_scale_inv`` block scales, q/k/v_proj quantized in one chunk for
  each KV head of the full layers (so the full-layer ``k_proj`` has a scale
  grid for each chunk), bf16 ``o_proj``, sinks and router weights, an fp32
  router correction bias, and one multi-token-prediction tensor that the
  model does not use.
* ``reference_dequant`` and ``load_hf_fp8_reference``: the transformers
  ``MiMoV2FlashForCausalLM`` of an FP8 checkpoint, dequantized on the host CPU
  without ``accelerate``. ``SingleLoadReference`` loads it one time in fp32 and
  casts that copy for the bf16 pass. The integration test uses these.
* ``ThreadGroup`` and ``run_ranks``: the collectives of a TP group of threads.
* ``make_kv_caches``, ``make_metadata`` and ``run_prefill_then_decode``: a
  paged KV cache and the attention metadata built by hand, so that the CPU
  tests can run the model without the vLLM runner.

The reference weights come from the transformers modules and from
``reference_dequant``, never from the loaders in ``src/``.
"""

import copy
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

ARCHITECTURE = "MiMoV2FlashForCausalLM"
MODEL_ID = "XiaomiMiMo/MiMo-V2-Flash"
FP8_BLOCK = 128
FP8_MAX = 448.0

_NUM_LAYERS = 48
# Layer 0 and every sixth layer use full attention; the others use the window.
_HYBRID = [0 if (i == 0 or (i + 1) % 6 == 0) else 1 for i in range(_NUM_LAYERS)]

#: The architecture fields of config.json of XiaomiMiMo/MiMo-V2-Flash.
PUBLISHED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "mimo_v2_flash",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "packed_modules_mapping": {},
        "quant_method": "fp8",
        "ignored_layers": [
            f"model.layers.{i}.self_attn.o_proj" for i in range(_NUM_LAYERS)
        ]
        + ["model.decoder.self_attn.o_proj"],
        "weight_block_size": [128, 128],
    },
    "attention_dropout": 0.0,
    "attention_value_scale": 0.707,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 16384,
    "max_position_embeddings": 262144,
    "num_attention_heads": 64,
    "head_dim": 192,
    "num_hidden_layers": _NUM_LAYERS,
    "num_key_value_heads": 4,
    "layernorm_epsilon": 1e-05,
    "rope_theta": 5000000,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "vocab_size": 152576,
    "partial_rotary_factor": 0.334,
    "sliding_window": 128,
    "swa_rope_theta": 10000,
    "attention_bias": False,
    "v_head_dim": 128,
    "hybrid_layer_pattern": _HYBRID,
    "add_swa_attention_sink_bias": True,
    "add_full_attention_sink_bias": False,
    "sliding_window_size": 128,
    "attention_chunk_size": 128,
    "moe_layer_freq": [0] + [1] * (_NUM_LAYERS - 1),
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "n_shared_experts": None,
    "num_experts_per_tok": 8,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "routed_scaling_factor": None,
    "swa_num_attention_heads": 64,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 192,
    "swa_v_head_dim": 128,
}

#: A 3-layer config with the published structure: a full-attention dense
#: layer, then two sliding-window MoE layers. head_dim 192 with 64 rotary
#: channels, v_head_dim 128, 2 KV heads in the full layer and 4 in the
#: sliding layers, top-2 of 8 experts.
TINY_CONFIG = {
    **{
        k: PUBLISHED_CONFIG[k]
        for k in (
            "architectures",
            "model_type",
            "attention_value_scale",
            "hidden_act",
            "head_dim",
            "v_head_dim",
            "partial_rotary_factor",
            "attention_bias",
            "add_swa_attention_sink_bias",
            "add_full_attention_sink_bias",
            "norm_topk_prob",
            "scoring_func",
            "n_group",
            "topk_group",
            "topk_method",
            "routed_scaling_factor",
            "n_shared_experts",
            "tie_word_embeddings",
            "torch_dtype",
        )
    },
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
    },
    "hidden_size": 256,
    "intermediate_size": 256,
    "max_position_embeddings": 4096,
    "num_attention_heads": 4,
    "num_hidden_layers": 3,
    "num_key_value_heads": 2,
    "layernorm_epsilon": 1e-5,
    "rope_theta": 5000000,
    "vocab_size": 512,
    "sliding_window": 8,
    "swa_rope_theta": 10000,
    "moe_intermediate_size": 128,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 4,
    "swa_head_dim": 192,
    "swa_v_head_dim": 128,
    "hybrid_layer_pattern": [0, 1, 1],
    "moe_layer_freq": [0, 1, 1],
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def _block_scales(rows: int) -> int:
    return -(-rows // FP8_BLOCK)


def quantize_fp8_block(
    w: torch.Tensor, chunks: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight to FP8 e4m3 with one fp32 scale for each block.

    With ``chunks > 1`` the rows split into ``chunks`` equal chunks, and each
    chunk has its own grid of 128-row blocks; the last block of a chunk can be
    shorter. Returns the FP8 weight and the ``weight_scale_inv`` grid (the
    factor that dequantization multiplies by).
    """
    rows, cols = w.shape
    chunk_rows = rows // chunks
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    scales = []
    for c in range(chunks):
        for b in range(_block_scales(chunk_rows)):
            r0 = c * chunk_rows + b * FP8_BLOCK
            r1 = min(r0 + FP8_BLOCK, (c + 1) * chunk_rows)
            row = []
            for j in range(_block_scales(cols)):
                block = w[r0:r1, j * FP8_BLOCK : (j + 1) * FP8_BLOCK].float()
                s = block.abs().max().clamp(min=1e-12) / FP8_MAX
                q[r0:r1, j * FP8_BLOCK : (j + 1) * FP8_BLOCK] = (block / s).to(
                    torch.float8_e4m3fn
                )
                row.append(s)
            scales.append(torch.stack(row))
    return q, torch.stack(scales).float()


def reference_dequant(
    w: torch.Tensor, s: torch.Tensor, dtype: torch.dtype, chunks: int
) -> torch.Tensor:
    """Dequantize one full FP8 weight as ``(fp8.float() * scale).to(dtype)``.

    This is the math of the transformers FP8 dequantization. The scale of each
    row comes from a continuous grid of 128-row blocks, or, when the scale has
    ``chunks`` grids, from the grid of the row's chunk. The transformers
    function derives the block height from the grid shape, which is correct
    for a continuous grid only.
    """
    rows, cols = w.shape
    if s.shape[0] == _block_scales(rows):
        row_index = torch.arange(rows) // FP8_BLOCK
    else:
        chunk_rows = rows // chunks
        per_chunk = _block_scales(chunk_rows)
        if rows % chunks or s.shape[0] != chunks * per_chunk:
            raise ValueError(
                f"Unknown scale grid {tuple(s.shape)} for {tuple(w.shape)}."
            )
        r = torch.arange(rows)
        row_index = (r // chunk_rows) * per_chunk + (r % chunk_rows) // FP8_BLOCK
    if s.shape[1] != _block_scales(cols):
        raise ValueError(f"Unknown scale grid {tuple(s.shape)} for {tuple(w.shape)}.")
    col_index = torch.arange(cols) // FP8_BLOCK
    scale = s.float()[row_index][:, col_index]
    return (w.float() * scale).to(dtype)


def tiny_state_dict(seed: int = 42) -> dict[str, torch.Tensor]:
    """Return a seeded state dict of ``TINY_CONFIG`` in the published layout."""
    gen = torch.Generator().manual_seed(seed)
    c = TINY_CONFIG
    h, d, dv = c["hidden_size"], c["head_dim"], c["v_head_dim"]
    n_heads = c["num_attention_heads"]
    chunks = c["num_key_value_heads"]
    sd: dict[str, torch.Tensor] = {}

    def randn(*shape, scale=0.05):
        return torch.randn(*shape, generator=gen) * scale

    def linear(name, out_f, in_f, quantize=True, n_chunks=1):
        w = randn(out_f, in_f)
        if quantize:
            q, s = quantize_fp8_block(w, n_chunks)
            sd[f"{name}.weight"] = q
            sd[f"{name}.weight_scale_inv"] = s
        else:
            sd[f"{name}.weight"] = w.to(torch.bfloat16)

    sd["model.embed_tokens.weight"] = randn(c["vocab_size"], h, scale=1.0).to(
        torch.bfloat16
    )
    sd["lm_head.weight"] = randn(c["vocab_size"], h).to(torch.bfloat16)
    sd["model.norm.weight"] = (1 + randn(h, scale=0.1)).to(torch.bfloat16)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}"
        swa = c["hybrid_layer_pattern"][i] == 1
        n_kv = c["swa_num_key_value_heads"] if swa else c["num_key_value_heads"]
        for norm in ("input_layernorm", "post_attention_layernorm"):
            sd[f"{p}.{norm}.weight"] = (1 + randn(h, scale=0.1)).to(torch.bfloat16)
        a = f"{p}.self_attn"
        linear(f"{a}.q_proj", n_heads * d, h, n_chunks=chunks)
        linear(f"{a}.k_proj", n_kv * d, h, n_chunks=chunks)
        linear(f"{a}.v_proj", n_kv * dv, h, n_chunks=chunks)
        linear(f"{a}.o_proj", h, n_heads * dv, quantize=False)
        if swa:
            sd[f"{a}.attention_sink_bias"] = randn(n_heads, scale=1.0).to(
                torch.bfloat16
            )
        m = f"{p}.mlp"
        if c["moe_layer_freq"][i] == 1:
            n_e, inter = c["n_routed_experts"], c["moe_intermediate_size"]
            sd[f"{m}.gate.weight"] = randn(n_e, h, scale=1.0).to(torch.bfloat16)
            sd[f"{m}.gate.e_score_correction_bias"] = randn(n_e, scale=0.1)
            for e in range(n_e):
                linear(f"{m}.experts.{e}.gate_proj", inter, h)
                linear(f"{m}.experts.{e}.up_proj", inter, h)
                linear(f"{m}.experts.{e}.down_proj", h, inter)
        else:
            inter = c["intermediate_size"]
            linear(f"{m}.gate_proj", inter, h)
            linear(f"{m}.up_proj", inter, h)
            linear(f"{m}.down_proj", h, inter)
    # The checkpoint also holds multi-token-prediction modules. The model and
    # the transformers class do not use them.
    sd["model.mtp.layers.0.enorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    return sd


def write_tiny_checkpoint(path: str, seed: int = 42) -> str:
    """Write the tiny checkpoint (two shards and an index) into ``path``."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    sd = tiny_state_dict(seed)
    names = sorted(sd)
    half = len(names) // 2
    shards = {
        "model-00001-of-00002.safetensors": names[:half],
        "model-00002-of-00002.safetensors": names[half:],
    }
    weight_map = {}
    for fname, keys in shards.items():
        save_file(
            {k: sd[k].contiguous() for k in keys},
            os.path.join(path, fname),
            metadata={"format": "pt"},
        )
        weight_map.update({k: fname for k in keys})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(TINY_CONFIG, f, indent=2)
    return path


def read_tensor(checkpoint_dir: str, name: str) -> torch.Tensor:
    """Read one tensor of a sharded safetensors checkpoint."""
    from safetensors import safe_open

    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    with safe_open(os.path.join(checkpoint_dir, weight_map[name]), "pt") as f:
        return f.get_tensor(name)


def dequantized_weight(
    checkpoint_dir: str, prefix: str, dtype: torch.dtype, chunks: int
) -> torch.Tensor:
    """Return ``<prefix>.weight`` of a checkpoint, dequantized if it is FP8."""
    w = read_tensor(checkpoint_dir, f"{prefix}.weight")
    try:
        s = read_tensor(checkpoint_dir, f"{prefix}.weight_scale_inv")
    except KeyError:
        return w.to(dtype)
    return reference_dequant(w, s, dtype, chunks)


_ATTENTION_SCALE = re.compile(
    r"^model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.weight_scale_inv$"
)
_DENSE_SCALE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight_scale_inv$"
)
_EXPERT_SCALE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj"
    r"\.weight_scale_inv$"
)


def _scaled_region(params: dict, scale_key: str, intermediate: int) -> torch.Tensor:
    """Return the region of a transformers parameter that ``scale_key`` scales.

    transformers keeps each attention projection and the dense MLP under the
    checkpoint name. It stacks the experts of a layer into ``gate_up_proj``
    ([experts, 2 x intermediate, hidden], the gate rows first) and
    ``down_proj`` ([experts, hidden, intermediate]).
    """
    match = _ATTENTION_SCALE.match(scale_key) or _DENSE_SCALE.match(scale_key)
    if match:
        return params[scale_key[: -len("_scale_inv")]].data
    match = _EXPERT_SCALE.match(scale_key)
    if match:
        layer, expert, proj = match.groups()
        experts = f"model.layers.{layer}.mlp.experts"
        if proj == "down":
            return params[f"{experts}.down_proj"].data[int(expert)]
        gate_up = params[f"{experts}.gate_up_proj"].data[int(expert)]
        return gate_up[:intermediate] if proj == "gate" else gate_up[intermediate:]
    raise ValueError(f"No transformers parameter for the FP8 scale {scale_key!r}.")


def load_hf_fp8_reference(checkpoint_dir: str, config, dtype: torch.dtype):
    """Load the transformers MiMoV2FlashForCausalLM of an FP8 checkpoint on CPU.

    The transformers FP8 loader needs ``accelerate``, which the vLLM Neuron
    image does not install, and it derives the block height from the shape of
    the scale grid, which is wrong for the full-layer ``k_proj`` (one grid for
    each KV-head chunk). This loader does the dequantization without it, in
    two steps:

    1. It loads the checkpoint with ``quantization_config`` removed from a copy
       of ``config``. transformers builds the plain modules, converts the keys
       as usual and casts each FP8 weight to ``dtype`` without its scale. The
       cast is exact: every e4m3 value is also an fp32 and a bf16 value.
    2. It reads each ``weight_scale_inv`` and replaces the matching region with
       ``reference_dequant`` of that region and the scale.

    The model uses eager attention, the attention of transformers that applies
    the sinks (the class does not support SDPA).

    Args:
        checkpoint_dir: Local directory of the FP8 checkpoint.
        config: The transformers ``MiMoV2FlashConfig`` of the reference. The
            loader changes only a copy.
        dtype: The dtype to load the model in.

    Returns:
        The model in eval mode.
    """
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    plain = copy.deepcopy(config)
    if hasattr(plain, "quantization_config"):
        del plain.quantization_config
    plain._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        config=plain,
        dtype=dtype,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    if type(model).__module__.split(".")[1] != "models":
        raise RuntimeError(
            f"The reference class {type(model).__module__} is not the "
            "transformers class. Use a transformers version with MiMo-V2-Flash."
        )

    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    scales_by_file = defaultdict(list)
    for key, filename in weight_map.items():
        if key.endswith(".weight_scale_inv") and not key.startswith("model.mtp."):
            scales_by_file[filename].append(key)

    params = dict(model.named_parameters())
    chunks = plain.num_key_value_heads
    scaled = 0
    with torch.no_grad():
        for filename, keys in sorted(scales_by_file.items()):
            with safe_open(os.path.join(checkpoint_dir, filename), "pt") as f:
                for key in keys:
                    region = _scaled_region(params, key, plain.moe_intermediate_size)
                    region.copy_(
                        reference_dequant(region, f.get_tensor(key), dtype, chunks)
                    )
                    scaled += 1
    n_sparse = sum(1 for t in plain.mlp_layer_types if t == "sparse")
    expected = 3 * plain.num_hidden_layers + 3 * (
        plain.num_hidden_layers - n_sparse + n_sparse * plain.num_local_experts
    )
    if scaled != expected:
        raise ValueError(
            f"Applied {scaled} FP8 scales, expected {expected} (q, k and v_proj "
            "of every layer, the dense MLP and 3 matrices of each expert)."
        )
    return model.eval()


class SingleLoadReference:
    """Load the HF model one time in fp32, then cast that copy for the bf16 pass.

    ``get_cached_reference_goldens`` calls the loader once in fp32 and once in
    the target dtype, and frees the fp32 model between the two calls. This
    loader keeps the fp32 model, casts its parameters and persistent buffers
    in place to the target dtype, and returns it for the second call. As in a
    bf16 load, the modules of ``_keep_in_fp32_modules_strict`` (the router
    correction bias) and the non-persistent buffers (the RoPE ``inv_freq``)
    stay in fp32.
    """

    def __init__(self):
        self._fp32 = None

    def __call__(self, model_checkpoint: str, dtype: torch.dtype, config=None):
        start = time.time()
        if dtype == torch.float32 or self._fp32 is None:
            model = load_hf_fp8_reference(model_checkpoint, config, dtype)
            if dtype == torch.float32:
                self._fp32 = model
        else:
            model, self._fp32 = self._fp32, None
            keep = tuple(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
            persistent = set(model.state_dict(keep_vars=True))
            for name, param in model.named_parameters():
                if not any(k in name for k in keep):
                    param.data = param.data.to(dtype)
            for prefix, module in model.named_modules():
                for name, buf in list(module.named_buffers(recurse=False)):
                    full = f"{prefix}.{name}" if prefix else name
                    if (
                        full in persistent
                        and buf.is_floating_point()
                        and not any(k in full for k in keep)
                    ):
                        module._buffers[name] = buf.to(dtype)
            model.config.dtype = dtype
        print(f"[Goldens] {dtype} reference ready after {time.time() - start:.0f}s")
        return model


# ── TP threads ──────────────────────────────────────────────────────────


class ThreadGroup:
    """The collectives of a TP group in which each thread is one rank.

    Each rank combines the tensors of all ranks in rank order, so every rank
    gets the same result.
    """

    def __init__(self, world_size: int, timeout: float = 600.0):
        self.world_size = world_size
        self._slots: list[torch.Tensor | None] = [None] * world_size
        self._barrier = threading.Barrier(world_size, timeout=timeout)

    def view(self, rank: int) -> "_RankView":
        return _RankView(self, rank)

    def abort(self) -> None:
        self._barrier.abort()

    def exchange(self, rank: int, x: torch.Tensor) -> list[torch.Tensor]:
        self._slots[rank] = x
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values


class _RankView:
    def __init__(self, group: ThreadGroup, rank: int):
        self._group = group
        self.rank_in_group = rank
        self.world_size = group.world_size

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        values = self._group.exchange(self.rank_in_group, x)
        out = values[0].clone()
        for v in values[1:]:
            out = out + v
        return out

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat(self._group.exchange(self.rank_in_group, x), dim=dim)


def run_ranks(fn, world_size: int) -> list:
    """Run ``fn(rank, group)`` on one thread for each rank.

    A failure on one rank aborts the barrier, so the other ranks stop too.
    """
    group = ThreadGroup(world_size)

    def task(rank):
        try:
            return fn(rank, group.view(rank))
        except BaseException:
            group.abort()
            raise

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(task, r) for r in range(world_size)]
        return [f.result() for f in futures]


# ── KV cache and attention metadata without the vLLM runner ─────────────

BLOCK_SIZE = 16
NUM_BLOCKS = 64
# The value of an empty cache slot. An unmasked read of an empty slot gives a
# large score, so a mask error shows. A finite value keeps a masked read (a
# zero weight times the value) finite.
EMPTY_SLOT_VALUE = 1.0e4


def make_kv_caches(model, num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE):
    """Allocate one K and one V cache for each layer and bind them to the model.

    The caches use the layout ``[num_blocks, kv_heads, block_size, slot]`` and
    start with ``EMPTY_SLOT_VALUE``.
    """
    caches = {}
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        shape = (num_blocks, attn.kv_per_rank, block_size, attn.padded_head_dim)
        k = torch.full(shape, EMPTY_SLOT_VALUE, dtype=attn.dtype)
        v = torch.full(shape, EMPTY_SLOT_VALUE, dtype=attn.dtype)
        caches[f"layers.{i}.self_attn"] = [k, v]
    model.bind_kv_cache(caches)
    return caches


def slots_for(block_row: torch.Tensor, positions: torch.Tensor, block_size: int):
    """Return the flat cache slot of each position of one sequence."""
    blocks = block_row[positions // block_size]
    return blocks * block_size + positions % block_size


def make_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    block_size: int = BLOCK_SIZE,
    **extra,
) -> dict:
    """Build the per-layer attention metadata in the form of the 0.32 runner.

    The decode token threshold is 1: a step with one token for each sequence
    is a decode step, and a step with more tokens is a prefill step.
    """
    meta = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.int64),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "decode_token_threshold": 1,
        **extra,
    }
    return {f"layers.{i}.self_attn": meta for i in range(num_layers)}


def block_table_for(num_seqs: int, blocks_per_seq: int) -> torch.Tensor:
    """Give each sequence its own blocks. Block 0 is the null block."""
    ids = torch.arange(num_seqs * blocks_per_seq) + 1
    return ids.view(num_seqs, blocks_per_seq)


def run_prefill_then_decode(
    model, prompts: torch.Tensor, decode_ids: torch.Tensor, rank=None
):
    """Prefill each prompt alone, then decode all sequences together.

    Args:
        model: The implementation with bound KV caches.
        prompts: ``[B, S]`` prompt token ids.
        decode_ids: ``[B, N]`` token ids to feed in the decode steps.
        rank: The TP rank tensor, or None at TP 1.

    Returns:
        ``[B, 1 + N, V]`` fp32 logits: the last prefill position, then each
        decode step.
    """
    n_layers = len(model.model.layers)
    b, s = prompts.shape
    n = decode_ids.shape[1]
    nblk = -(-(s + n) // BLOCK_SIZE)
    table = block_table_for(b, nblk)
    out = [[] for _ in range(b)]
    for i in range(b):
        pos = torch.arange(s)
        slots = slots_for(table[i], pos, BLOCK_SIZE)
        meta = make_metadata(n_layers, table[i : i + 1], slots, s)
        logits = model(
            input_ids=prompts[i], positions=pos, attn_metadata=meta, rank=rank
        )
        out[i].append(logits[-1].float())
    for step in range(n):
        pos = torch.full((b,), s + step)
        slots = torch.stack(
            [slots_for(table[i], pos[i : i + 1], BLOCK_SIZE)[0] for i in range(b)]
        )
        meta = make_metadata(n_layers, table, slots, 1)
        logits = model(
            input_ids=decode_ids[:, step], positions=pos, attn_metadata=meta, rank=rank
        )
        for i in range(b):
            out[i].append(logits[i].float())
    return torch.stack([torch.stack(o) for o in out])
