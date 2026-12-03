# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent pure-torch reference and shared helpers for the Step3 tests.

transformers 5.17 (the version in the vLLM Neuron 0.32.0.1.3.0 image) has no
class for ``model_type`` ``step3_vl``, and the checkpoint ships its model code
as remote code. This module implements the Step3 text forward of
``modeling_step3.py`` at the pinned revision in plain torch, with no import of
the Neuron model:

- RMSNorm in FP32, cast back to the input dtype, then the weight;
- ``q = wq(inter_norm(q_proj(x)))``, one KV head, ``head_dim`` 256, default
  RoPE with ``rotate_half``;
- eager causal attention, matmuls in the compute dtype, softmax in FP32;
- in the MoE layers a softmax router over all experts in FP32, top-k without
  renormalization, the routing weights cast to the compute dtype, plus the
  shared expert; a dense SwiGLU MLP in the other layers;
- a separate LM head.

Memory: the reference keeps the checkpoint weights in their stored dtype (BF16)
and casts each weight to the compute dtype when it uses it. For the routed
experts it casts only the experts that the tokens select. An FP32 pass
therefore does not hold an FP32 copy of the 642 GB checkpoint, and one load
of the weights serves the FP32 and the BF16 pass.

The module also has the helpers that the unit tests share: the pinned
checkpoint files, a tiny random checkpoint in the Step3 layout, and the
attention metadata that the model runner gives.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Step3VLForConditionalGeneration"
MODEL_ID = "stepfun-ai/step3"
#: The HF revision that the tests and the READMEs pin.
REVISION = "e2d67fc936dc60f8f606f2429728f1dea503e10d"
#: A local snapshot of REVISION. When unset, the tests read the Hub.
CHECKPOINT_ENV = "STEP3_CHECKPOINT_DIR"

#: The tokenizer files of the checkpoint.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")

#: The checkpoint tensors that the text model does not read.
VISION_PREFIXES = (
    "vision_model.",
    "vit_downsampler.",
    "vit_downsampler2.",
    "vit_large_projector.",
)

#: The ``vision_config`` of the checkpoint ``config.json`` at REVISION.
REAL_VISION_CONFIG = {
    "hidden_size": 1792,
    "output_hidden_size": 4096,
    "image_size": 728,
    "intermediate_size": 15360,
    "num_attention_heads": 16,
    "num_hidden_layers": 63,
    "patch_size": 14,
}


def is_text_key(key: str) -> bool:
    """Return True if a checkpoint key belongs to the text model."""
    return not key.startswith(VISION_PREFIXES)


def checkpoint_file(name: str) -> str:
    """Return a local path of one file of the pinned checkpoint.

    Reads ``STEP3_CHECKPOINT_DIR`` when it is set, and downloads the file of
    REVISION from the Hub otherwise.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def real_config() -> dict:
    """Return the ``config.json`` of the pinned checkpoint."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def copy_tokenizer(path: str) -> None:
    """Copy the tokenizer files of the pinned checkpoint into ``path``."""
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))


# ============================================================================
# Reference model
# ============================================================================


def parse_moe_layers(value, num_layers: int) -> set[int]:
    if value is None:
        return set(range(1, num_layers))
    if isinstance(value, str):
        return {int(v) for v in value.split(",") if v.strip()}
    return {int(v) for v in value}


@dataclass
class Step3RefConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    share_q_dim: int
    vocab_size: int
    rope_theta: float
    moe_num_experts: int
    moe_top_k: int
    moe_layers: set[int] = field(default_factory=set)
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, config: dict) -> "Step3RefConfig":
        """Read the text fields. ``config`` can be the full checkpoint config."""
        text = dict(config.get("text_config") or config)
        n = int(text["num_hidden_layers"])
        return cls(
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=n,
            num_attention_heads=int(text["num_attention_heads"]),
            head_dim=int(text["head_dim"]),
            share_q_dim=int(text["share_q_dim"]),
            vocab_size=int(text["vocab_size"]),
            rope_theta=float(text.get("rope_theta", 500000.0)),
            moe_num_experts=int(text["moe_num_experts"]),
            moe_top_k=int(text["moe_top_k"]),
            moe_layers=parse_moe_layers(text.get("moe_layers_enum"), n),
            rms_norm_eps=float(text.get("rms_norm_eps") or 1e-5),
        )


def load_text_weights(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    """Load the text tensors of a safetensors checkpoint on CPU, in the stored dtype."""
    from safetensors import safe_open

    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted({v for k, v in weight_map.items() if is_text_key(k)})
    else:
        files = sorted(
            f for f in os.listdir(checkpoint_dir) if f.endswith(".safetensors")
        )
    weights: dict[str, torch.Tensor] = {}
    start = time.time()
    for i, name in enumerate(files):
        with safe_open(os.path.join(checkpoint_dir, name), framework="pt") as f:
            for key in f.keys():
                if is_text_key(key):
                    weights[key] = f.get_tensor(key)
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            print(
                f"[Step3Ref] Loaded {i + 1}/{len(files)} shard files "
                f"({time.time() - start:.0f} s).",
                flush=True,
            )
    return weights


class Step3Reference:
    """Step3 text forward for one sequence, with a simple KV cache.

    Example:
        >>> ref = Step3Reference(cfg, weights, torch.float32)
        >>> cache = ref.new_cache()
        >>> logits = ref.forward([1, 2, 3], cache)  # [3, vocab], fp32
    """

    def __init__(
        self, cfg: Step3RefConfig, weights: dict[str, torch.Tensor], dtype: torch.dtype
    ):
        self.cfg = cfg
        self.weights = weights
        self.dtype = dtype

    # -- helpers --------------------------------------------------------------

    def w(self, key: str) -> torch.Tensor:
        return self.weights[key].to(self.dtype)

    def rmsnorm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
        return xf.to(x.dtype) * self.w(key)

    def rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.cfg.head_dim
        inv_freq = 1.0 / (
            self.cfg.rope_theta
            ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)
        )
        freqs = positions.float()[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def new_cache(self) -> list[list[torch.Tensor | None]]:
        return [[None, None] for _ in range(self.cfg.num_hidden_layers)]

    # -- blocks ---------------------------------------------------------------

    def attention(self, i: int, h: torch.Tensor, cos, sin, cache, start: int):
        cfg = self.cfg
        p = f"model.layers.{i}.self_attn"
        t = h.shape[0]
        q = F.linear(h, self.w(f"{p}.q_proj.weight"))
        q = self.rmsnorm(q, f"{p}.inter_norm.weight")
        q = F.linear(q, self.w(f"{p}.wq.weight"))
        q = q.view(t, cfg.num_attention_heads, cfg.head_dim).transpose(0, 1)
        k = F.linear(h, self.w(f"{p}.k_proj.weight")).view(t, 1, cfg.head_dim)
        v = F.linear(h, self.w(f"{p}.v_proj.weight")).view(t, 1, cfg.head_dim)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin

        if cache[i][0] is not None:
            k = torch.cat([cache[i][0], k], dim=1)
            v = torch.cat([cache[i][1], v], dim=1)
        cache[i][0], cache[i][1] = k, v

        # Eager attention: matmul in the compute dtype, softmax in fp32.
        total = k.shape[1]
        scores = torch.matmul(q, k.transpose(1, 2)) * (cfg.head_dim**-0.5)
        q_pos = torch.arange(start, start + t)[:, None]
        k_pos = torch.arange(total)[None, :]
        mask = torch.zeros(t, total, dtype=scores.dtype)
        mask = mask.masked_fill(k_pos > q_pos, torch.finfo(scores.dtype).min)
        probs = torch.softmax((scores + mask).float(), dim=-1).to(self.dtype)
        out = torch.matmul(probs, v)  # [Nh, T, D]
        out = out.transpose(0, 1).reshape(t, cfg.num_attention_heads * cfg.head_dim)
        return F.linear(out, self.w(f"{p}.o_proj.weight"))

    def mlp(self, prefix: str, h: torch.Tensor) -> torch.Tensor:
        g = F.linear(h, self.w(f"{prefix}.gate_proj.weight"))
        u = F.linear(h, self.w(f"{prefix}.up_proj.weight"))
        return F.linear(F.silu(g) * u, self.w(f"{prefix}.down_proj.weight"))

    def moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        p = f"model.layers.{i}.moe"
        router_logits = F.linear(h, self.w(f"{p}.gate.weight"))
        routing = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing, selected = torch.topk(routing, cfg.moe_top_k, dim=-1)
        routing = routing.to(h.dtype)

        gate_w = self.weights[f"{p}.gate_proj.weight"]  # [E, I, H]
        up_w = self.weights[f"{p}.up_proj.weight"]  # [E, I, H]
        down_w = self.weights[f"{p}.down_proj.weight"]  # [E, H, I]
        out = torch.zeros_like(h)
        for e in sorted(set(selected.flatten().tolist())):
            tok, slot = torch.where(selected == e)
            x = h[tok]
            y = F.linear(
                F.silu(F.linear(x, gate_w[e].to(self.dtype)))
                * F.linear(x, up_w[e].to(self.dtype)),
                down_w[e].to(self.dtype),
            )
            out.index_add_(0, tok, (y * routing[tok, slot, None]).to(h.dtype))
        return out

    # -- full model -----------------------------------------------------------

    @torch.no_grad()
    def forward(self, token_ids: list[int], cache) -> torch.Tensor:
        """Run the tokens after the cached tokens. Return fp32 logits [T, V]."""
        cfg = self.cfg
        start = 0 if cache[0][0] is None else cache[0][0].shape[1]
        ids = torch.tensor(token_ids, dtype=torch.long)
        h = F.embedding(ids, self.weights["model.embed_tokens.weight"]).to(self.dtype)
        cos, sin = self.rope(torch.arange(start, start + len(token_ids)))
        for i in range(cfg.num_hidden_layers):
            residual = h
            x = self.rmsnorm(h, f"model.layers.{i}.input_layernorm.weight")
            h = residual + self.attention(i, x, cos, sin, cache, start)
            residual = h
            x = self.rmsnorm(h, f"model.layers.{i}.post_attention_layernorm.weight")
            if i in cfg.moe_layers:
                ff = self.moe(i, x) + self.mlp(f"model.layers.{i}.share_expert", x)
            else:
                ff = self.mlp(f"model.layers.{i}.mlp", x)
            h = residual + ff
        h = self.rmsnorm(h, "model.norm.weight")
        return F.linear(h, self.w("lm_head.weight")).float()


def greedy_logits(ref: Step3Reference, prompt: list[int], steps: int) -> torch.Tensor:
    """Run greedy generation. Return the logits as [steps, 1, V]."""
    cache = ref.new_cache()
    out = []
    logits = ref.forward(prompt, cache)[-1]
    for step in range(steps):
        out.append(logits)
        if step + 1 < steps:
            logits = ref.forward([int(logits.argmax())], cache)[-1]
    return torch.stack(out).unsqueeze(1)


def teacher_forced_logits(
    ref: Step3Reference, prompt: list[int], teacher: list[int]
) -> torch.Tensor:
    """Feed the teacher tokens. Return the logits as [len(teacher), 1, V]."""
    cache = ref.new_cache()
    out = [ref.forward(prompt, cache)[-1]]
    for tok in teacher[:-1]:
        out.append(ref.forward([int(tok)], cache)[-1])
    return torch.stack(out).unsqueeze(1)


def compute_step3_goldens(
    model_checkpoint: str,
    dtype: torch.dtype,
    output_length: int,
    prompts: list[str],
    tokenizer,
) -> dict:
    """Compute the FP32 baseline and the teacher-forced target-dtype logits.

    This is a ``compute_fn`` for ``get_cached_reference_goldens``. The return
    value has the format of ``generate_three_way_reference_logits``:
    ``input_ids`` (a list of ``[[ids]]``), ``fp32_logits`` and
    ``dtype_logits`` (each ``[output_length, 1, V]``). The target-dtype pass
    is teacher-forced along the FP32 greedy sequence.
    """
    with open(os.path.join(model_checkpoint, "config.json")) as f:
        cfg = Step3RefConfig.from_dict(json.load(f))
    weights = load_text_weights(model_checkpoint)

    input_ids, fp32_logits, dtype_logits = [], [], []
    fp32_ref = Step3Reference(cfg, weights, torch.float32)
    dtype_ref = Step3Reference(cfg, weights, dtype)
    for idx, prompt in enumerate(prompts):
        ids = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)[
            "input_ids"
        ].tolist()
        input_ids.append(ids)
        start = time.time()
        base = greedy_logits(fp32_ref, ids[0], output_length)
        teacher = base.argmax(dim=-1)[:, 0].tolist()
        print(
            f"[Step3Ref] Prompt {idx}: FP32 tokens {teacher} "
            f"({time.time() - start:.0f} s).",
            flush=True,
        )
        start = time.time()
        forced = teacher_forced_logits(dtype_ref, ids[0], teacher)
        print(
            f"[Step3Ref] Prompt {idx}: {dtype} teacher-forced pass "
            f"({time.time() - start:.0f} s).",
            flush=True,
        )
        fp32_logits.append(base)
        dtype_logits.append(forced)
    del weights
    return {
        "input_ids": input_ids,
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
    }


# ============================================================================
# Tiny checkpoints
# ============================================================================


def tiny_text_config(**overrides) -> dict:
    """Return a tiny ``text_config`` in the Step3 layout.

    ``head_dim`` is the 256 of the checkpoint, so the attention takes the same
    torch fallback paths. Layer 0 is dense and layers 1 and 2 are MoE layers.
    """
    config = {
        "architectures": ["Step3TextForCausalLM"],
        "model_type": "step3_text",
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 3,
        "max_seq_len": 2048,
        "max_position_embedding": 2048,
        "vocab_size": 101,
        "torch_dtype": "bfloat16",
        "moe_layers_enum": "1,2",
        "num_attention_heads": 8,
        "num_attention_groups": 1,
        "head_dim": 256,
        "share_q_dim": 48,
        "moe_num_experts": 6,
        "moe_top_k": 3,
        "moe_intermediate_size": 32,
        "share_expert_dim": 48,
        "norm_expert_weight": False,
        "rope_theta": 10000.0,
    }
    config.update(overrides)
    return config


def full_config(text: dict) -> dict:
    """Wrap a ``text_config`` in the checkpoint's top-level config layout."""
    top = real_config_layout()
    top["text_config"] = dict(text)
    return top


def real_config_layout() -> dict:
    """The top-level fields of the checkpoint config, with the real vision_config."""
    return {
        "architectures": [ARCHITECTURE],
        # The checkpoint names its remote code. vLLM reads the config with its
        # own Step3VLConfig and does not run the remote code.
        "auto_map": {
            "AutoConfig": "configuration_step3.Step3VLConfig",
            "AutoModelForCausalLM": "modeling_step3.Step3vForConditionalGeneration",
        },
        "model_type": "step3_vl",
        "im_end_token": "<im_end>",
        "im_patch_token": "<im_patch>",
        "im_start_token": "<im_start>",
        "image_token_len": 169,
        "patch_token_len": 81,
        "understand_projector_stride": 2,
        "projector_bias": False,
        "image_token_id": 128001,
        "bos_token_id": 0,
        "eos_token_id": 128805,
        "vision_config": dict(REAL_VISION_CONFIG),
    }


def random_weights(text: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Make random text weights in the Step3 checkpoint layout, stored in BF16."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05):
        return torch.randn(*shape, generator=g) * scale

    def norm(n):
        return 1.0 + rand(n, scale=0.1)

    hidden = text["hidden_size"]
    vocab = text["vocab_size"]
    share_q = text["share_q_dim"]
    head_dim = text["head_dim"]
    heads = text["num_attention_heads"]
    experts = text["moe_num_experts"]
    moe_inter = text["moe_intermediate_size"]
    share = text["share_expert_dim"]
    mlp_inter = text["intermediate_size"]
    moe_layers = parse_moe_layers(
        text.get("moe_layers_enum"), text["num_hidden_layers"]
    )

    w = {
        "model.embed_tokens.weight": rand(vocab, hidden, scale=1.0),
        "lm_head.weight": rand(vocab, hidden),
        "model.norm.weight": norm(hidden),
    }
    for i in range(text["num_hidden_layers"]):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = norm(hidden)
        w[f"{p}.post_attention_layernorm.weight"] = norm(hidden)
        w[f"{p}.self_attn.q_proj.weight"] = rand(share_q, hidden)
        w[f"{p}.self_attn.inter_norm.weight"] = norm(share_q)
        w[f"{p}.self_attn.wq.weight"] = rand(heads * head_dim, share_q, scale=0.2)
        w[f"{p}.self_attn.k_proj.weight"] = rand(head_dim, hidden, scale=0.2)
        w[f"{p}.self_attn.v_proj.weight"] = rand(head_dim, hidden, scale=0.2)
        w[f"{p}.self_attn.o_proj.weight"] = rand(hidden, heads * head_dim)
        if i in moe_layers:
            w[f"{p}.moe.gate.weight"] = rand(experts, hidden, scale=0.5)
            w[f"{p}.moe.gate_proj.weight"] = rand(experts, moe_inter, hidden, scale=0.2)
            w[f"{p}.moe.up_proj.weight"] = rand(experts, moe_inter, hidden, scale=0.2)
            w[f"{p}.moe.down_proj.weight"] = rand(experts, hidden, moe_inter, scale=0.2)
            w[f"{p}.share_expert.gate_proj.weight"] = rand(share, hidden, scale=0.2)
            w[f"{p}.share_expert.up_proj.weight"] = rand(share, hidden, scale=0.2)
            w[f"{p}.share_expert.down_proj.weight"] = rand(hidden, share, scale=0.2)
        else:
            w[f"{p}.mlp.gate_proj.weight"] = rand(mlp_inter, hidden, scale=0.2)
            w[f"{p}.mlp.up_proj.weight"] = rand(mlp_inter, hidden, scale=0.2)
            w[f"{p}.mlp.down_proj.weight"] = rand(hidden, mlp_inter, scale=0.2)
    return {k: v.to(torch.bfloat16) for k, v in w.items()}


#: Vision tensors that the tiny checkpoints carry, so the tests check that the
#: loader skips them.
TINY_VISION_TENSORS = {
    "vision_model.embeddings.patch_embedding.weight": (4, 3),
    "vit_downsampler.weight": (2, 2),
    "vit_large_projector.weight": (2, 2),
}


def save_tiny_checkpoint(path: str, text: dict, seed: int = 42) -> dict:
    """Write a tiny checkpoint (two safetensors shards, an index and config.json).

    The text weights come from ``random_weights``. The checkpoint also has a
    few vision tensors, and its ``config.json`` has the top-level layout and
    the ``vision_config`` of the real checkpoint.

    Returns:
        The text weights, as ``random_weights`` returns them.
    """
    from safetensors.torch import save_file

    weights = random_weights(text, seed)
    vision = {
        k: torch.zeros(*shape, dtype=torch.bfloat16)
        for k, shape in TINY_VISION_TENSORS.items()
    }
    keys = sorted(weights)
    half = len(keys) // 2
    shards = {
        "model-00001.safetensors": {k: weights[k] for k in keys[:half]},
        "model-00002.safetensors": {
            **{k: weights[k] for k in keys[half:]},
            **vision,
        },
    }
    weight_map = {}
    total = 0
    for name, tensors in shards.items():
        save_file(tensors, os.path.join(path, name), metadata={"format": "pt"})
        for k, t in tensors.items():
            weight_map[k] = name
            total += t.numel() * t.element_size()
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(full_config(text), f, indent=2)
    return weights


# ============================================================================
# Attention metadata
# ============================================================================


def attn_metadata(
    num_layers: int,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    cached_seq_len: torch.Tensor | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        block_size: Tokens per KV block.
        cached_seq_len: Tokens already in the cache (segmented prefill).
        kv_segment_size: KV segment size of a segmented prefill, else None.
    """
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "block_size": block_size,
        "slot_mapping": slot_mapping,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[1],
        "kv_segment_size": kv_segment_size,
        "cached_seq_len": cached_seq_len,
    }
    return {f"layers.{i}.self_attn": meta for i in range(num_layers)}


def slots(block_table_row: torch.Tensor, positions, block_size: int) -> torch.Tensor:
    """Return the flat KV slots of ``positions`` in one block-table row."""
    return torch.tensor(
        [
            int(block_table_row[p // block_size]) * block_size + p % block_size
            for p in positions
        ],
        dtype=torch.int32,
    )


# ============================================================================
# Process-group stand-ins for the module tests
# ============================================================================


class FakeTPGroup:
    """TP group stand-in. The collectives are identities.

    A sharding test runs each rank in turn and sums the partial results.
    """

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x

    def all_reduce(self, x):
        return x


class FakeSlice:
    """A safetensors ``PySafeSlice`` stand-in over a tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, index):
        return self.tensor[index]


def patch_world(monkeypatch, model_module, world_size: int, rank: int) -> None:
    """Make the model modules see a TP world of ``world_size`` at ``rank``."""
    import torch.distributed as dist

    monkeypatch.setattr(
        model_module, "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )
    # The vocab-sharded embedding and the LM head read the TP world from
    # torch.distributed.
    if world_size > 1:
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: world_size)
        monkeypatch.setattr(dist, "get_rank", lambda *a, **k: rank)


def patch_ep(
    monkeypatch,
    ep_degree: int,
    ep_rank: int = 0,
    ep_tp_size: int = 1,
    ep_tp_rank: int = 0,
) -> None:
    """Patch the vLLM config and the Neuron EP groups that the MoE reads."""
    from types import SimpleNamespace

    import vllm.config as vllm_config_module

    import vllm_neuron.parallel.neuron_parallel_state as ps

    # Without EP no vLLM config is set, as outside of an engine. With EP the
    # config has the fields that the model and the checkpoint loader read.
    engine_config = (
        SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=True),
            load_config=SimpleNamespace(load_format="auto"),
        )
        if ep_degree > 1
        else None
    )
    monkeypatch.setattr(
        vllm_config_module, "get_current_vllm_config_or_none", lambda: engine_config
    )
    monkeypatch.setattr(ps, "get_neuron_ep_degree", lambda: ep_degree)
    monkeypatch.setattr(ps, "get_neuron_ep_rank", lambda: ep_rank)
    monkeypatch.setattr(
        ps,
        "get_neuron_ep_tp_group",
        lambda: SimpleNamespace(world_size=ep_tp_size, rank_in_group=ep_tp_rank),
    )
    monkeypatch.setattr(
        ps,
        "get_neuron_ep_group",
        lambda: SimpleNamespace(
            rank_in_group_tensor=torch.tensor([ep_rank], dtype=torch.int32)
        ),
    )


def hf_key(prefix: str, param_name: str) -> str:
    """Independent map from a module parameter name to the checkpoint key."""
    if param_name == "router_weight":
        return f"{prefix}.gate.weight"
    if param_name.endswith("_weight"):
        param_name = param_name[: -len("_weight")] + ".weight"
    return f"{prefix}.{param_name}"


def load_module(module, weights: dict, prefix: str, rank: int) -> None:
    """Load each parameter of a module with its own weight loader."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    state = {}
    for name, param in module.named_parameters():
        tensor = get_weight_loader(param).load(
            [FakeSlice(weights[hf_key(prefix, name)])], rank
        )
        assert tuple(tensor.shape) == tuple(param.shape), (
            name,
            tensor.shape,
            param.shape,
        )
        state[name] = tensor.to(param.dtype)
    module.load_state_dict(state, strict=True, assign=True)


def rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Largest absolute error relative to the largest reference magnitude."""
    actual = actual.float()
    expected = expected.float()
    return float(
        (actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12)
    )
