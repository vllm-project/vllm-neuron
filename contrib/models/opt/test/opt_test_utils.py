# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the facebook/opt-125m tests.

The reference functions in this file use only ``torch.load`` of the raw
checkpoint and plain torch math, or the HF transformers ``OPTForCausalLM``.
They do not import the code in ``src/``, so a mapping error or a sharding
error in the implementation cannot hide in the reference. The file also holds
the geometry of a tiny random OPT and an ``LLM(...)`` context manager for the
CPU-mode end-to-end tests.

Checkpoint resolution:

- ``OPT_CHECKPOINT_PATH`` points at a checkpoint that is already on disk (a
  directory with ``config.json`` and ``pytorch_model.bin``).
- Otherwise the tests download the pinned revision ``HF_REVISION`` of
  ``facebook/opt-125m`` from the Hugging Face Hub (about 250 MB: the configs,
  the tokenizer files and ``pytorch_model.bin``; the TensorFlow and Flax
  copies of the weights are skipped).
"""

import contextlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

ARCHITECTURE = "OPTForCausalLM"
MODEL_ID = "facebook/opt-125m"
# The pinned revision of MODEL_ID. It holds pytorch_model.bin (float16) and no
# safetensors file.
HF_REVISION = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"

# The single-node tensor-parallel size of the integration test. OPT-125m has 12
# Q heads and 12 KV heads (multi-head attention); TP 1 keeps all of them on one
# rank.
TP = 1

# Set this variable to a local checkpoint directory to skip the download.
CHECKPOINT_ENV = "OPT_CHECKPOINT_PATH"

# The files of the pinned revision that the tests and the model read.
_DOWNLOAD_PATTERNS = ["*.json", "*.txt", "pytorch_model*.bin"]

# HF OPT reads the learned position embedding at row ``position + 2``.
POSITION_OFFSET = 2


def get_opt_checkpoint() -> str:
    """Return the local checkpoint directory of facebook/opt-125m.

    Example:
        >>> path = get_opt_checkpoint()
        >>> (Path(path) / "config.json").exists()
        True
    """
    local = os.environ.get(CHECKPOINT_ENV, "")
    if local:
        if not (Path(local) / "config.json").exists():
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a directory with the checkpoint."
            )
        return local

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_DOWNLOAD_PATTERNS
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read config.json without the transformers config classes."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def load_raw_state_dict(checkpoint: str) -> dict[str, torch.Tensor]:
    """Load the raw checkpoint tensors and remove the decoder key prefix.

    The returned keys have the form ``layers.0.fc1.weight`` or
    ``embed_tokens.weight``.
    """
    files = sorted(Path(checkpoint).glob("pytorch_model*.bin"))
    assert files, f"No pytorch_model*.bin file in {checkpoint}."
    raw: dict[str, torch.Tensor] = {}
    for path in files:
        raw.update(torch.load(path, map_location="cpu", weights_only=True))
    out = {}
    for key, tensor in raw.items():
        for prefix in ("model.decoder.", "decoder."):
            if key.startswith(prefix):
                out[key[len(prefix) :]] = tensor
                break
    assert "embed_tokens.weight" in out, "The checkpoint has no decoder tensors."
    return out


def layer_weights(
    raw: dict[str, torch.Tensor], layer_idx: int, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Return the layer tensors of one decoder layer in ``dtype``."""
    prefix = f"layers.{layer_idx}."
    return {
        key[len(prefix) :]: tensor.to(dtype)
        for key, tensor in raw.items()
        if key.startswith(prefix)
    }


def reference_attention(
    w: dict[str, torch.Tensor], hidden: torch.Tensor, num_heads: int
) -> torch.Tensor:
    """Compute causal OPT self-attention for ``hidden`` [T, H].

    The math follows HF OPTAttention: biased Q/K/V, Q scaled by
    ``head_dim**-0.5``, a causal softmax and a biased out_proj.
    """
    tokens, hidden_size = hidden.shape
    head_dim = hidden_size // num_heads
    q = F.linear(hidden, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"])
    k = F.linear(hidden, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"])
    v = F.linear(hidden, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"])
    q = q.view(tokens, num_heads, head_dim).transpose(0, 1)
    k = k.view(tokens, num_heads, head_dim).transpose(0, 1)
    v = v.view(tokens, num_heads, head_dim).transpose(0, 1)
    scores = (q * head_dim**-0.5) @ k.transpose(-1, -2)
    causal = torch.ones(tokens, tokens, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores.float(), dim=-1).to(hidden.dtype)
    ctx = (probs @ v).transpose(0, 1).reshape(tokens, hidden_size)
    return F.linear(ctx, w["self_attn.out_proj.weight"], w["self_attn.out_proj.bias"])


def reference_mlp(w: dict[str, torch.Tensor], hidden: torch.Tensor) -> torch.Tensor:
    """Compute the OPT MLP ``fc2(relu(fc1(x)))`` for ``hidden`` [T, H]."""
    up = F.linear(hidden, w["fc1.weight"], w["fc1.bias"])
    return F.linear(torch.relu(up), w["fc2.weight"], w["fc2.bias"])


def build_attn_metadata(
    num_layers: int,
    *,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_size: int,
    block_table: torch.Tensor,
) -> dict:
    """Build the per-layer attention metadata that the OPT modules read.

    The decode threshold is 1, so ``max_query_len == 1`` selects decode.
    """
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": block_size,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[-1],
        "cached_seq_len": None,
        "kv_segment_size": None,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in range(num_layers)}


def paged_layout(
    seq_len: int, block_size: int, max_blocks_per_seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a block table and the prefill slot mapping for one sequence.

    Block 0 is the null block of the KV cache, so the table starts at block 1.
    Allocate ``max_blocks_per_seq + 1`` cache blocks.
    """
    assert seq_len < max_blocks_per_seq * block_size
    block_table = torch.arange(1, max_blocks_per_seq + 1, dtype=torch.int32)
    slot_mapping = torch.arange(seq_len, dtype=torch.int64) + block_size
    return block_table.unsqueeze(0), slot_mapping


# A tiny random OPT. It keeps the OPT code paths: biased Q/K/V/O projections,
# multi-head attention with more than one KV head on each rank (4 at TP 1) and
# the head size of facebook/opt-125m (64), the non-gated ReLU MLP with biases,
# pre-LayerNorm with a bias, the learned position table read at
# ``position + 2`` and the tied LM head. The hidden size is a multiple of 128,
# as the fused kernels need, and the vocabulary (1000) is not.
TINY = {
    "vocab_size": 1000,
    "hidden_size": 256,
    "ffn_dim": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "max_position_embeddings": 256,
    "word_embed_proj_dim": 256,
    "do_layer_norm_before": True,
    "activation_function": "relu",
}


def save_tiny_checkpoint(
    model_dir: str, seed: int = 0, config_overrides: dict | None = None
) -> str:
    """Save a random-weight HF ``OPTForCausalLM`` with the ``TINY`` geometry.

    The biases and the LayerNorm parameters get random values, so that a wrong
    bias path or a missing LayerNorm bias changes the logits. The weights are
    saved in FP16, as the real checkpoint is.
    """
    from transformers import OPTConfig as HFOPTConfig
    from transformers import OPTForCausalLM as HFOPTForCausalLM

    torch.manual_seed(seed)
    config = HFOPTConfig(
        **{**TINY, **(config_overrides or {})},
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=1,
    )
    model = HFOPTForCausalLM(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0.0, 0.1)
            elif "layer_norm" in name and name.endswith("weight"):
                p.normal_(1.0, 0.1)
    model.to(torch.float16).save_pretrained(model_dir)
    return model_dir


def hf_logits(model_dir: str, token_ids: list[int], dtype: torch.dtype):
    """Return the HF ``OPTForCausalLM`` logits of ``token_ids`` in FP32."""
    from transformers import OPTForCausalLM as HFOPTForCausalLM

    model = HFOPTForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        ids = torch.tensor([token_ids], dtype=torch.long)
        return model(input_ids=ids).logits[0].float()


@contextlib.contextmanager
def scoped_env(overrides: dict[str, str]):
    """Set environment variables for the scope, then restore them."""
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# - VLLM_ENABLE_V1_MULTIPROCESSING=1: run the engine core in a process forked
#   from this one, so it inherits the test's registration. At TP 1 the engine
#   core runs the model in its own process, and the process group it creates
#   stays out of the test process.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
CPU_ENGINE_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "1",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
}


@contextlib.contextmanager
def cpu_llm(model: str, max_model_len: int, max_num_seqs: int, **kwargs):
    """Yield a CPU-mode ``LLM`` at TP ``TP``. Shut its engine core down at exit.

    The function registers the factory of ``src/`` first. vLLM inspects a
    ``"module:Class"`` string in a fresh interpreter, which cannot import the
    package that ``_local_src`` loaded, so it registers the class object.
    """
    from vllm import LLM, ModelRegistry

    from _local_src import src_package

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))
    llm = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=TP,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        max_num_seqs=max_num_seqs,
        block_size=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [max_model_len],
                "num_seqs_buckets": [max_num_seqs],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
        **kwargs,
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()
