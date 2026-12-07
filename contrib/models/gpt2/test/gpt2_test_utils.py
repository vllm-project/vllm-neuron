# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GPT-2 (``openai-community/gpt2``) tests.

The helpers cover four items:

- the checkpoint: the pinned Hub revision, and the ``GPT2_CHECKPOINT``
  override for a local snapshot of that revision;
- the geometry of a tiny random GPT-2 that keeps the GPT-2 code paths;
- a mock TP group, so that a meta-device build gets the shapes of one rank;
- an ``LLM(...)`` context manager for the CPU-mode end-to-end tests.
"""

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

ARCHITECTURE = "GPT2LMHeadModel"
MODEL_ID = "openai-community/gpt2"
# The Hub revision that the tests and the READMEs pin.
HF_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
# A local snapshot of HF_REVISION. When unset, the tests download the files of
# HF_REVISION from the Hub (about 550 MB with the weights).
CHECKPOINT_ENV = "GPT2_CHECKPOINT"

# The tensor-parallel degree of the integration test.
TP = 2

# The files that the model and the HF reference read. The Hub repository also
# holds TensorFlow, Flax, ONNX and PyTorch-pickle copies of the weights.
_ALLOW_PATTERNS = ["*.json", "*.txt", "model.safetensors"]

# A tiny random GPT-2. It keeps the GPT-2 code paths: the fused Q|K|V with a
# bias, multi-head attention with more than one KV head on each rank (4 at
# TP 2) and the head size of openai-community/gpt2 (64), the non-gated
# tanh-GELU MLP with biases, LayerNorm with a bias, the learned position table
# and the tied LM head. The vocabulary (1000) is not a multiple of 128, so the
# LM head pads it to 1024 columns. The hidden size is a multiple of 128, as
# the fused decode kernel needs.
TINY = {
    "vocab_size": 1000,
    "n_positions": 256,
    "n_embd": 512,
    "n_layer": 2,
    "n_head": 8,
    "activation_function": "gelu_new",
    "layer_norm_epsilon": 1e-5,
}


def get_checkpoint_dir(with_weights: bool = True) -> str:
    """Return a local directory with the files of ``HF_REVISION``.

    ``GPT2_CHECKPOINT`` selects a local snapshot. Otherwise the function
    downloads the pinned revision from the Hub.
    """
    override = os.environ.get(CHECKPOINT_ENV, "")
    if override:
        if not os.path.isfile(os.path.join(override, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={override} has no config.json. Point it at a "
                f"local snapshot of {MODEL_ID} at revision {HF_REVISION}."
            )
        return override

    from huggingface_hub import snapshot_download

    patterns = _ALLOW_PATTERNS if with_weights else ["*.json", "*.txt"]
    return snapshot_download(MODEL_ID, revision=HF_REVISION, allow_patterns=patterns)


def read_raw_config(checkpoint_dir: str) -> dict:
    with open(Path(checkpoint_dir) / "config.json") as f:
        return json.load(f)


def mock_tp_group(world_size: int, rank: int) -> SimpleNamespace:
    """Return a stand-in for vLLM's TP group with the given size and rank."""
    return SimpleNamespace(world_size=world_size, rank_in_group=rank, device_group=None)


def tiny_hf_config(config_overrides: dict | None = None):
    """Return the HF ``GPT2Config`` of the tiny model, with optional overrides."""
    from transformers import GPT2Config as HFGPT2Config

    return HFGPT2Config(
        **{**TINY, **(config_overrides or {})}, bos_token_id=0, eos_token_id=0
    )


def save_tiny_checkpoint(
    model_dir: str, seed: int = 0, config_overrides: dict | None = None
) -> str:
    """Save a random-weight GPT-2 in FP32, as the real checkpoint is.

    The geometry is ``TINY`` with ``config_overrides``. The biases and the
    LayerNorm parameters get random values, so that a wrong bias path or a
    missing LayerNorm bias changes the logits.
    """
    from transformers import GPT2LMHeadModel as HFGPT2LMHeadModel

    torch.manual_seed(seed)
    model = HFGPT2LMHeadModel(tiny_hf_config(config_overrides))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0.0, 0.1)
            elif ".ln_" in name and name.endswith("weight"):
                p.normal_(1.0, 0.1)
    model.save_pretrained(model_dir)
    return model_dir


def hf_logits(model_dir: str, token_ids: list[int], dtype: torch.dtype):
    """Return the HF ``GPT2LMHeadModel`` logits of ``token_ids`` in FP32."""
    from transformers import GPT2LMHeadModel as HFGPT2LMHeadModel

    model = HFGPT2LMHeadModel.from_pretrained(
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


# - VLLM_ENABLE_V1_MULTIPROCESSING=0: run the engine core in this process. The
#   TP workers are forked from it, so they inherit the test's registration.
# - VLLM_NEURON_MIN_KV_BUDGET_GIB=0: CPU mode has no real HBM.
# - NEURON_PLATFORM_TARGET_OVERRIDE=trn2: the CPU worker needs a concrete
#   platform target.
CPU_ENGINE_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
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
