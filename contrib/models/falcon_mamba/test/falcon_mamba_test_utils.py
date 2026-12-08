# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the FalconMamba (falcon-mamba-7b) contrib tests.

- The pinned ``config.json`` of ``tiiuae/falcon-mamba-7b``, so that the config
  and mapping tests need no download.
- A random-weight tiny BF16 checkpoint with the FalconMamba paths of
  falcon-mamba-7b: a separate ``lm_head.weight``, the conv bias,
  ``conv_kernel`` 4 and ``state_size`` 16.
- The HF ``FalconMambaForCausalLM`` reference: a loader for the golden cache,
  and teacher-forced logits through the HF cache (one prefill, then one
  decode step for each token), as the golden generator computes them.
- The paged-cache metadata of one layer, in the format of the model runner.

Every function that a worker calls is a top-level function, and each test
gives it to ``MPExecutor`` through ``functools.partial``, so that the worker
pool can pickle it.
"""

import json
import os
from types import SimpleNamespace

import torch
from torch import nn

MODEL_ID = "tiiuae/falcon-mamba-7b"
HF_REVISION = "080ad94b3619e2c2d0afa59bafdc6113465b7006"
CHECKPOINT_ENV = "FALCON_MAMBA_7B_CHECKPOINT"
ARCHITECTURE = "FalconMambaForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "_name_or_path": "./",
    "architectures": ["FalconMambaForCausalLM"],
    "bos_token_id": 0,
    "conv_kernel": 4,
    "eos_token_id": 11,
    "expand": 16,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.1,
    "intermediate_size": 8192,
    "layer_norm_epsilon": 1e-05,
    "model_type": "falcon_mamba",
    "num_hidden_layers": 64,
    "pad_token_id": 11,
    "rescale_prenorm_residual": False,
    "residual_in_fp32": True,
    "state_size": 16,
    "tie_word_embeddings": False,
    "time_step_floor": 0.0001,
    "time_step_init_scheme": "random",
    "time_step_max": 0.1,
    "time_step_min": 0.001,
    "time_step_rank": 256,
    "time_step_scale": 1.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.43.0.dev0",
    "use_bias": False,
    "use_cache": True,
    "use_conv_bias": True,
    "vocab_size": 65024,
}

# The tensor-parallel degree of the integration test. falcon-mamba-7b has
# 8,192 mixer channels and a vocabulary of 65,024: TP 8 gives 1,024 channels
# and 8,128 vocabulary rows on each rank.
DEVICE_TP = 8
# The block size that the state layout needs (src/state_cache.py).
BLOCK_SIZE = 32

# The tiny checkpoint: 256 channels give 128 channels on each rank at TP 2.
# The vocabulary divides by 2 and 4.
TINY_OVERRIDES = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "expand": 2,
    "num_hidden_layers": 3,
    "time_step_rank": 8,
    "vocab_size": 512,
}
TINY_TP = 2
COLLECT_TIMEOUT_S = 1800.0

# Keys of PINNED_CONFIG that the HF config class does not read.
_UNUSED_KEYS = (
    "_name_or_path",
    "architectures",
    "model_type",
    "transformers_version",
    "torch_dtype",
)


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned falcon-mamba-7b checkpoint.

    ``FALCON_MAMBA_7B_CHECKPOINT`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace Hub
    (about 14.5 GB).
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
        MODEL_ID, revision=HF_REVISION, allow_patterns=["*.json", "*.safetensors"]
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def tiny_hf_config(**overrides):
    """Return the HF ``FalconMambaConfig`` of the tiny checkpoint."""
    from transformers import FalconMambaConfig as HFFalconMambaConfig

    values = {k: v for k, v in PINNED_CONFIG.items() if k not in _UNUSED_KEYS}
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFFalconMambaConfig(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny FalconMamba checkpoint in BF16 into ``directory``.

    The checkpoint is BF16, as falcon-mamba-7b is, so the BF16 reference and
    the model have the same weights. The norm weights are random around 1, so
    that a missing or a wrong norm weight shows up in the outputs. ``A_log``
    keeps the HF init (log of 1 to ``state_size``) and the ``dt_proj`` bias is
    the inverse softplus of a time step in [0.001, 0.1], so the recurrence has
    the decay range of a trained Mamba. The projections have a larger scale
    than the HF init, so the mixers, not the embedding of the last token,
    decide the greedy tokens, and the tokens of a generation differ from step
    to step.
    """
    from transformers import FalconMambaForCausalLM as HFFalconMambaForCausalLM

    torch.manual_seed(seed)
    config = tiny_hf_config(**overrides)
    model = HFFalconMambaForCausalLM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("A_log"):
                n = config.state_size
                a = torch.arange(1, n + 1, dtype=torch.float32)
                param.copy_(torch.log(a).expand_as(param))
            elif name.endswith("dt_proj.bias"):
                dt = torch.exp(
                    torch.rand_like(param) * (torch.log(torch.tensor(0.1)) + 6.9) - 6.9
                )
                param.copy_(dt + torch.log(-torch.expm1(-dt)))
            elif name.endswith(".D"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("conv1d.weight") or name.endswith("conv1d.bias"):
                param.normal_(0.0, 0.3)
            elif name.endswith("embeddings.weight"):
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.2)
    model.to(torch.bfloat16).save_pretrained(directory)
    return directory


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of a single-file checkpoint without the src loaders."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint, "model.safetensors"))


# =============================================================================
# HF reference
# =============================================================================


class HFFalconMambaCacheAdapter(nn.Module):
    """Give the HF FalconMamba cache the names that the golden generator uses.

    ``vllm_neuron.accuracy`` passes ``past_key_values`` and reads
    ``outputs.past_key_values``. HF ``FalconMambaForCausalLM`` takes and
    returns ``cache_params``, and puts an unknown ``past_key_values`` argument
    in its ``**kwargs``, so without this adapter every decode step would start
    from an empty cache.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.config = model.config

    def forward(self, input_ids, past_key_values=None, use_cache=True, **kwargs):
        out = self.model(
            input_ids=input_ids,
            cache_params=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return SimpleNamespace(logits=out.logits, past_key_values=out.cache_params)


def load_reference_model(checkpoint: str, dtype: torch.dtype) -> nn.Module:
    """Load the HF ``FalconMambaForCausalLM`` reference in ``dtype`` on CPU."""
    from transformers import FalconMambaForCausalLM as HFFalconMambaForCausalLM

    model = HFFalconMambaForCausalLM.from_pretrained(checkpoint, dtype=dtype)
    return model.eval()


def golden_model_loader(model_checkpoint: str, dtype: torch.dtype, config=None):
    """``model_loader`` of ``get_cached_reference_goldens`` for FalconMamba.

    The default loader asks for the SDPA attention implementation, which a
    model without attention does not have, and it uses the
    ``past_key_values`` cache name. ``config`` is not needed: the checkpoint
    config is the model config.
    """
    del config
    return HFFalconMambaCacheAdapter(load_reference_model(model_checkpoint, dtype))


@torch.no_grad()
def hf_teacher_forced_logits(
    model: nn.Module, prompt: list[int], tokens: list[int]
) -> torch.Tensor:
    """Return the float32 logits that select each of ``tokens``.

    One prefill of the prompt, then one cached decode step for each of
    ``tokens[:-1]``, as ``generate_teacher_forced_logits`` of
    ``vllm_neuron.accuracy`` computes the golden logits. Row ``i`` holds the
    logits after the prompt and ``tokens[:i]``.
    """
    from vllm_neuron.accuracy.goldens.reference_logits import (
        generate_teacher_forced_logits,
    )

    adapter = HFFalconMambaCacheAdapter(model)
    logits = generate_teacher_forced_logits(
        adapter,
        torch.tensor([prompt], dtype=torch.long),
        torch.tensor(tokens, dtype=torch.long)[:, None],
    )
    return logits[:, 0].float()


# =============================================================================
# Paged-cache metadata
# =============================================================================


def layer_metadata(
    max_query_len: int, slot_mapping: torch.Tensor, block_table: torch.Tensor
) -> dict:
    """Build the metadata of one layer, in the same format as the model runner."""
    return {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "block_size": BLOCK_SIZE,
        "slot_mapping": slot_mapping,
        "block_table_tensor": block_table,
    }


def prefill_slots(blocks: list[int], start: int, num_real: int, bucket: int):
    """Return the slot mapping of a right-padded prefill chunk.

    Token ``i`` of the chunk has position ``start + i``. Padding tokens get the
    pad slot -1.
    """
    slots = torch.full((bucket,), -1, dtype=torch.int64)
    for i in range(num_real):
        pos = start + i
        slots[i] = blocks[pos // BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE
    return slots


def prefill_positions(start: int, num_real: int, bucket: int) -> torch.Tensor:
    """Return the positions of a right-padded prefill chunk.

    Padding tokens repeat the last real position.
    """
    positions = torch.arange(start, start + bucket, dtype=torch.int32)
    positions[num_real:] = start + num_real - 1
    return positions
