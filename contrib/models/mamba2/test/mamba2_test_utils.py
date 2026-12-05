# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Mamba-2 (Mamba-Codestral-7B) contrib tests.

- The pinned ``config.json`` of ``mistralai/Mamba-Codestral-7B-v0.1``, so that
  the config tests need no download.
- A random-weight tiny checkpoint with the Mamba-2 paths of Mamba-Codestral:
  SSM groups, the conv bias, ``conv_kernel`` 4, untied embeddings, BF16
  weights, HF shards with an index, and a second weight file that the index
  does not name.
- The HF ``Mamba2ForCausalLM`` reference with the group gated RMSNorm: a
  loader for the golden cache and a teacher-forced full-sequence forward.
- The checkpoint resolver of the integration test.
"""

import json
import os
from types import SimpleNamespace

import torch
from torch import nn

MODEL_ID = "mistralai/Mamba-Codestral-7B-v0.1"
HF_REVISION = "4f086c08c1e0f07bdc50ca25125dbbf7475d21da"
CHECKPOINT_ENV = "MAMBA2_CODESTRAL_CHECKPOINT"
ARCHITECTURE = "Mamba2ForCausalLM"

# The files of the pinned revision that the tests read: the config, the
# tokenizer, the index and the three HF shards. ``consolidated.safetensors``
# (a second copy of the weights in another format) is left out.
CHECKPOINT_PATTERNS = ["*.json", "model-*.safetensors"]

# config.json of MODEL_ID at HF_REVISION, without its "_name_or_path" entry.
PINNED_CONFIG = {
    "architectures": ["Mamba2ForCausalLM"],
    "bos_token_id": 0,
    "chunk_size": 256,
    "conv_kernel": 4,
    "eos_token_id": 0,
    "expand": 2,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.1,
    "intermediate_size": 8192,
    "layer_norm_epsilon": 1e-05,
    "model_type": "mamba2",
    "n_groups": 8,
    "norm_before_gate": True,
    "num_heads": 128,
    "num_hidden_layers": 64,
    "pad_token_id": 0,
    "rescale_prenorm_residual": False,
    "residual_in_fp32": True,
    "rms_norm": True,
    "state_size": 128,
    "tie_word_embeddings": False,
    "time_step_floor": 0.0001,
    "time_step_init_scheme": "random",
    "time_step_limit": [0.0, float("inf")],
    "time_step_max": 0.1,
    "time_step_min": 0.001,
    "time_step_rank": 256,
    "time_step_scale": 1.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.44.0.dev0",
    "use_bias": False,
    "use_cache": True,
    "use_conv_bias": True,
    "vocab_size": 32768,
}

# The tensor-parallel degree of the integration test. Mamba-Codestral has 128
# heads in 8 SSM groups and a vocabulary of 32,768: TP 8 gives one group, 16
# heads (1,024 channels) and 4,096 vocabulary rows on each rank.
DEVICE_TP = 8

# The tiny checkpoint: 8 heads of 32 channels in 2 SSM groups of 128 channels
# (one group and one 128-channel tile of the scan kernel on each rank at
# TP 2), a 16-wide state, 3 layers and a vocabulary of 512.
TINY_OVERRIDES = {
    "hidden_size": 128,
    "expand": 2,
    "num_heads": 8,
    "head_dim": 32,
    "n_groups": 2,
    "state_size": 16,
    "num_hidden_layers": 3,
    "time_step_rank": 8,
    "vocab_size": 512,
    "chunk_size": 64,
}
TINY_TP = 2
# A second weight file of the tiny checkpoint that the index does not name.
UNINDEXED_FILE = "consolidated.safetensors"

# Keys of PINNED_CONFIG that the HF config class does not take.
_UNUSED_KEYS = (
    "architectures",
    "model_type",
    "transformers_version",
    "torch_dtype",
    "intermediate_size",
)


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned Mamba-Codestral checkpoint.

    ``MAMBA2_CODESTRAL_CHECKPOINT`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace Hub:
    the JSON files and the three HF shards (about 14.6 GB).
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
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def tiny_hf_config(**overrides):
    """Return the HF ``Mamba2Config`` of the tiny checkpoint."""
    from transformers import Mamba2Config as HFMamba2Config

    values = {k: v for k, v in PINNED_CONFIG.items() if k not in _UNUSED_KEYS}
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFMamba2Config(**values)
    config.architectures = [ARCHITECTURE]
    config.torch_dtype = torch.bfloat16
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Mamba-2 checkpoint in BF16 into ``directory``.

    The weights are saved as HF shards with ``model.safetensors.index.json``,
    as Mamba-Codestral is, plus ``UNINDEXED_FILE``: a copy of the weights with
    the same tensor names and zero values, which the index does not name.

    The norm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. ``A_log`` keeps the HF init (log of 1 to
    ``num_heads``) and ``dt_bias`` is the inverse softplus of a time step in
    [0.001, 0.1], so the recurrence has the decay range of a trained Mamba-2.
    The projections have a larger scale than the HF init, so the mixers decide
    the greedy tokens, and the tokens of a generation differ from step to step.
    """
    from safetensors.torch import save_file
    from transformers import Mamba2ForCausalLM as HFMamba2ForCausalLM

    torch.manual_seed(seed)
    config = tiny_hf_config(**overrides)
    model = HFMamba2ForCausalLM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("A_log"):
                a = torch.arange(1, param.numel() + 1, dtype=torch.float32)
                param.copy_(torch.log(a))
            elif name.endswith("dt_bias"):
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
    model = model.to(torch.bfloat16)
    model.save_pretrained(directory, max_shard_size="200KB")
    if not os.path.isfile(os.path.join(directory, "model.safetensors.index.json")):
        raise RuntimeError("The tiny checkpoint has no index. Lower max_shard_size.")
    zeros = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    save_file(zeros, os.path.join(directory, UNINDEXED_FILE))
    return directory


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of the indexed shards without the src loaders."""
    from safetensors.torch import load_file

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    tensors = {}
    for name in files:
        tensors.update(load_file(os.path.join(checkpoint, name)))
    return tensors


# =============================================================================
# HF reference
# =============================================================================


class GroupGatedRMSNorm(nn.Module):
    """Gated RMSNorm over each SSM group, with the HF dtype behavior.

    The transformers 5.17 ``MambaRMSNormGated`` normalizes the full
    intermediate width. The Mamba-2 reference implementation
    (``RMSNormGated(group_size=intermediate_size // ngroups)``) and vLLM's
    ``Mixer2RMSNormGated`` normalize each group, as the implementation in
    ``src/`` does.
    """

    def __init__(self, weight: nn.Parameter, eps: float, n_groups: int):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps
        self.n_groups = n_groups

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        if gate is not None:
            hidden_states = hidden_states * nn.functional.silu(gate.to(torch.float32))
        shape = hidden_states.shape
        grouped = hidden_states.reshape(*shape[:-1], self.n_groups, -1)
        variance = grouped.pow(2).mean(-1, keepdim=True)
        grouped = grouped * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * grouped.reshape(shape).to(input_dtype)


def use_group_norm(model: nn.Module) -> nn.Module:
    """Give each mixer of an HF ``Mamba2ForCausalLM`` the group gated RMSNorm."""
    n_groups = model.config.n_groups
    replaced = 0
    for module in model.modules():
        if type(module).__name__ == "Mamba2Mixer":
            module.norm = GroupGatedRMSNorm(
                module.norm.weight, module.norm.variance_epsilon, n_groups
            )
            replaced += 1
    if replaced != model.config.num_hidden_layers:
        raise RuntimeError(
            f"Replaced the norm of {replaced} mixers, but the config has "
            f"{model.config.num_hidden_layers} layers."
        )
    return model


class HFMamba2CacheAdapter(nn.Module):
    """Give the HF Mamba-2 cache the names that the golden generator uses.

    ``vllm_neuron.accuracy`` passes ``past_key_values`` and reads
    ``outputs.past_key_values``. HF ``Mamba2ForCausalLM`` takes and returns
    ``cache_params``, and puts an unknown ``past_key_values`` argument in its
    ``**kwargs``, so without this adapter every decode step would start from an
    empty cache.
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
    """Load the HF ``Mamba2ForCausalLM`` reference with the group norm on CPU."""
    from transformers import Mamba2ForCausalLM as HFMamba2ForCausalLM

    model = HFMamba2ForCausalLM.from_pretrained(checkpoint, dtype=dtype)
    return use_group_norm(model).eval()


def golden_model_loader(model_checkpoint: str, dtype: torch.dtype, config=None):
    """``model_loader`` of ``get_cached_reference_goldens`` for Mamba-2.

    The default loader asks for the SDPA attention implementation, which HF
    ``Mamba2ForCausalLM`` has no use for, and it uses the ``past_key_values``
    cache name. ``config`` is not needed: the checkpoint config is the model
    config.
    """
    del config
    return HFMamba2CacheAdapter(load_reference_model(model_checkpoint, dtype))


@torch.no_grad()
def hf_teacher_forced_logits(
    model: nn.Module, prompt: list[int], tokens: list[int]
) -> torch.Tensor:
    """Return the float32 logits that select each of ``tokens``.

    One full-sequence forward over the prompt and the tokens, without a cache.
    Row ``i`` holds the logits after the prompt and ``tokens[:i]``.
    """
    ids = torch.tensor([prompt + tokens[:-1]], dtype=torch.long)
    logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]
