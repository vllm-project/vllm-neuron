# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Zamba2 contrib tests.

- The pinned ``config.json`` of ``Zyphra/Zamba2-7B-Instruct``, so that the
  config and mapping tests need no download.
- A random-weight tiny checkpoint with the Zamba2 paths of the 7B model: two
  shared transformer blocks that alternate over the hybrid layers, one MLP
  adapter for each hybrid layer, the per-layer ``linear``, two Mamba2 groups,
  tied embeddings, an index, and a second shard set that the index does not
  name.
- The HF ``Zamba2ForCausalLM`` reference and a teacher-forced forward.
- Sequential (token by token) references of the Mamba2 kernels.
- The paged-cache metadata of one layer, in the format of the model runner.
"""

import json
import os

import torch

MODEL_ID = "Zyphra/Zamba2-7B-Instruct"
HF_REVISION = "3146688c5286a3d1ac54ac287bc276b6803e193e"
CHECKPOINT_ENV = "ZAMBA2_CHECKPOINT"
ARCHITECTURE = "Zamba2ForCausalLM"
INDEX_NAME = "model.safetensors.index.json"

_HYBRID_LAYER_IDS = [6, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77]

# config.json of MODEL_ID at HF_REVISION. The file lists layers_block_type
# entry by entry; here the list is written from hybrid_layer_ids.
PINNED_CONFIG = {
    "architectures": ["Zamba2ForCausalLM"],
    "adapter_rank": 128,
    "add_bias_linear": False,
    "attention_dropout": 0.0,
    "attention_head_dim": 224,
    "attention_hidden_size": 7168,
    "bos_token_id": 1,
    "chunk_size": 256,
    "eos_token_id": 2,
    "ffn_hidden_size": 14336,
    "hidden_act": "gelu",
    "hidden_size": 3584,
    "hybrid_layer_ids": list(_HYBRID_LAYER_IDS),
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "kv_channels": 112,
    "layers_block_type": [
        "hybrid" if i in _HYBRID_LAYER_IDS else "mamba" for i in range(81)
    ],
    "mamba_d_conv": 4,
    "mamba_d_state": 64,
    "mamba_expand": 2,
    "mamba_headdim": 64,
    "mamba_ngroups": 2,
    "max_position_embeddings": 4096,
    "model_type": "zamba2",
    "n_mamba_heads": 112,
    "num_attention_heads": 32,
    "num_hidden_layers": 81,
    "num_key_value_heads": 32,
    "num_logits_to_keep": 1,
    "num_mem_blocks": 2,
    "num_query_groups": 32,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000,
    "time_step_floor": 0.0001,
    "time_step_limit": None,
    "time_step_max": 0.1,
    "time_step_min": 0.001,
    "transformers_version": "4.49.0.dev0",
    "use_cache": True,
    "use_conv_bias": True,
    "use_long_context": False,
    "use_mem_rope": True,
    "use_shared_attention_adapter": False,
    "use_shared_mlp_adapter": True,
    "vocab_size": 32000,
}

# The tensor-parallel degree of the integration test: 4 of the 32 attention
# heads (and KV heads) and 14 of the 112 Mamba heads on each rank.
DEVICE_TP = 8
# The cache block size of the tests. At TP 8 the Mamba2 state of one request
# needs a 64-token block (src/state_cache.py).
BLOCK_SIZE = 64

# The tiny checkpoint: hidden 224 gives the 224-dim attention head of the 7B
# model with 2 heads. 14 Mamba heads of 32 in 2 groups give 7 heads and one
# group on each rank at TP 2. Layers 1 and 3 are hybrid layers, so both
# shared blocks and two adapters are used. The vocabulary divides by 2 and 4.
TINY_OVERRIDES = {
    "hidden_size": 224,
    "intermediate_size": 256,
    "num_hidden_layers": 5,
    "layers_block_type": ["mamba", "hybrid", "mamba", "hybrid", "mamba"],
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "n_mamba_heads": 14,
    "mamba_headdim": 32,
    "mamba_d_state": 16,
    "mamba_ngroups": 2,
    "adapter_rank": 8,
    "vocab_size": 512,
    "max_position_embeddings": 1024,
}
TINY_TP = 2

# Keys of PINNED_CONFIG that the tiny HF config does not take from the 7B
# config.
_UNUSED_KEYS = (
    "architectures",
    "model_type",
    "transformers_version",
    "attention_hidden_size",
    "attention_head_dim",
    "kv_channels",
    "hybrid_layer_ids",
    "ffn_hidden_size",
    "num_query_groups",
)


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned Zamba2-7B-Instruct checkpoint.

    ``ZAMBA2_CHECKPOINT`` points at a checkpoint that is already on disk.
    Without it, download the JSON files and the indexed safetensors shards
    of the pinned revision from the HuggingFace Hub (about 15 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a directory with the checkpoint."
            )
        return path

    from huggingface_hub import hf_hub_download, snapshot_download

    index = hf_hub_download(MODEL_ID, INDEX_NAME, revision=HF_REVISION)
    with open(index) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=["*.json", *shards]
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def pinned_hf_config():
    """Return the HF ``Zamba2Config`` of the pinned ``config.json``."""
    from transformers import Zamba2Config as HFZamba2Config

    values = {k: v for k, v in PINNED_CONFIG.items() if k not in _UNUSED_KEYS}
    config = HFZamba2Config(**values)
    config.architectures = [ARCHITECTURE]
    return config


def tiny_hf_config(**overrides):
    """Return the HF ``Zamba2Config`` of the tiny checkpoint."""
    from transformers import Zamba2Config as HFZamba2Config

    values = {k: v for k, v in PINNED_CONFIG.items() if k not in _UNUSED_KEYS}
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFZamba2Config(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Zamba2 checkpoint in BF16 into ``directory``.

    The checkpoint is BF16, as Zamba2-7B-Instruct is. ``save_pretrained``
    writes the shared block weights once (under the first hybrid layer of
    each block), as in the 7B checkpoint, and no ``lm_head``. It writes
    sharded files with an index. A second shard set that the index does not
    name holds an ``lm_head.weight`` and different embedding values; a loader
    that reads it gives wrong logits.

    The norm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. ``A_log`` is the log of 1 to
    ``n_mamba_heads`` and ``dt_bias`` is the inverse softplus of a time step
    in [0.001, 0.1], as in the HF init. The projections have a larger scale
    than the HF init, so that the layers, not the tied embedding of the last
    token, decide the greedy tokens.
    """
    from safetensors.torch import save_file
    from transformers import Zamba2ForCausalLM as HFZamba2ForCausalLM

    torch.manual_seed(seed)
    config = tiny_hf_config(**overrides)
    model = HFZamba2ForCausalLM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or "layernorm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("A_log"):
                a = torch.arange(1, param.shape[0] + 1, dtype=torch.float32)
                param.copy_(torch.log(a))
            elif name.endswith("dt_bias"):
                dt = torch.exp(
                    torch.rand_like(param) * (torch.log(torch.tensor(0.1)) + 6.9) - 6.9
                )
                param.copy_(dt + torch.log(-torch.expm1(-dt)))
            elif name.endswith(".D"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif "conv1d" in name:
                param.normal_(0.0, 0.3)
            elif name.endswith("embed_tokens.weight"):
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.08)
    model = model.to(torch.bfloat16)
    model.save_pretrained(directory, max_shard_size="400KB")

    # The decoy shard set: same tensor names, other values, and an lm_head.
    # Its name sorts after the first indexed shard, as "*-of-00004" sorts
    # after "*-of-00003" in the 7B repository, so a reader of every file
    # takes the decoy values of the tensors in the first indexed shard.
    with open(os.path.join(directory, INDEX_NAME)) as f:
        weight_map = json.load(f)["weight_map"]
    num_shards = len(set(weight_map.values()))
    decoy = {
        name: torch.randn_like(tensor)
        for name, tensor in model.state_dict().items()
        if name in weight_map
    }
    decoy["lm_head.weight"] = torch.randn_like(model.lm_head.weight)
    save_file(
        {k: v.contiguous() for k, v in decoy.items()},
        os.path.join(directory, f"model-00001-of-{num_shards + 1:05d}.safetensors"),
    )
    return directory


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of the indexed shards, without the src loaders."""
    from safetensors.torch import load_file

    with open(os.path.join(checkpoint, INDEX_NAME)) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    tensors = {}
    for shard in shards:
        tensors.update(load_file(os.path.join(checkpoint, shard)))
    return tensors


# =============================================================================
# HF reference
# =============================================================================


def load_reference_model(checkpoint: str, dtype: torch.dtype):
    """Load the HF ``Zamba2ForCausalLM`` reference in ``dtype`` on CPU."""
    from transformers import Zamba2ForCausalLM as HFZamba2ForCausalLM

    model = HFZamba2ForCausalLM.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="eager"
    )
    return model.eval()


@torch.no_grad()
def hf_teacher_forced_logits(model, prompt: list[int], tokens: list[int]):
    """Return the FP32 logits that select each of ``tokens``.

    The prompt is prefilled in one forward, then each token runs one decode
    step with the cache, as in the golden generator. Row ``i`` holds the
    logits after the prompt and ``tokens[:i]``.
    """
    ids = torch.tensor([prompt], dtype=torch.long)
    out = model(input_ids=ids, use_cache=True, return_dict=True)
    rows = [out.logits[0, -1].float()]
    past = out.past_key_values
    for step, token in enumerate(tokens[:-1]):
        pos = len(prompt) + step
        out = model(
            input_ids=torch.tensor([[token]], dtype=torch.long),
            past_key_values=past,
            cache_position=torch.tensor([pos]),
            use_cache=True,
            return_dict=True,
        )
        past = out.past_key_values
        rows.append(out.logits[0, -1].float())
    return torch.stack(rows)


# =============================================================================
# Sequential Mamba2 references
# =============================================================================


def ssd_reference(x, dt, A, B, C, D, init_state=None):
    """Run the Mamba2 recurrence token by token in FP64.

    Args:
        x: ``[T, H * P]``. dt: ``[T, H]``. A, D: ``[H]``. B, C: ``[T, N]``.
        init_state: Optional ``[H, N, P]``.

    Returns:
        ``(y [T, H * P], final_state [H, N, P])`` in FP64.
    """
    T, H = dt.shape
    N = B.shape[1]
    P = x.shape[1] // H
    xs = x.double().view(T, H, P)
    state = (
        torch.zeros(H, N, P, dtype=torch.float64)
        if init_state is None
        else init_state.double().clone()
    )
    ys = []
    for t in range(T):
        decay = torch.exp(dt[t].double() * A.double()).view(H, 1, 1)
        upd = B[t].double().view(1, N, 1) * (dt[t].double().view(H, 1) * xs[t]).view(
            H, 1, P
        )
        state = decay * state + upd
        y = (
            torch.einsum("n,hnp->hp", C[t].double(), state)
            + D.double().view(H, 1) * xs[t]
        )
        ys.append(y.reshape(H * P))
    return torch.stack(ys), state


def conv_reference(x, weight, bias, conv_state=None):
    """Causal depthwise conv with bias and SiLU in FP64. x: ``[T, C]``."""
    T, C = x.shape
    K = weight.shape[1]
    prior = (
        torch.zeros(C, K - 1, dtype=torch.float64)
        if conv_state is None
        else conv_state.double()
    )
    xpad = torch.cat([prior, x.double().t()], dim=1)
    out = torch.zeros(C, T, dtype=torch.float64)
    for k in range(K):
        out += weight[:, k : k + 1].double() * xpad[:, k : k + T]
    return torch.nn.functional.silu(out + bias.double().view(C, 1)).t()


# =============================================================================
# Paged-cache metadata
# =============================================================================


def layer_metadata(
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int = BLOCK_SIZE,
) -> dict:
    """Build the metadata of one layer, in the same format as the model runner."""
    return {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "block_size": block_size,
        "slot_mapping": slot_mapping,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[1],
    }


def prefill_slots(
    blocks: list[int], num_real: int, bucket: int, block_size: int = BLOCK_SIZE
) -> torch.Tensor:
    """Return the slot mapping of a right-padded prefill from position 0."""
    slots = torch.full((bucket,), -1, dtype=torch.int64)
    for pos in range(num_real):
        slots[pos] = blocks[pos // block_size] * block_size + pos % block_size
    return slots
