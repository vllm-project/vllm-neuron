# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the HY-V3 unit tests.

This module gives:
  - A tiny HF config with the HY-V3 structure (a dense layer 0, then MoE).
  - ``FakeSafeSlice`` and ``load_weights_from_slices``, which drive the weight
    loaders of a module from in-memory tensors.
  - An independent torch reference of the HY-V3 RMSNorm, MLP, router and MoE
    blocks. The reference follows the formulas of the HF ``modeling_hy_v3.py``
    and does not use code from ``src/``.

Load this file by its location (see ``load_test_utils`` in the tests), so that
it does not collide with the helpers of another contrib folder.
"""

import contextlib
from unittest.mock import MagicMock

import torch
from torch import nn

# A tiny geometry with the HY-V3 structure (dense layer 0, then MoE layers).
TINY_HF_CONFIG = {
    "architectures": ["HYV3ForCausalLM"],
    "model_type": "hy_v3",
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "rms_norm_eps": 1e-5,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_shared_experts": 1,
    "router_scaling_factor": 2.826,
    "first_k_dense_replace": 1,
    "torch_dtype": "bfloat16",
}


class FakeSafeSlice:
    """Stand-in for a safetensors slice, backed by a ``torch.Tensor``.

    It supports slicing and the shape and dtype queries that the weight
    loaders use.
    """

    __slots__ = ("_t",)

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def __getitem__(self, idx):
        return self._t[idx]

    def get_shape(self):
        return list(self._t.shape)

    def get_dtype(self):
        return str(self._t.dtype).replace("torch.", "")


def load_weights_from_slices(
    module: nn.Module,
    slice_map: dict[str, FakeSafeSlice],
    mappings: dict,
    rank: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """Run the weight loader of each parameter of ``module`` on in-memory slices.

    Returns a rank-local state dict for ``module.load_state_dict(..., assign=True)``.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    state_dict: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        checkpoint_keys = mappings.get(name, name)
        if not isinstance(checkpoint_keys, list):
            checkpoint_keys = [checkpoint_keys]
        slices = [slice_map[k] for k in checkpoint_keys]
        loader = get_weight_loader(param)
        state_dict[name] = loader.load(slices, rank).to(device)
    return state_dict


@contextlib.contextmanager
def mock_vllm_config(ep_enabled: bool, dp_size: int = 1):
    """Set a mock vLLM config so that ``HYV3Experts`` can read the EP/DP settings.

    Construct the module inside this context. The context restores the real
    function at exit. A pooled worker keeps its module state between tests, and
    the parallel-state setup of the next test reads the real vLLM config.
    """
    import vllm.config as vllm_config_module

    mock_config = MagicMock()
    mock_config.parallel_config.enable_expert_parallel = ep_enabled
    mock_config.parallel_config.data_parallel_size = dp_size
    original = vllm_config_module.get_current_vllm_config
    vllm_config_module.get_current_vllm_config = lambda: mock_config
    try:
        yield mock_config
    finally:
        vllm_config_module.get_current_vllm_config = original


# =============================================================================
# Independent reference (HF formulas)
# =============================================================================


def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """HF HYV3RMSNorm: normalize in float32, cast, then multiply by the weight."""
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(variance + eps)
    return weight * xf.to(input_dtype)


def ref_mlp(
    x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor
) -> torch.Tensor:
    """HF HYV3MLP with the HF weight layout ``[I, H]``, ``[I, H]``, ``[H, I]``."""
    gate = nn.functional.linear(x, gate_w)
    up = nn.functional.linear(x, up_w)
    return nn.functional.linear(nn.functional.silu(gate) * up, down_w)


def ref_route(
    x: torch.Tensor,
    router_w: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF HYV3TopKRouter. Returns the top-k indices and the top-k weights."""
    logits = nn.functional.linear(x.to(torch.float32), router_w.to(torch.float32))
    scores = torch.sigmoid(logits)
    _, idx = torch.topk(
        scores + expert_bias.to(torch.float32), top_k, dim=-1, sorted=False
    )
    weights = scores.gather(1, idx)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return idx, weights * scaling_factor


def ref_moe(x: torch.Tensor, w: dict, cfg: dict) -> torch.Tensor:
    """HF HYV3MoE for a ``[T, H]`` input.

    Args:
        x: ``[T, H]`` in the compute dtype.
        w: ``router``, ``expert_bias``, ``gate`` ``[E, I, H]``, ``up``
            ``[E, I, H]``, ``down`` ``[E, H, I]``, and ``shared_gate``,
            ``shared_up``, ``shared_down`` (HF layout).
        cfg: ``num_experts_per_tok`` and ``router_scaling_factor``.
    """
    idx, weights = ref_route(
        x,
        w["router"],
        w["expert_bias"],
        cfg["num_experts_per_tok"],
        cfg["router_scaling_factor"],
    )
    weights = weights.to(x.dtype)
    routed = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        token_ids, slot = torch.where(idx == e)
        expert_out = ref_mlp(x[token_ids], w["gate"][e], w["up"][e], w["down"][e])
        routed.index_add_(0, token_ids, expert_out * weights[token_ids, slot, None])
    shared = ref_mlp(x, w["shared_gate"], w["shared_up"], w["shared_down"])
    return routed + shared


def moe_checkpoint_keys(layer_idx: int, num_experts: int) -> dict[str, list[str]]:
    """Return the checkpoint keys of one MoE block, grouped by reference name."""
    p = f"model.layers.{layer_idx}.mlp"
    return {
        "router": [f"{p}.router.gate.weight"],
        "expert_bias": [f"{p}.expert_bias"],
        "gate": [f"{p}.experts.{e}.gate_proj.weight" for e in range(num_experts)],
        "up": [f"{p}.experts.{e}.up_proj.weight" for e in range(num_experts)],
        "down": [f"{p}.experts.{e}.down_proj.weight" for e in range(num_experts)],
        "shared_gate": [f"{p}.shared_mlp.gate_proj.weight"],
        "shared_up": [f"{p}.shared_mlp.up_proj.weight"],
        "shared_down": [f"{p}.shared_mlp.down_proj.weight"],
    }


def moe_module_mappings(layer_idx: int, num_experts: int) -> dict:
    """Return the ``HYV3MoE`` parameter-name to checkpoint-key mappings."""
    keys = moe_checkpoint_keys(layer_idx, num_experts)
    return {
        "router_weight": keys["router"][0],
        "expert_bias": keys["expert_bias"][0],
        "experts.gate_up_proj_weight": keys["gate"] + keys["up"],
        "experts.down_proj_weight": keys["down"],
        "shared_experts.gate_proj_weight": keys["shared_gate"][0],
        "shared_experts.up_proj_weight": keys["shared_up"][0],
        "shared_experts.down_proj_weight": keys["shared_down"][0],
    }


def dense_mlp_module_mappings(layer_idx: int) -> dict:
    """Return the ``HYV3MLP`` parameter-name to checkpoint-key mappings."""
    p = f"model.layers.{layer_idx}.mlp"
    return {
        "gate_proj_weight": f"{p}.gate_proj.weight",
        "up_proj_weight": f"{p}.up_proj.weight",
        "down_proj_weight": f"{p}.down_proj.weight",
    }


def cast_like_load_weights(state_dict: dict, dtype: torch.dtype) -> dict:
    """Apply the dtype rule of ``HYV3ForCausalLM.load_weights``.

    The expert bias stays in float32. All other tensors use ``dtype``.
    """
    out = {}
    for name, tensor in state_dict.items():
        target = torch.float32 if name.endswith("expert_bias") else dtype
        out[name] = tensor.to(target) if tensor.dtype != target else tensor
    return out


def sample_input(seed: int, shape: list[int]) -> torch.Tensor:
    """Return a seeded float32 input with values in [-1, 1)."""
    torch.manual_seed(seed)
    return torch.rand(shape, dtype=torch.float32) * 2 - 1
