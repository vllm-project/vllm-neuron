# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the LFM2-MoE unit tests.

Load this module with ``_local_src.load_test_utils()``. It holds the published
``config.json`` of the checkpoint, the device geometry (TP 16 with EP 16), a
stand-in for the vLLM TP and EP groups, a meta-device model builder and an
independent float64 reference of the ShortConv core.
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch


def _load_local_src():
    name = "contrib_lfm2_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

#: Module name of ``src/model.py``, for ``mock.patch`` targets.
SRC_MODEL = f"{_local_src.SRC_PACKAGE}.model"

ARCHITECTURE = "Lfm2MoeForCausalLM"
HF_MODEL_ID = "LiquidAI/LFM2-8B-A1B"
HF_REVISION = "7ed1404fdf502a5446c1b67d4fe1533158d6f2ad"

#: The device geometry of the README and the integration test: one
#: trn2.48xlarge, TP 16 with EP 16.
DEVICE_TP = 16

#: ``config.json`` of the checkpoint at :data:`HF_REVISION`.
LFM2_MOE_CONFIG: dict = {
    "architectures": ["Lfm2MoeForCausalLM"],
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "dtype": "bfloat16",
    "eos_token_id": 7,
    "hidden_size": 2048,
    "intermediate_size": 7168,
    "layer_types": [
        "full_attention" if i in (2, 6, 10, 14, 18, 21) else "conv" for i in range(24)
    ],
    "max_position_embeddings": 128000,
    "model_type": "lfm2_moe",
    "moe_intermediate_size": 1792,
    "norm_eps": 1e-05,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_dense_layers": 2,
    "num_experts": 32,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "routed_scaling_factor": 1.0,
    "transformers_version": "4.57.0.dev0",
    "use_cache": True,
    "use_expert_bias": True,
    "vocab_size": 65536,
}

#: Tensor and parameter counts of the checkpoint at :data:`HF_REVISION`, from
#: its safetensors metadata on the Hugging Face Hub: 8,339,929,856 BF16
#: parameters and 704 FP32 parameters (the 22 ``expert_bias`` tensors of 32
#: experts). The checkpoint has no ``lm_head.weight`` (tied embeddings).
NUM_CHECKPOINT_TENSORS = 2302
NUM_BF16_PARAMETERS = 8_339_929_856
NUM_FP32_PARAMETERS = 704


def expected_checkpoint_shapes() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return ``name -> (shape, dtype)`` of each checkpoint tensor.

    Built from the HF module names and shapes of ``Lfm2MoeForCausalLM``.
    """
    cfg = LFM2_MOE_CONFIG
    h = cfg["hidden_size"]
    d = h // cfg["num_attention_heads"]
    kv = cfg["num_key_value_heads"] * d
    k = cfg["conv_L_cache"]
    bf16 = torch.bfloat16
    shapes = {
        "model.embed_tokens.weight": ((cfg["vocab_size"], h), bf16),
        "model.embedding_norm.weight": ((h,), bf16),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        shapes[f"{p}.operator_norm.weight"] = ((h,), bf16)
        shapes[f"{p}.ffn_norm.weight"] = ((h,), bf16)
        if kind == "full_attention":
            a = f"{p}.self_attn"
            shapes[f"{a}.q_proj.weight"] = ((h, h), bf16)
            shapes[f"{a}.k_proj.weight"] = ((kv, h), bf16)
            shapes[f"{a}.v_proj.weight"] = ((kv, h), bf16)
            shapes[f"{a}.out_proj.weight"] = ((h, h), bf16)
            shapes[f"{a}.q_layernorm.weight"] = ((d,), bf16)
            shapes[f"{a}.k_layernorm.weight"] = ((d,), bf16)
        else:
            shapes[f"{p}.conv.in_proj.weight"] = ((3 * h, h), bf16)
            shapes[f"{p}.conv.conv.weight"] = ((h, 1, k), bf16)
            shapes[f"{p}.conv.out_proj.weight"] = ((h, h), bf16)
        ff = f"{p}.feed_forward"
        if i < cfg["num_dense_layers"]:
            inter = cfg["intermediate_size"]
            shapes[f"{ff}.w1.weight"] = ((inter, h), bf16)
            shapes[f"{ff}.w3.weight"] = ((inter, h), bf16)
            shapes[f"{ff}.w2.weight"] = ((h, inter), bf16)
        else:
            inter = cfg["moe_intermediate_size"]
            shapes[f"{ff}.gate.weight"] = ((cfg["num_experts"], h), bf16)
            shapes[f"{ff}.expert_bias"] = ((cfg["num_experts"],), torch.float32)
            for e in range(cfg["num_experts"]):
                shapes[f"{ff}.experts.{e}.w1.weight"] = ((inter, h), bf16)
                shapes[f"{ff}.experts.{e}.w3.weight"] = ((inter, h), bf16)
                shapes[f"{ff}.experts.{e}.w2.weight"] = ((h, inter), bf16)
    return shapes


def expected_checkpoint_keys() -> set[str]:
    """Return the tensor names of the checkpoint."""
    return set(expected_checkpoint_shapes())


class FakeSafeSlice:
    """The ``get_shape()`` and ``__getitem__`` interface of a safetensors slice."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self._tensor.shape)

    def get_dtype(self) -> str:
        return str(self._tensor.dtype).removeprefix("torch.")

    def __getitem__(self, index):
        return self._tensor[index]


def fake_group(world_size: int, rank: int) -> MagicMock:
    """Return a stand-in for a vLLM group coordinator. It has no device group."""
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = rank
    group.device_group = None
    return group


@contextlib.contextmanager
def lfm2_parallel_context(world_size: int, rank: int, enable_ep: bool = True):
    """Patch the TP and EP lookups that the LFM2-MoE modules read at construction.

    With ``enable_ep``, the routed experts use pure EP (EP = TP = ``world_size``).
    """
    tp_group = fake_group(world_size, rank)
    vllm_config = MagicMock()
    vllm_config.parallel_config.enable_expert_parallel = enable_ep
    state = "vllm_neuron.parallel.neuron_parallel_state"
    with (
        patch(f"{SRC_MODEL}.get_tp_group", return_value=tp_group),
        patch("vllm.config.get_current_vllm_config", return_value=vllm_config),
        patch(f"{state}.get_neuron_ep_degree", return_value=world_size),
        patch(f"{state}.get_neuron_ep_rank", return_value=rank),
        patch(f"{state}.get_neuron_ep_tp_group", return_value=fake_group(1, 0)),
    ):
        yield


def lfm2_config(**overrides):
    """Return an ``Lfm2MoeConfig`` for the checkpoint, with optional overrides."""
    Lfm2MoeConfig = _local_src.load("config").Lfm2MoeConfig
    cfg = dict(LFM2_MOE_CONFIG)
    cfg.update(overrides)
    return Lfm2MoeConfig.from_configs(cfg)


def build_meta_model(world_size: int, rank: int, enable_ep: bool = True, config=None):
    """Build the full LFM2-MoE model on the meta device for one rank."""
    Model = _local_src.load("model").Lfm2MoeForCausalLM
    config = config if config is not None else lfm2_config()
    with torch.device("meta"), lfm2_parallel_context(world_size, rank, enable_ep):
        return Model(config)


def causal_short_conv_reference(
    bcx: torch.Tensor, prior: torch.Tensor, conv_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent float64 reference of the LFM2 ShortConv core for one sequence.

    HF ``Lfm2MoeShortConv`` runs ``nn.Conv1d(groups=C, padding=K-1)`` on
    ``B * x`` and keeps the first ``S`` outputs. The ``prior`` rows replace the
    zero left padding.

    Args:
        bcx: ``[S, 3 * C]`` in the order ``B | C | x``.
        prior: ``[K - 1, C]`` ``B * x`` of the positions before the first token.
        conv_weight: ``[C, K]``.

    Returns:
        ``(y, bx)`` in float64, both ``[S, C]`` (token-major).
    """
    channels = bcx.shape[-1] // 3
    b, c, x = bcx.double().split(channels, dim=-1)
    bx = b * x
    ext = torch.cat([prior.double(), bx], dim=0).t().unsqueeze(0)  # [1, C, K-1+S]
    w = conv_weight.double().unsqueeze(1)  # [C, 1, K]
    conv = torch.nn.functional.conv1d(ext, w, groups=channels)[0].t()  # [S, C]
    return c * conv, bx
