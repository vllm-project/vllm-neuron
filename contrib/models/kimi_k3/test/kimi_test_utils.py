# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the Kimi-K3 contrib tests.

* Tiny Kimi-K3 / Kimi-K3.1 text configs with the layer mix of the release
  (KDA + MLA, DSA on the MLA layers of K3.1, dense layer 0, latent MoE, AttnRes).
* A random-weight tiny checkpoint in the layout of the release checkpoint
  (``language_model.`` prefix, per-expert ``w1/w2/w3``, optional compressed-tensors
  MXFP4 experts packed with ``compressed_tensors`` helpers).
* The HF reference: Moonshot's ``modeling_kimi_linear.py`` loaded from
  ``$KIMI_K3_HF_DIR`` (the Hugging Face repo files), with
  - fla's KDA kernels replaced by fla's own torch references
    (``naive_recurrent_kda``, ``naive_kda_lowerbound_gate``), plus a torch
    l2norm, short convolution and gated RMSNorm with fla's math (fla's
    kernels are Triton and need a GPU);
  - small transformers-5 shims (``OutputRecorder``, ``check_model_inputs``,
    ``create_causal_mask``) that do not touch the math.
  The reference does not use any code under ``src/``.
* A single-rank vLLM distributed environment and a mock of the current vLLM
  config for model construction outside the engine.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import sys
import types

import torch
import torch.nn.functional as F

HF_DIR_ENV = "KIMI_K3_HF_DIR"  # Kimi-K3 HF repo files (modeling_kimi_linear.py, ...)
HF_K31_DIR_ENV = "KIMI_K31_HF_DIR"  # Kimi-K3.1 HF repo files (configuration_kimi_k3.py)

BLOCK_SIZE = 32

# The text_config fields of moonshotai/Kimi-K3 config.json that the model reads.
RELEASE_TEXT_CONFIG = {
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "attn_res_block_size": 12,
    "bos_token_id": 163584,
    "eos_token_id": 163586,
    "pad_token_id": 163839,
    "first_k_dense_replace": 1,
    "hidden_act": "situ",
    "hidden_size": 7168,
    "intermediate_size": 33792,
    "kv_lora_rank": 512,
    "latent_moe_use_norm": True,
    "linear_attn_config": {
        "full_attn_layers": list(range(4, 93, 4)) + [93],
        "gate_lower_bound": -5.0,
        "head_dim": 128,
        "kda_layers": [i for i in range(1, 92) if i % 4],
        "num_heads": 96,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    },
    "max_position_embeddings": 1048576,
    "mla_use_nope": True,
    "mla_use_output_gate": True,
    "model_type": "kimi_linear",
    "moe_intermediate_size": 3072,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "num_attention_heads": 96,
    "num_expert_group": 1,
    "num_experts": 896,
    "num_experts_per_token": 16,
    "num_hidden_layers": 93,
    "num_key_value_heads": 96,
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 2,
    "q_lora_rank": 1536,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-05,
    "routed_expert_hidden_size": 3584,
    "routed_scaling_factor": 1.0,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_grouped_topk": True,
    "v_head_dim": 128,
    "vocab_size": 163840,
    "torch_dtype": "bfloat16",
}

RELEASE_QUANTIZATION_CONFIG = {
    "config_groups": {
        "group_0": {
            "format": "mxfp4-pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": 32,
                "num_bits": 4,
                "observer": "minmax",
                "observer_kwargs": {},
                "scale_dtype": "torch.uint8",
                "strategy": "group",
                "symmetric": True,
                "type": "float",
                "zp_dtype": None,
            },
        }
    },
    "format": "mxfp4-pack-quantized",
    "global_compression_ratio": None,
    "ignore": [
        "re:.*self_attn.*",
        "re:.*shared_experts.*",
        "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
        "re:.*lm_head.*",
        "re:.*vision_tower.*",
        "re:.*mm_projector.*",
    ],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}

# Kimi-K3.1 dsa_config (moonshotai/Kimi-K3.1-Pro config.json).
RELEASE_DSA_CONFIG = {
    "dsa_layers": list(range(4, 93, 4)) + [93],
    "index_topk": 2048,
    "index_head_dim": 128,
    "index_num_heads": 32,
    "index_rope_dim": 0,
    "index_k_norm_type": "layernorm",
    "index_topk_freq": 1,
    "index_skip_topk_offset": 1,
}

# Tiny model: 6 layers, 1-based KDA at 1, 2, 3, 5 and MLA at 4, 6 (0-based MLA 3, 5),
# like the release (every 4th layer and the last). Layer 0 is dense; AttnRes block 2.
TINY_TEXT_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 6,
    "attn_res_block_size": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 64,
    "kv_lora_rank": 32,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "linear_attn_config": {
        "full_attn_layers": [4, 6],
        "gate_lower_bound": -5.0,
        "head_dim": 32,
        "kda_layers": [1, 2, 3, 5],
        "num_heads": 4,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    },
    "moe_intermediate_size": 64,
    "num_experts": 8,
    "num_experts_per_token": 2,
    "routed_expert_hidden_size": 128,
    "bos_token_id": 510,
    "eos_token_id": 511,
    "pad_token_id": 0,
}
# 32 indexer heads as in the release: with few heads, ``relu`` zeroes all head terms
# of many keys, and the resulting exact ties at score 0 make the top-k choice
# implementation-defined (any order is correct, but two sides would disagree).
TINY_DSA_OVERRIDES = {
    "dsa_layers": [4, 6],
    "index_topk": 16,
    "index_head_dim": 32,
    "index_num_heads": 32,
}


def tiny_text_config(k31: bool = False, mxfp4: bool = True, **overrides) -> dict:
    cfg = copy.deepcopy(RELEASE_TEXT_CONFIG)
    cfg.update(copy.deepcopy(TINY_TEXT_OVERRIDES))
    if mxfp4:
        cfg["quantization_config"] = copy.deepcopy(RELEASE_QUANTIZATION_CONFIG)
    if k31:
        dsa = copy.deepcopy(RELEASE_DSA_CONFIG)
        dsa.update(TINY_DSA_OVERRIDES)
        cfg["dsa_config"] = dsa
    cfg.update(overrides)
    return cfg


def release_text_config(k31: bool = False) -> dict:
    cfg = copy.deepcopy(RELEASE_TEXT_CONFIG)
    cfg["quantization_config"] = copy.deepcopy(RELEASE_QUANTIZATION_CONFIG)
    if k31:
        cfg["dsa_config"] = copy.deepcopy(RELEASE_DSA_CONFIG)
    return cfg


def top_config(text: dict, k31: bool = False) -> dict:
    """The top-level ``config.json`` dict (KimiK3Config) around a text config."""
    out = {
        "architectures": ["KimiK31ForConditionalGeneration" if k31 else "KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k31" if k31 else "kimi_k3",
        "text_config": text,
        "tie_word_embeddings": False,
        "bos_token_id": text["bos_token_id"],
        "eos_token_id": text["eos_token_id"],
        "pad_token_id": text["pad_token_id"],
        "torch_dtype": "bfloat16",
    }
    if k31:
        out["auto_map"] = {"AutoConfig": "configuration_kimi_k3.KimiK3Config"}
    return out


def vllm_hf_config(text: dict):
    """The top-level config object as vLLM parses ``model_type: kimi_k3``."""
    from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

    return KimiK3Config(text_config=copy.deepcopy(text))


# =============================================================================
# MXFP4 (test-side packer; dequant reference from compressed_tensors)
# =============================================================================


def mxfp4_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[N, K]`` to compressed-tensors MXFP4 ``(packed [N, K/2], scale [N, K/32])``."""
    from compressed_tensors.compressors.mx_utils import compress_mx_scale
    from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8

    n, k = w.shape
    g = w.float().view(n, k // 32, 32)
    amax = g.abs().amax(-1).clamp(min=2.0**-100)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))  # E8M0, max |x/scale| <= 6
    packed = pack_fp4_to_uint8((g / scale[..., None]).view(n, k))
    return packed, compress_mx_scale(scale, torch.uint8)


def mxfp4_dequant_reference(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """compressed_tensors' MXFP4 dequant (``unpack_fp4_from_uint8`` x ``decompress_mx_scale``)."""
    from compressed_tensors.compressors.mx_utils import decompress_mx_scale
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    n, half = packed.shape
    k = 2 * half
    values = unpack_fp4_from_uint8(packed, n, k, dtype=torch.float32).view(n, k // 32, 32)
    return (values * decompress_mx_scale(scale).float()[..., None]).view(n, k)


# =============================================================================
# HF reference
# =============================================================================


def hf_dir(env: str = HF_DIR_ENV) -> str:
    import pytest

    path = os.environ.get(env)
    if not path or not os.path.isfile(os.path.join(path, "configuration_kimi_k3.py")):
        pytest.skip(f"Set {env} to the Hugging Face repo files of the model.")
    return path


class _TorchShortConvolution(torch.nn.Conv1d):
    """fla ``ShortConvolution`` (depthwise causal conv + SiLU) in torch, no cache path."""

    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **kwargs):
        super().__init__(
            hidden_size, hidden_size, kernel_size, padding=kernel_size - 1,
            groups=hidden_size, bias=bias,
        )
        self.activation = activation

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None, **kwargs):
        if cache is not None or cu_seqlens is not None:
            raise NotImplementedError("reference shim: full-sequence calls only")
        t = x.shape[1]
        y = F.conv1d(x.float().transpose(1, 2), self.weight.float(), None, padding=self.kernel_size[0] - 1,
                     groups=self.groups)[..., :t]
        y = F.silu(y).transpose(1, 2).to(x.dtype)
        return y, None


class _TorchRMSNormGated(torch.nn.Module):
    """fla ``FusedRMSNormGated``: ``x * rstd * weight * sigmoid(g)`` in fp32."""

    def __init__(self, hidden_size, eps=1e-5, activation="sigmoid", **kwargs):
        super().__init__()
        assert activation == "sigmoid"
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x, g, **kwargs):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return (y * torch.sigmoid(g.float())).to(x.dtype)


def _l2norm(x, eps=1e-6):
    xf = x.float()
    return (xf / torch.sqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def _kda_reference(q, k, v, g, beta, A_log=None, dt_bias=None, initial_state=None,
                   output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                   use_beta_sigmoid_in_kernel=True, safe_gate=False, lower_bound=None,
                   transpose_state_layout=False, cu_seqlens=None, **kwargs):
    """fla ``chunk_kda`` / ``fused_recurrent_kda`` through fla's naive references."""
    from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
    from fla.ops.kda.naive import naive_recurrent_kda

    assert cu_seqlens is None and initial_state is None
    if use_qk_l2norm_in_kernel:
        q, k = _l2norm(q), _l2norm(k)
    if use_gate_in_kernel:
        if lower_bound is not None:
            g = naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound)
        else:
            g = naive_kda_gate(g, A_log, dt_bias)
    if use_beta_sigmoid_in_kernel:
        beta = beta.float().sigmoid()
    return naive_recurrent_kda(q, k, v, g, beta, initial_state=None, output_final_state=True)


def _causal_mask(config=None, input_embeds=None, attention_mask=None, cache_position=None,
                 past_key_values=None, position_ids=None, **kwargs):
    """Additive causal mask ``[B, 1, T, T]`` for the eager attention (no cache, no padding)."""
    x = input_embeds if input_embeds is not None else kwargs["inputs_embeds"]
    b, t = x.shape[:2]
    keep = torch.tril(torch.ones(t, t, dtype=torch.bool))
    mask = torch.zeros(t, t, dtype=x.dtype).masked_fill(~keep, torch.finfo(x.dtype).min)
    return mask[None, None].expand(b, 1, t, t)


_HF_PACKAGE = "kimi_k3_hf_reference"


def load_hf_modules():
    """Import ``configuration_kimi_k3`` and ``modeling_kimi_linear`` from ``$KIMI_K3_HF_DIR``."""
    if _HF_PACKAGE in sys.modules:
        pkg = sys.modules[_HF_PACKAGE]
        return pkg.configuration_kimi_k3, pkg.modeling_kimi_linear
    path = hf_dir()
    import transformers.utils.generic as generic

    if not hasattr(generic, "OutputRecorder"):  # transformers >= 5 moved it
        from transformers.utils.output_capturing import OutputRecorder

        generic.OutputRecorder = OutputRecorder
    saved = generic.check_model_inputs
    generic.check_model_inputs = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    try:
        pkg = types.ModuleType(_HF_PACKAGE)
        pkg.__path__ = [path]
        sys.modules[_HF_PACKAGE] = pkg
        conf = importlib.import_module(f"{_HF_PACKAGE}.configuration_kimi_k3")
        modeling = importlib.import_module(f"{_HF_PACKAGE}.modeling_kimi_linear")
    finally:
        generic.check_model_inputs = saved
    pkg.configuration_kimi_k3, pkg.modeling_kimi_linear = conf, modeling
    modeling.ShortConvolution = _TorchShortConvolution
    modeling.FusedRMSNormGated = _TorchRMSNormGated
    modeling.chunk_kda = _kda_reference
    modeling.fused_recurrent_kda = _kda_reference
    modeling.create_causal_mask = _causal_mask
    return conf, modeling


def hf_text_config(text: dict):
    conf, _ = load_hf_modules()
    cfg = conf.KimiLinearConfig(**{k: v for k, v in copy.deepcopy(text).items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    return cfg


def build_hf_model(text: dict, state: dict, dtype: torch.dtype):
    """The HF ``KimiLinearForCausalLM`` with ``state`` (HF parameter names), eager attention."""
    _, modeling = load_hf_modules()
    cfg = hf_text_config(text)
    model = modeling.KimiLinearForCausalLM(cfg)
    cfg._attn_implementation = "eager"
    model.config._attn_implementation = "eager"
    for module in model.modules():
        if hasattr(module, "config"):
            module.config._attn_implementation = "eager"
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.endswith("lm_head.weight") or "lm_head.weight" not in state]
    if missing or unexpected:
        raise RuntimeError(f"HF reference state mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(dtype).eval()


def hf_logits(model, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False)
    return out.logits[0].float()


# =============================================================================
# Random tiny weights and checkpoint
# =============================================================================


def random_hf_state(text: dict, seed: int = 0) -> dict:
    """Random HF-named weights for ``text`` with scales that keep activations O(1)."""
    _, modeling = load_hf_modules()
    cfg = hf_text_config(text)
    with torch.device("meta"):
        shapes = {k: (v.shape, v.dtype) for k, v in modeling.KimiLinearForCausalLM(cfg).state_dict().items()}
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, (shape, _dtype) in shapes.items():
        if name.endswith("A_log"):
            t = torch.log(torch.empty(shape).uniform_(1, 16, generator=gen))
        elif name.endswith("dt_bias"):
            t = torch.randn(shape, generator=gen) * 0.5
        elif "conv1d" in name:
            t = torch.randn(shape, generator=gen) * 0.5
        elif name.endswith("e_score_correction_bias"):
            t = torch.randn(shape, generator=gen) * 0.1
        elif name.endswith("gate.weight") and "block_sparse_moe" in name:
            t = torch.randn(shape, generator=gen) * 0.2
        elif name.endswith("k_norm.bias"):
            t = torch.randn(shape, generator=gen) * 0.1
        elif "norm" in name.rsplit(".", 1)[0].rsplit(".", 1)[-1] or name.endswith("o_norm.weight"):
            t = 1.0 + 0.1 * torch.randn(shape, generator=gen)
        elif name.endswith("embed_tokens.weight"):
            t = torch.randn(shape, generator=gen)
        else:
            fan_in = shape[-1] if len(shape) > 1 else shape[0]
            t = torch.randn(shape, generator=gen) / fan_in**0.5
        # bf16-representable values: the fp32 and bf16 references and the model share them.
        out[name] = t.to(torch.bfloat16).float()
    return out


def add_indexer_weights(text: dict, state: dict, seed: int = 1) -> dict:
    """Random Kimi-K3.1 indexer weights (HF has no K3.1 modeling code)."""
    gen = torch.Generator().manual_seed(seed)
    dsa = text["dsa_config"]
    h, d, n, ql = text["hidden_size"], dsa["index_head_dim"], dsa["index_num_heads"], text["q_lora_rank"]
    out = dict(state)
    for layer in dsa["dsa_layers"]:
        p = f"model.layers.{layer - 1}.self_attn.indexer"
        out[f"{p}.wq_b.weight"] = torch.randn(n * d, ql, generator=gen) / ql**0.5
        out[f"{p}.wk.weight"] = torch.randn(d, h, generator=gen) / h**0.5
        out[f"{p}.k_norm.weight"] = 1.0 + 0.1 * torch.randn(d, generator=gen)
        out[f"{p}.k_norm.bias"] = 0.1 * torch.randn(d, generator=gen)
        out[f"{p}.weights_proj.weight"] = torch.randn(n, h, generator=gen) / h**0.5
    # bf16-representable, as the checkpoint stores them (see random_hf_state).
    return {k: (v.to(torch.bfloat16).float() if ".indexer." in k else v) for k, v in out.items()}


def round_experts_to_mxfp4(state: dict) -> dict:
    """Replace every routed-expert weight by its MXFP4 round trip (the HF reference weights)."""
    out = {}
    for name, t in state.items():
        if ".block_sparse_moe.experts." in name:
            packed, scale = mxfp4_quantize(t.to(torch.bfloat16))
            out[name] = mxfp4_dequant_reference(packed, scale)
        else:
            out[name] = t
    return out


def write_checkpoint(directory: str, text: dict, state: dict, k31: bool = False) -> str:
    """Save ``state`` (HF names) as a release-layout checkpoint with ``config.json``."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    mxfp4 = "quantization_config" in text
    tensors = {}
    for name, t in state.items():
        key = "language_model." + name
        if mxfp4 and ".block_sparse_moe.experts." in name:
            packed, scale = mxfp4_quantize(t.to(torch.bfloat16))
            base = key[: -len(".weight")]
            tensors[base + ".weight_packed"] = packed
            tensors[base + ".weight_scale"] = scale
        elif name.endswith(("A_log", "dt_bias", "e_score_correction_bias")) or "conv1d" in name:
            tensors[key] = t.float().contiguous()
        else:
            tensors[key] = t.to(torch.bfloat16).contiguous()
    save_file(tensors, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(top_config(text, k31), f, indent=2)
    if k31:
        k31_dir = os.environ.get(HF_K31_DIR_ENV)
        if k31_dir:
            shutil.copy(os.path.join(k31_dir, "configuration_kimi_k3.py"), directory)
    return directory


# =============================================================================
# vLLM environment outside the engine
# =============================================================================


def set_mock_vllm_config(ep_enabled: bool = False, block_size: int = BLOCK_SIZE) -> None:
    """Make ``get_current_vllm_config`` return a config with the fields the model reads."""
    from unittest.mock import MagicMock

    import vllm.config as vllm_config_module

    _ORIGINAL.setdefault("get_current_vllm_config", vllm_config_module.get_current_vllm_config)
    mock = MagicMock()
    mock.parallel_config.enable_expert_parallel = ep_enabled
    mock.parallel_config.data_parallel_size = 1
    mock.cache_config.cache_dtype = "auto"
    mock.cache_config.block_size = block_size
    mock.speculative_config = None
    vllm_config_module.get_current_vllm_config = lambda: mock


_DIST_READY = False
_ORIGINAL: dict = {}


def reset_process_state() -> None:
    """Undo ``init_single_rank`` and ``set_mock_vllm_config`` in this process.

    ``MPExecutor`` forks its ranks from the pytest process and ``LLM(...)`` builds a
    real engine in it; neither works after an in-process gloo group or with the
    mocked vLLM config left over from the single-rank tests.
    """
    global _DIST_READY
    import vllm.config as vllm_config_module

    if "get_current_vllm_config" in _ORIGINAL:
        vllm_config_module.get_current_vllm_config = _ORIGINAL.pop("get_current_vllm_config")
    if _DIST_READY:
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
        _DIST_READY = False


def init_single_rank() -> None:
    """A one-rank vLLM distributed environment (gloo) in this process."""
    global _DIST_READY
    if _DIST_READY:
        return
    import socket

    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    # An in-process engine (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) of an earlier test
    # can leave its groups behind.
    if model_parallel_is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig())):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo",
        )
        initialize_model_parallel(1)
    _DIST_READY = True


def make_cache(spec_layers, num_blocks: int, block_size: int = BLOCK_SIZE) -> dict:
    """Zeroed key-only caches ``[num_blocks, kv_heads, block_size, head_size]`` per LayerSpec."""
    caches = {}
    for layer in spec_layers:
        assert layer.key_only
        caches[layer.name] = [
            torch.zeros(num_blocks, layer.num_kv_heads, block_size, layer.head_size, dtype=layer.dtype)
        ]
    return caches


# =============================================================================
# Kimi-K3.1 DSA reference (upstream SGLang semantics; HF ships no K3.1 code)
# =============================================================================


def reference_index_selection(h, q_lora, w: dict, topk: int, eps: float, return_logits=False):
    """Boolean ``[T, T]`` key selection of the K3.1 indexer for one sequence.

    Upstream SGLang ``Indexer`` with ``index_rope_dim=0``, LayerNorm k-norm in
    fp32, no Hadamard, bf16 head gates (``_bf16_head_gate``: ``weights_proj(x) *
    n_heads**-0.5`` in bf16, then fp32 ``* softmax_scale``), and the per-head
    ``relu(q . k)`` accumulation of ``_fp8_mqa_logits_torch``; top-k over the
    causal keys.
    """
    t = h.shape[0]
    n, d = w["n_heads"], w["head_dim"]
    q = (q_lora @ w["wq_b"].t().to(q_lora.dtype)).float().view(t, n, d)
    k = (h @ w["wk"].t().to(h.dtype)).float()
    k = F.layer_norm(k, (d,), w["k_norm_w"].float(), w["k_norm_b"].float(), eps)
    gates = ((h @ w["weights_proj"].t().to(h.dtype)) * n**-0.5).float() * d**-0.5
    logits = torch.zeros(t, t)
    for head in range(n):
        logits += torch.relu(q[:, head] @ k.t()) * gates[:, head : head + 1]
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool))
    logits = logits.masked_fill(~causal, torch.finfo(torch.float32).min)
    sel = torch.zeros(t, t, dtype=torch.bool)
    for row in range(t):
        kk = min(topk, row + 1)
        sel[row, torch.topk(logits[row], kk).indices] = True
    if return_logits:
        return sel & causal, logits
    return sel & causal


def attach_reference_indexer(model, text: dict, state: dict) -> None:
    """Make the HF MLA layers of ``model`` attend only to the reference DSA selection."""
    dsa = text["dsa_config"]
    for layer_1b in dsa["dsa_layers"]:
        idx = layer_1b - 1
        attn = model.model.layers[idx].self_attn
        p = f"model.layers.{idx}.self_attn.indexer"
        w = {
            "n_heads": dsa["index_num_heads"],
            "head_dim": dsa["index_head_dim"],
            "wq_b": state[f"{p}.wq_b.weight"],
            "wk": state[f"{p}.wk.weight"],
            "k_norm_w": state[f"{p}.k_norm.weight"],
            "k_norm_b": state[f"{p}.k_norm.bias"],
            "weights_proj": state[f"{p}.weights_proj.weight"],
        }

        def hook(module, args, kwargs, w=w):
            h = kwargs["hidden_states"]
            assert h.shape[0] == 1
            q_lora = module.q_a_layernorm(module.q_a_proj(h))[0]
            sel = reference_index_selection(
                h[0], q_lora, w, dsa["index_topk"], text["rms_norm_eps"]
            )
            mask = kwargs["attention_mask"]
            blocked = torch.finfo(mask.dtype).min
            kwargs["attention_mask"] = torch.where(sel[None, None], mask, blocked)
            return args, kwargs

        attn.register_forward_pre_hook(hook, with_kwargs=True)


def load_top_config(checkpoint: str):
    """The top-level HF config of a checkpoint dir, parsed the way vLLM parses it.

    ``kimi_k3`` is a vLLM built-in config (``vllm.transformers_utils.configs.kimi_k3``);
    ``kimi_k31`` needs ``trust_remote_code`` and the checkpoint's ``configuration_kimi_k3.py``.
    """
    with open(os.path.join(checkpoint, "config.json")) as f:
        raw = json.load(f)
    if raw["model_type"] == "kimi_k3":
        from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

        kwargs = {k: v for k, v in raw.items() if k != "model_type"}
        return KimiK3Config(**kwargs)
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
