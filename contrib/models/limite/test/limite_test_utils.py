# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Limite contrib tests.

- The pinned ``config.json`` of ``paradigma-inc/limite-1b-violetto``, so that
  the config and factory tests need no download.
- Checkpoint resolution: ``LIMITE_CHECKPOINT_PATH`` first, then a download of
  the pinned revision. ``hf_code_dir`` downloads only the configuration and
  modeling code of the checkpoint (about 70 kB), not the weights.
- The HuggingFace reference. transformers has no Limite model, so the
  reference is the modeling code of the checkpoint itself
  (``modeling_limite.py``). ``load_hf_reference`` imports it from the
  checkpoint directory and loads the safetensors weights with a strict
  state-dict load. In BF16 it keeps the small parameters of the checkpoint
  (scales, gates, residual scales and MUDD weights) in float32, as the
  checkpoint code creates them, and as ``src/model.py`` loads them.
- A random-weight tiny checkpoint that keeps the Limite-specific paths, built
  with the same modeling code.
"""

import importlib
import json
import os
import shutil
import sys
import types
from glob import glob

import torch
from torch import nn

MODEL_ID = "paradigma-inc/limite-1b-violetto"
HF_REVISION = "190ee8d9c6777b7c5f8e7592cc00caf495a90ca7"
CHECKPOINT_ENV = "LIMITE_CHECKPOINT_PATH"
ARCHITECTURE = "LimiteForCausalLM"

# The tensor-parallel degree of the integration test. The checkpoint has 2 KV
# heads, so the legal TP degrees are 1 and 2. TP 2 gives 5 query heads and 1
# KV head on each rank.
DEVICE_TP = 2

# The modeling code files of the checkpoint (loaded with trust_remote_code).
HF_CODE_FILES = (
    "configuration_limite.py",
    "modeling_limite.py",
    "registration.py",
    "contract.py",
)

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["LimiteForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_limite.LimiteConfig",
        "AutoModel": "modeling_limite.LimiteModel",
        "AutoModelForCausalLM": "modeling_limite.LimiteForCausalLM",
    },
    "attention_softmax_scale": 0.1,
    "attn_gate_applied": "per_head_before_o_proj",
    "attn_gate_channels": 128,
    "attn_gate_scale": 2.0,
    "bos_token_id": 151643,
    "checkpoint_step": -1,
    "checkpoint_world_size": 48,
    "eos_token_id": 151643,
    "final_softcap": 0.0,
    "global_every": 4,
    "global_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47],
    "global_nope": True,
    "global_window": -1,
    "head_dim": 128,
    "hidden_size": 1280,
    "intermediate_size": 3328,
    "lm_head_precision_mode": "oracle_exact",
    "max_position_embeddings": 131072,
    "mlp_formula": (
        "(silu(gate_proj(h)) * up_proj(h)) @ down_proj, no clamp on either factor"
    ),
    "mlp_ratio": 4,
    "mlp_type": "swiglu",
    "model_type": "limite",
    "mudd": True,
    "mudd_accumulation": "ordered_left_to_right",
    "mudd_at": [24, 47],
    "mudd_hist_convention": "hist[0] = rms_norm(embedding); hist[j] = output of layer j-1",
    "mudd_inter": 32,
    "mudd_layers": [24, 47],
    "mudd_mlp": True,
    "mudd_r_site": "resid",
    "mudd_tap_idx": {"24": [0, 12, 24], "47": [0, 23, 47]},
    "mudd_taps": 3,
    "num_attention_heads": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "pad_token_id": 151643,
    "padded_vocab_size": 151680,
    "pos_mode": "rope",
    "qk_norm": "rms_pre_rope",
    "rms_norm_eps_mode": "torch_finfo_default",
    "rms_norm_has_weight": False,
    "rope_base_global": 1024.0,
    "rope_base_local": 1024.0,
    "rope_cos_sin_dtype": "bfloat16",
    "rope_frac": 0.5,
    "rope_n_pairs": 32,
    "rope_per_layer": False,
    "rope_style": "interleaved_pairs_odd_lane_sign_flip",
    "sliding_window": 1024,
    "sliding_window_convention": (
        "k >= q - sliding_window, inclusive of the query token "
        "(span = sliding_window + 1 keys)"
    ),
    "softcap_logits": {"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"},
    "source_format": "guido-export-v1",
    "source_metadata_assumptions": [],
    "tie_word_embeddings": True,
    "tokenizer_vocab_size": 151667,
    "torch_dtype": "bfloat16",
    "ve_applied_before_qk_norm": True,
    "ve_dim": 128,
    "ve_gate_channels": 12,
    "ve_gate_scale": 2.0,
    "ve_head_slice": "first_num_key_value_heads",
    "ve_layers": [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46],
    "ve_stored_heads": 2,
    "vocab_size": 151680,
    "xsa": True,
    "xsa_layers": list(range(48)),
    "xsa_normalize_eps": 0.0001,
}

# The tiny checkpoint keeps head_dim 128, the 10:2 kind of GQA split (4 query
# heads and 2 KV heads, so TP 2 gives 1 KV head on each rank, as the
# integration test has), the local and global layers, VE, XSA, the output
# gate, MUDD with both mixes and the tied LM head. The sliding window is 64
# tokens, so a prompt of more than 65 tokens crosses it in prefill and in
# decode. Layer 3 is the global (NoPE) layer, layers 1 and 2 have VE, and
# layers 2 and 3 are MUDD layers that read the histories 0, 1 and 2.
TINY_OVERRIDES = {
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "padded_vocab_size": 512,
    "tokenizer_vocab_size": 500,
    "sliding_window": 64,
    "global_layers": [3],
    "ve_layers": [1, 2],
    "xsa_layers": [0, 1, 2, 3],
    "mudd_at": [2, 3],
    "mudd_layers": [2, 3],
    "mudd_tap_idx": {"2": [0, 1, 2], "3": [0, 2, 3]},
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 2,
    "checkpoint_world_size": 1,
}
TINY_TP = 2

# HF creates these parameters with _fp32_parameter. They stay in float32 in
# the BF16 reference, and src/model.py keeps them in float32.
_FP32_PARAMETER_SUFFIXES = (
    "qkv_scale",
    "o_scale",
    "xsa_alpha",
    "ve_gate",
    "attn_gate",
    "resid_lambda_attn",
    "post_lambda_attn",
    "resid_lambda_mlp",
    "post_lambda_mlp",
)

_HF_PACKAGE = "limite_hf_reference"


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``LIMITE_CHECKPOINT_PATH`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace hub (about
    2.1 GB): the safetensors file, the JSON files (config and tokenizer) and
    the modeling code.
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
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.py"],
    )


def hf_code_dir() -> str:
    """Return a directory with the config and the modeling code of the checkpoint.

    ``LIMITE_CHECKPOINT_PATH`` is used when it is set. Otherwise download only
    ``config.json`` and the four code files of the pinned revision.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return resolve_checkpoint()

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["config.json", *HF_CODE_FILES],
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def checkpoint_weight_map(checkpoint: str) -> dict[str, str]:
    """Return ``{tensor name: safetensors file}`` for a checkpoint directory."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    out = {}
    for path in sorted(glob(os.path.join(checkpoint, "*.safetensors"))):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                out[name] = os.path.basename(path)
    return out


def read_checkpoint_tensors(checkpoint: str, names: list[str]) -> dict:
    """Read the named tensors from the checkpoint without the ``src/`` loaders."""
    from safetensors import safe_open

    weight_map = checkpoint_weight_map(checkpoint)
    out = {}
    for file_name in sorted({weight_map[n] for n in names}):
        with safe_open(
            os.path.join(checkpoint, file_name), framework="pt", device="cpu"
        ) as f:
            for name in names:
                if weight_map[name] == file_name:
                    out[name] = f.get_tensor(name)
    return out


# =============================================================================
# HuggingFace reference (the modeling code of the checkpoint)
# =============================================================================


def import_hf_limite(code_dir: str):
    """Import ``configuration_limite`` and ``modeling_limite`` from ``code_dir``.

    The modules import as the package ``limite_hf_reference``, so their
    relative imports resolve. One process imports them from one directory.
    """
    package = sys.modules.get(_HF_PACKAGE)
    if package is None:
        package = types.ModuleType(_HF_PACKAGE)
        package.__path__ = [code_dir]
        sys.modules[_HF_PACKAGE] = package
    elif not os.path.samefile(list(package.__path__)[0], code_dir):
        # Another directory with the same code files is fine. Compare the code.
        for name in HF_CODE_FILES:
            with open(os.path.join(package.__path__[0], name)) as a:
                with open(os.path.join(code_dir, name)) as b:
                    if a.read() != b.read():
                        raise RuntimeError(
                            f"The HF Limite code is already imported from "
                            f"{package.__path__[0]}, and {code_dir} has other "
                            f"code. Use one code version in each process."
                        )
    configuration = importlib.import_module(f"{_HF_PACKAGE}.configuration_limite")
    modeling = importlib.import_module(f"{_HF_PACKAGE}.modeling_limite")
    return configuration, modeling


def _is_fp32_parameter(name: str) -> bool:
    return name.endswith(_FP32_PARAMETER_SUFFIXES) or ".mudd." in f".{name}"


def _read_reference_state(checkpoint: str, num_layers: int) -> dict:
    """Read the checkpoint and fuse the keys into the HF runtime parameters."""
    from safetensors.torch import load_file

    files = sorted(glob(os.path.join(checkpoint, "*.safetensors")))
    if not files:
        raise FileNotFoundError(
            f"No safetensors file is in {checkpoint}. Set {CHECKPOINT_ENV} to "
            f"the checkpoint directory."
        )
    state: dict[str, torch.Tensor] = {}
    for path in files:
        state.update(load_file(path))
    for i in range(num_layers):
        attn = f"model.layers.{i}.self_attn."
        state[f"{attn}qkv_proj.weight"] = torch.cat(
            [state.pop(f"{attn}{p}_proj.weight") for p in ("q", "k", "v")], dim=0
        )
        mlp = f"model.layers.{i}.mlp."
        state[f"{mlp}gate_up_proj.weight"] = torch.cat(
            [state.pop(f"{mlp}gate_proj.weight"), state.pop(f"{mlp}up_proj.weight")],
            dim=0,
        )
    state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    return state


def _mudd_fp32_constants(mudd: nn.Module) -> None:
    """Make the MUDD inference constants usable in a float32 module.

    The checkpoint code always rounds the MUDD constants to BF16 at eval(). A
    float32 input then fails in ``F.linear``. Keep the BF16 values and change
    only the storage dtype.
    """
    for name in ("dense1", "dense2", "bias", "dense2_mlp", "bias_mlp"):
        if getattr(mudd, name, None) is not None:
            constant = getattr(mudd, name).detach().to(torch.bfloat16)
            setattr(mudd, f"_inference_{name}", constant.to(torch.float32))


def load_hf_reference(checkpoint: str, dtype, config=None) -> nn.Module:
    """Load the HF Limite reference from ``checkpoint`` in eval mode.

    The signature is the ``model_loader`` signature of
    ``vllm_neuron.accuracy.get_cached_reference_goldens``. ``config`` is not
    used: the ``config.json`` of ``checkpoint`` gives the configuration.

    ``dtype=torch.bfloat16`` gives BF16 weights with the float32 small
    parameters of the checkpoint. ``dtype=torch.float32`` gives the float32
    baseline. Attention is the eager attention of the checkpoint code.
    """
    del config
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.split(".")[-1])
    configuration, modeling = import_hf_limite(checkpoint)
    hf_config = configuration.LimiteConfig.from_pretrained(checkpoint)
    hf_config._attn_implementation = "eager"
    model = modeling.LimiteForCausalLM(hf_config)
    for module in model.modules():
        module_config = getattr(module, "config", None)
        if module_config is not None:
            module_config._attn_implementation = "eager"

    state = _read_reference_state(checkpoint, int(hf_config.num_hidden_layers))
    model.load_state_dict(state, strict=True)
    del state

    if dtype == torch.float32:
        model = model.float()
    else:
        for name, param in model.named_parameters():
            if not _is_fp32_parameter(name):
                param.data = param.data.to(dtype)
    # eval() calls train(False), which computes the inference constants of the
    # checkpoint code (the folded scales and the BF16 MUDD weights).
    model.eval()
    if dtype == torch.float32 and model.model.mudd is not None:
        _mudd_fp32_constants(model.model.mudd)
    return model


# =============================================================================
# Tiny checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the ``config.json`` of the tiny checkpoint."""
    values = json.loads(json.dumps(PINNED_CONFIG))
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    return values


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Limite checkpoint into ``directory``.

    The directory gets ``config.json``, the four code files of the checkpoint
    (so that ``trust_remote_code`` loads the config) and ``model.safetensors``
    in the layout of the real checkpoint: separate Q, K, V, gate and up
    projections, BF16 matrices, float32 small parameters, no ``lm_head`` key.
    The weights have a larger scale than the HF init, so the logits have
    clear margins. The scalar scales and the residual scales are random
    around 1.
    """
    from safetensors.torch import save_file

    code_dir = hf_code_dir()
    os.makedirs(directory, exist_ok=True)
    for name in HF_CODE_FILES:
        shutil.copy(os.path.join(code_dir, name), os.path.join(directory, name))
    config = tiny_config_dict(**overrides)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    configuration, modeling = import_hf_limite(code_dir)
    hf_config = configuration.LimiteConfig.from_pretrained(directory)
    torch.manual_seed(seed)
    model = modeling.LimiteForCausalLM(hf_config)
    state = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "lm_head.weight":
                continue
            noise = torch.randn_like(param, dtype=torch.float32)
            if name.endswith(("qkv_scale", "o_scale")) or "lambda" in name:
                value = 1.0 + 0.1 * noise
            elif ".mudd." in f".{name}":
                value = 0.1 * noise
            elif _is_fp32_parameter(name):
                value = 0.3 * noise
            else:
                value = 0.05 * noise
            state[name] = value.to(
                torch.float32 if _is_fp32_parameter(name) else torch.bfloat16
            )
    for i in range(hf_config.num_hidden_layers):
        attn = f"model.layers.{i}.self_attn."
        q_size = hf_config.num_attention_heads * hf_config.head_dim
        kv_size = hf_config.num_key_value_heads * hf_config.head_dim
        q, k, v = state.pop(f"{attn}qkv_proj.weight").split(
            [q_size, kv_size, kv_size], dim=0
        )
        state[f"{attn}q_proj.weight"] = q.contiguous()
        state[f"{attn}k_proj.weight"] = k.contiguous()
        state[f"{attn}v_proj.weight"] = v.contiguous()
        mlp = f"model.layers.{i}.mlp."
        gate, up = state.pop(f"{mlp}gate_up_proj.weight").chunk(2, dim=0)
        state[f"{mlp}gate_proj.weight"] = gate.contiguous()
        state[f"{mlp}up_proj.weight"] = up.contiguous()
    save_file(state, os.path.join(directory, "model.safetensors"))
    return directory


def src_config(checkpoint: str):
    """Return the ``LimiteConfig`` of ``src/config.py`` for a checkpoint."""
    from _local_src import src_module

    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").LimiteConfig
    return config_cls.from_configs(
        os.path.join(checkpoint, "config.json"), NeuronConfig()
    )
