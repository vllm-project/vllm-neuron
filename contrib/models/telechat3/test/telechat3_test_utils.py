# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the TeleChat3 (Tele-AI/TeleChat3-36B-Thinking) tests.

This file holds the checkpoint helpers, the HuggingFace reference and the
weight-loader drivers that the tests in this folder share. It sits at the
``test/`` root because ``test/unit`` and ``test/integration`` both import it
(``test/conftest.py`` puts this directory on ``sys.path``). The implementation
under ``src/`` is reached through ``_local_src``. The reference helpers here
do not import ``src/``.

Checkpoint resolution:

* ``TELECHAT3_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
  The tests that read the weights (about 73 GB on disk) run only when it is
  set. Without it, the integration test downloads the pinned revision.
* Without it, the CPU tests that read only the checkpoint metadata
  (``config.json``, the weight index and the tokenizer files, about 2.5 MB)
  download those files of the pinned revision from the HuggingFace hub. They
  skip when the hub cannot be reached. The CPU tests do not run the
  checkpoint's remote code.

HuggingFace reference:

The checkpoint ships remote config, tokenizer and modeling code
(``auto_map``). The remote modeling code does not import with transformers
5.17 (the version in the vLLM Neuron 0.32.0.1.3.0 image): it imports
``LossKwargs`` from ``transformers.utils``, which transformers 5 no longer
has. The reference model is therefore the transformers ``LlamaForCausalLM``,
loaded from the same weights. TeleChat3 has the Llama equations and the Llama
weight names; only its RoPE differs. :func:`reference_rope_parameters` writes
the checkpoint's ``telechat3-yarn`` rule (YaRN with ``0.07 * ln(factor) + 1``
as the attention factor) as transformers ``yarn`` parameters with an explicit
``attention_factor``, so the transformers Llama rotary embedding computes the
TeleChat3 tables. :func:`remote_yarn_inv_freq` is an independent
transcription of the remote ``_compute_telechat_yarn_parameters`` at the
pinned revision; the RoPE unit test checks the transformers tables and the
implementation's tables against it.

The module also holds ``load_tiny_decoder_layer``, the picklable model-load
function that the ``MPExecutor`` decoder-layer test sends to its CPU workers.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "Tele-AI/TeleChat3-36B-Thinking"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "390dc4199efb24736b72204e32b831f7d1c23d38"
ARCHITECTURE = "TeleChat3ForCausalLM"
# The goldens come from the transformers Llama model with the TeleChat3 YaRN
# parameters, not from the remote modeling code. The variant ties the cached
# goldens to that reference and to the pinned checkpoint revision.
REFERENCE_IMPL = "transformers_llama_telechat3_yarn"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"

CHECKPOINT_ENV = "TELECHAT3_CHECKPOINT_PATH"

# Geometry of the pinned checkpoint.
NUM_LAYERS = 64
HIDDEN_SIZE = 6144
INTERMEDIATE_SIZE = 24576
NUM_Q_HEADS = 48
NUM_KV_HEADS = 8
HEAD_DIM = 128
VOCAB_SIZE = 131072
MAX_POSITIONS = 32768
ORIGINAL_MAX_POSITIONS = 8192
# 64 layers x 9 tensors, plus the embedding, the final norm and the LM head.
NUM_CHECKPOINT_KEYS = 579

# The TeleChat3 YaRN attention coefficient of the checkpoint's modeling code.
REMOTE_YARN_COEFF = 0.07

# The metadata files the CPU tests read. No remote code.
_METADATA_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.model",
]
# The integration test also needs the remote config and tokenizer code, which
# vLLM and the tokenizer load with trust_remote_code=True.
_FULL_PATTERNS = ["*.json", "*.py", "tokenizer*", "*.safetensors"]

LAYER_IDX = 0


# =============================================================================
# Checkpoint resolution
# =============================================================================


def _checked(path: str) -> str:
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def metadata_path() -> str:
    """Return a directory with the checkpoint metadata of the pinned revision.

    The directory holds ``config.json``, ``model.safetensors.index.json`` and
    the tokenizer files, and possibly the weights. Skip the calling test when
    ``TELECHAT3_CHECKPOINT_PATH`` is not set and the hub cannot be reached.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
        )
    except Exception as e:  # noqa: BLE001 - any hub failure skips the test
        pytest.skip(
            f"Cannot download the {MODEL_ID} metadata ({type(e).__name__}: {e}). "
            f"Set {CHECKPOINT_ENV} to a local copy of the checkpoint."
        )


def weights_path() -> str:
    """Return a local checkpoint directory with the weights.

    The weights are about 73 GB, so the unit tests do not download them. Skip
    the calling test when ``TELECHAT3_CHECKPOINT_PATH`` is not set.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        pytest.skip(
            f"This test reads the {MODEL_ID} weights. Set {CHECKPOINT_ENV} "
            f"to a local copy of revision {HF_REVISION}."
        )
    return _checked(path)


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``TELECHAT3_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_FULL_PATTERNS
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read ``config.json`` of a checkpoint as a dictionary."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def read_weight_map(checkpoint: str) -> dict[str, str]:
    """Return the tensor-name to file-name map of the sharded checkpoint."""
    with open(Path(checkpoint) / "model.safetensors.index.json") as f:
        return json.load(f)["weight_map"]


def read_tensors(checkpoint: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Read the named tensors from the checkpoint. Do not read other tensors."""
    from safetensors import safe_open

    weight_map = read_weight_map(checkpoint)
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    tensors = {}
    for file, file_names in by_file.items():
        with safe_open(str(Path(checkpoint) / file), framework="pt", device="cpu") as f:
            for name in file_names:
                tensors[name] = f.get_tensor(name)
    return tensors


def integration_test_module():
    """Load ``test/integration/test_model.py`` as a module.

    The unit tests check its constants, so they check the code that the
    integration test runs.
    """
    import importlib.util

    path = Path(__file__).resolve().parent / "integration" / "test_model.py"
    spec = importlib.util.spec_from_file_location(
        "telechat3_integration_test_model", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer with its remote code (integration test only)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def sentencepiece_processor(checkpoint: str):
    """Load the checkpoint's SentencePiece model without the remote code."""
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor()
    processor.Load(str(Path(checkpoint) / "tokenizer.model"))
    return processor


# =============================================================================
# HuggingFace reference (independent of src/)
# =============================================================================


def reference_rope_parameters(raw: dict) -> dict:
    """Return transformers ``yarn`` rope parameters for the TeleChat3 YaRN rule.

    The remote ``_compute_telechat_yarn_parameters`` uses
    ``max_position_embeddings / original_max_position_embeddings`` as the
    factor when the config gives ``original_max_position_embeddings``, and
    ``0.07 * ln(factor) + 1`` as the attention factor. transformers ``yarn``
    uses the same frequency formula, so only the attention factor needs to be
    explicit.

    Args:
        raw: The content of a TeleChat3 ``config.json``.

    Returns:
        The ``rope_parameters`` of the transformers reference config.
    """
    scaling = dict(raw["rope_scaling"])
    assert scaling.get("rope_type", scaling.get("type")) == "telechat3-yarn"
    if "original_max_position_embeddings" in scaling:
        original_max = scaling["original_max_position_embeddings"]
        factor = raw["max_position_embeddings"] / original_max
    else:
        original_max = raw["max_position_embeddings"]
        factor = scaling["factor"]
    attention_factor = scaling.get("attention_factor")
    if attention_factor is None:
        attention_factor = (
            REMOTE_YARN_COEFF * math.log(factor) + 1.0 if factor > 1 else 1.0
        )
    return {
        "rope_type": "yarn",
        "rope_theta": float(raw["rope_theta"]),
        "factor": float(factor),
        "original_max_position_embeddings": int(original_max),
        "beta_fast": float(scaling.get("beta_fast") or 32),
        "beta_slow": float(scaling.get("beta_slow") or 1),
        "attention_factor": float(attention_factor),
    }


# Keys of config.json that select the remote code or that the transformers
# Llama config takes in another form.
_REMOTE_CODE_KEYS = (
    "auto_map",
    "model_type",
    "architectures",
    "transformers_version",
    "rope_scaling",
    "rope_theta",
    "torch_dtype",
)


def llama_reference_config(config_dict: dict):
    """Return the transformers ``LlamaConfig`` for a TeleChat3 config dictionary.

    Args:
        config_dict: The content of a TeleChat3 ``config.json``.

    Returns:
        A ``transformers.LlamaConfig`` with ``architectures`` set to
        ``["LlamaForCausalLM"]`` and the TeleChat3 YaRN ``rope_parameters``.
        The other keys keep their values.
    """
    from transformers import LlamaConfig

    raw = {k: v for k, v in config_dict.items() if k not in _REMOTE_CODE_KEYS}
    config = LlamaConfig(
        **raw,
        rope_parameters=reference_rope_parameters(config_dict),
        dtype=config_dict.get("torch_dtype", "bfloat16"),
    )
    config.architectures = ["LlamaForCausalLM"]
    return config


def load_llama_reference_config(checkpoint: str):
    """Return the transformers ``LlamaConfig`` of a checkpoint directory."""
    return llama_reference_config(read_raw_config(checkpoint))


def llama_reference_loader(
    model_checkpoint: str, dtype: torch.dtype, config: Any = None
) -> nn.Module:
    """Load the transformers Llama reference model on CPU.

    ``get_cached_reference_goldens`` calls this function (its ``model_loader``)
    once for FP32 and then once for BF16. It frees the FP32 model before it
    loads the BF16 model, so the two are never in memory together. It loads
    with SDPA attention, as the plugin's default loader does.

    Args:
        model_checkpoint: Local checkpoint directory.
        dtype: The dtype of the returned model.
        config: The reference ``LlamaConfig``. If None, the function builds it.

    Returns:
        The model in eval mode.
    """
    from transformers import LlamaForCausalLM

    if config is None:
        config = load_llama_reference_config(model_checkpoint)
    model = LlamaForCausalLM.from_pretrained(
        model_checkpoint, config=config, dtype=dtype, attn_implementation="sdpa"
    )
    model.eval()
    print(f"[telechat3] Loaded the transformers Llama reference, dtype={dtype}")
    return model


def remote_yarn_inv_freq(raw: dict) -> tuple[torch.Tensor, float]:
    """Return the inverse frequencies and the attention factor of the remote rule.

    A transcription of ``_compute_telechat_yarn_parameters`` (with
    ``find_correction_dim``, ``find_correction_range`` and
    ``linear_ramp_factor``) in the remote ``modeling_telechat3.py`` at the
    pinned revision.
    """
    base = raw["rope_theta"]
    dim = raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"])
    scaling = raw["rope_scaling"]
    factor = scaling["factor"]
    attention_factor = scaling.get("attention_factor")
    mscale = scaling.get("mscale")
    mscale_all_dim = scaling.get("mscale_all_dim")
    if "original_max_position_embeddings" in scaling:
        original_max = scaling["original_max_position_embeddings"]
        factor = raw["max_position_embeddings"] / original_max
    else:
        original_max = raw["max_position_embeddings"]

    def get_mscale(scale, m=1):
        if scale <= 1:
            return 1.0
        return 0.07 * m * math.log(scale) + 1.0

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(
                get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
            )
        else:
            attention_factor = get_mscale(factor)
    beta_fast = scaling.get("beta_fast") or 32
    beta_slow = scaling.get("beta_slow") or 1

    def find_correction_dim(num_rotations):
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low = max(math.floor(find_correction_dim(beta_fast)), 0)
    high = min(math.ceil(find_correction_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp(
        (torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1
    )
    pos_freqs = base ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    extrapolation_factor = 1 - ramp
    inv_freq = (
        inv_freq_interpolation * (1 - extrapolation_factor)
        + inv_freq_extrapolation * extrapolation_factor
    )
    return inv_freq, float(attention_factor)


def remote_yarn_cos_sin(
    raw: dict, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 cos and sin [T, head_dim] of the remote rotary embedding."""
    inv_freq, scale = remote_yarn_inv_freq(raw)
    freqs = (inv_freq[:, None] @ positions[None, :].float()).T
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * scale, emb.sin() * scale


# =============================================================================
# Weight-loader drivers
# =============================================================================


class FakeSafeSlice:
    """Stand-in for a safetensors ``PySafeSlice`` backed by a ``torch.Tensor``.

    The weight-loader transforms take checkpoint slices. This class lets a test
    drive them without a checkpoint file. It supports slicing and the shape and
    dtype queries only.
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
    """Run the weight loader of each parameter of ``module`` on synthetic slices.

    Returns a rank-local state dict for ``module.load_state_dict(..., assign=True)``.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader

    state_dict: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        checkpoint_keys = mappings.get(name, name)
        if not isinstance(checkpoint_keys, list):
            checkpoint_keys = [checkpoint_keys]
        slices = [slice_map[k] for k in checkpoint_keys]
        tensor = get_weight_loader(param).load(slices, rank)
        state_dict[name] = tensor.to(device)
    return state_dict


def layer_mappings(prefix: str, layer_idx: int = LAYER_IDX) -> dict:
    """Return the TeleChat3 mappings of one layer, relative to ``prefix``.

    ``prefix`` is ``"self_attn."``, ``"mlp."`` or ``""`` (the full decoder
    layer). The result comes from ``checkpoint_mappings`` of ``src/model.py``,
    so the tests use the mappings that ``load_weights`` uses.
    """
    model_cls = src_module("model").TeleChat3ForCausalLM
    full = model_cls.checkpoint_mappings(layer_idx + 1, False)
    start = f"model.layers.{layer_idx}." + prefix
    return {k.removeprefix(start): v for k, v in full.items() if k.startswith(start)}


# =============================================================================
# MPExecutor model_load for the tiny decoder-layer test
# =============================================================================


def _allocate_kv_cache(attn: nn.Module, num_blocks: int, block_size: int, device):
    shape = (num_blocks, attn.num_key_value_heads_per_rank, block_size, attn.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    attn.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)


class DecoderLayerSlice(nn.Module):
    """Give each rank its sequence-parallel chunk of a prefill input.

    The decoder layer expects the SP layout on prefill. The test sends the
    full sequence to each rank, and this wrapper keeps only the chunk of the
    rank. On decode, the wrapper does not change the input.
    """

    def __init__(self, layer: nn.Module, rank: int, world_size: int):
        super().__init__()
        self.layer = layer
        self.rank = rank
        self.world_size = world_size

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata):
        meta = attn_metadata[f"layers.{LAYER_IDX}.self_attn"]
        if meta["max_query_len"] > meta["decode_token_threshold"]:
            per_rank = hidden_states.shape[0] // self.world_size
            start = self.rank * per_rank
            hidden_states = hidden_states[start : start + per_rank]
        return self.layer(hidden_states, positions, position_embeddings, attn_metadata)


# CPU mode runs the NKI kernels in the simulator when NKI_SIMULATOR is "1"
# (``vllm_neuron.utils.neuron_utils.can_run_kernel``), and the PyTorch
# reference implementations of the same functionals otherwise.
_NKI_SIMULATOR_ENV = {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"}


def load_tiny_decoder_layer(
    config_dict: dict,
    hf_layer_state: dict,
    num_blocks: int,
    block_size: int,
    device: str,
    nki_simulator: bool = False,
) -> nn.Module:
    """Build a tiny ``TeleChat3DecoderLayer`` from an HF layer state dict.

    ``hf_layer_state`` uses the HF names of one decoder layer (for example
    ``self_attn.q_proj.weight``). The real TeleChat3 loaders shard it. This is
    a top-level function so that ``functools.partial`` of it can be sent to a
    forked ``MPExecutor`` worker. With ``nki_simulator``, the worker runs the
    NKI kernels in the simulator. ``MPExecutor`` restores the worker
    environment before the next load, so the setting does not leak into
    another test.
    """
    if nki_simulator:
        os.environ.update(_NKI_SIMULATOR_ENV)
    else:
        os.environ["NKI_SIMULATOR"] = "0"
    config_cls = src_module("config").TeleChat3Config
    layer_cls = src_module("model").TeleChat3DecoderLayer

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    config = config_cls.from_configs(config_dict, None)
    layer = layer_cls(config, LAYER_IDX)

    slice_map = {
        f"model.layers.{LAYER_IDX}.{name}": FakeSafeSlice(tensor)
        for name, tensor in hf_layer_state.items()
    }
    state_dict = load_weights_from_slices(
        layer, slice_map, layer_mappings(""), rank, device
    )
    layer.load_state_dict(state_dict, strict=True, assign=True)
    _allocate_kv_cache(layer.self_attn, num_blocks, block_size, device)
    return DecoderLayerSlice(layer, rank, world_size)
