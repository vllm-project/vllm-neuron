# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the IQuestCoder (IQuestLab/IQuest-Coder-V1-40B-Instruct) tests.

This file holds the checkpoint helpers, the HuggingFace reference and the
weight-loader drivers that the tests in this folder share. It sits at the
``test/`` root because ``test/unit`` and ``test/integration`` both import it
(``test/conftest.py`` puts this directory on ``sys.path``). The implementation
under ``src/`` is reached through ``_local_src``.

Checkpoint resolution:

* ``IQUESTCODER_CHECKPOINT_PATH`` points at a local copy of the pinned
  revision. The tests that read the weights (about 80 GB on disk) run only
  when it is set. Without it, the integration test downloads the pinned
  revision.
* Without it, the CPU tests that read only the checkpoint metadata
  (``config.json``, the weight index, the tokenizer and the remote config,
  tokenizer and modeling code, about 1.5 MB) download those files of the
  pinned revision from the HuggingFace hub. They skip when the hub cannot be
  reached.

HuggingFace reference:

The checkpoint ships remote config, tokenizer and modeling code
(``auto_map``). The remote modeling code does not run with transformers 5.17
(the version in the vLLM Neuron 0.32.0.1.3.0 image): its rotary embedding
reads ``ROPE_INIT_FUNCTIONS["default"]``, and transformers 5 has no such
entry. The reference model is therefore the transformers
``LlamaForCausalLM``, loaded from the same weights. IQuestCoder has the Llama
equations and the Llama weight names. The unit test
``test_llama_reference_matches_remote_code`` checks this on CPU: it runs the
remote modeling code with the transformers 4 definition of the default RoPE
(:func:`default_rope_for_remote_code`) and compares its logits with the Llama
reference for the same random weights.

The module also holds ``load_tiny_decoder_layer``, the picklable model-load
function that the ``MPExecutor`` decoder-layer test sends to its CPU workers.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "IQuestLab/IQuest-Coder-V1-40B-Instruct"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206"
# The goldens come from the transformers Llama model, not from the remote
# modeling code. The variant ties the cached goldens to that reference and to
# the pinned checkpoint revision.
REFERENCE_IMPL = "transformers_llama"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"
ARCHITECTURE = "IQuestCoderForCausalLM"

CHECKPOINT_ENV = "IQUESTCODER_CHECKPOINT_PATH"

# Geometry of the pinned checkpoint.
NUM_LAYERS = 80
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 27648
NUM_Q_HEADS = 40
NUM_KV_HEADS = 8
HEAD_DIM = 128
VOCAB_SIZE = 76800
# Number of ids that the checkpoint tokenizer can decode (``len(tokenizer)``).
# The ids from TOKENIZER_SIZE to VOCAB_SIZE - 1 are padding rows of the
# embedding and the LM head.
TOKENIZER_SIZE = 75885
NUM_CHECKPOINT_KEYS = 723

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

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

    The directory holds ``config.json``, ``model.safetensors.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Skip the
    calling test when ``IQUESTCODER_CHECKPOINT_PATH`` is not set and the hub
    cannot be reached.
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

    The weights are about 80 GB, so the unit tests do not download them. Skip
    the calling test when ``IQUESTCODER_CHECKPOINT_PATH`` is not set.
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

    The integration test uses this: ``IQUESTCODER_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=_METADATA_PATTERNS + ["*.safetensors"],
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

    The unit tests use its prompt builder and its ``_full_vocab_generate_fn``,
    so they check the code that the integration test runs.
    """
    import importlib.util

    path = Path(__file__).resolve().parent / "integration" / "test_model.py"
    spec = importlib.util.spec_from_file_location(
        "iquestcoder_integration_test_model", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer with its remote code."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# =============================================================================
# HuggingFace reference
# =============================================================================

# Keys of config.json that select the remote code. The transformers Llama
# config does not take them.
_REMOTE_CODE_KEYS = ("auto_map", "model_type", "architectures", "transformers_version")


def llama_reference_config(config_dict: dict):
    """Return the transformers ``LlamaConfig`` for an IQuestCoder config dictionary.

    Args:
        config_dict: The content of an IQuestCoder ``config.json``.

    Returns:
        A ``transformers.LlamaConfig`` with ``architectures`` set to
        ``["LlamaForCausalLM"]``. The other keys keep their values.
    """
    from transformers import LlamaConfig

    raw = {k: v for k, v in config_dict.items() if k not in _REMOTE_CODE_KEYS}
    config = LlamaConfig(**raw)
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
    print(f"[iquestcoder] Loaded the transformers Llama reference, dtype={dtype}")
    return model


def _default_rope_parameters(config, device=None, seq_len=None):
    """The default RoPE of transformers 4 (``_compute_default_rope_parameters``).

    The checkpoint config names transformers 4.55.4. Its remote rotary
    embedding calls ``ROPE_INIT_FUNCTIONS["default"](config, device)`` and
    expects ``(inv_freq, attention_scaling)``.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    base = rope_parameters.get("rope_theta", getattr(config, "rope_theta", None))
    dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(
        device=device, dtype=torch.float
    )
    inv_freq = 1.0 / (base ** (exponent / dim))
    return inv_freq, 1.0


@contextlib.contextmanager
def default_rope_for_remote_code():
    """Let the remote modeling code build its rotary embedding on transformers 5.

    Inside the context, ``ROPE_INIT_FUNCTIONS`` has a ``"default"`` entry with
    the transformers 4 definition. The entry is removed at exit. Only the
    remote-code comparison test uses this.
    """
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    added = "default" not in ROPE_INIT_FUNCTIONS
    if added:
        ROPE_INIT_FUNCTIONS["default"] = _default_rope_parameters
    try:
        yield
    finally:
        if added:
            ROPE_INIT_FUNCTIONS.pop("default", None)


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
    """Return the IQuestCoder mappings of one layer, relative to ``prefix``.

    ``prefix`` is ``"self_attn."``, ``"mlp."`` or ``""`` (the full decoder
    layer). The result comes from ``checkpoint_mappings`` of ``src/model.py``,
    so the tests use the mappings that ``load_weights`` uses.
    """
    model_cls = src_module("model").IQuestCoderForCausalLM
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
    """Build a tiny ``IQuestCoderDecoderLayer`` from an HF layer state dict.

    ``hf_layer_state`` uses the HF names of one decoder layer (for example
    ``self_attn.q_proj.weight``). The real IQuestCoder loaders shard it. This
    is a top-level function so that ``functools.partial`` of it can be sent to
    a forked ``MPExecutor`` worker. With ``nki_simulator``, the worker runs the
    NKI kernels in the simulator. ``MPExecutor`` restores the worker
    environment before the next load, so the setting does not leak into
    another test.
    """
    if nki_simulator:
        os.environ.update(_NKI_SIMULATOR_ENV)
    else:
        os.environ["NKI_SIMULATOR"] = "0"
    config_cls = src_module("config").IQuestCoderConfig
    layer_cls = src_module("model").IQuestCoderDecoderLayer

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
