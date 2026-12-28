# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Jina Embeddings v5 text nano contrib tests.

It sits at the ``test/`` root because ``test/unit`` and ``test/integration``
both import it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``_local_src``.

The references do not use the code under ``src/``:

- The HF reference is ``EuroBertModel`` from the ``modeling_eurobert.py`` file
  of the checkpoint (remote code), loaded with eager attention. ``AutoModel``
  would give the PEFT wrapper of the model card, which applies a task adapter.
- The HF reference runs each sequence without padding. The model under test
  runs the same sequence in a padded bucket, and the tests compare only the
  real rows.
- The pooled reference is the pooling of the checkpoint's ``custom_st``
  module: the hidden state of the last real token, then L2 normalization.

The worker loaders are top-level functions. Use them with
``functools.partial``, so that ``MPExecutor`` can pickle them.
"""

import json
import os
import shutil
import struct

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from _local_src import src_module

MODEL_ID = "jinaai/jina-embeddings-v5-text-nano"
HF_REVISION = "8a7f00aac812071b69403df470f1038ec85f8925"
CHECKPOINT_ENV = "JINA_V5_CHECKPOINT"

# The checkpoint files that the CPU tests read: the config, the remote code
# of the HF reference, and the safetensors header of the weights.
REMOTE_CODE_FILES = (
    "configuration_eurobert.py",
    "configuration_jina_embeddings_v5.py",
    "modeling_eurobert.py",
)
WEIGHTS_FILE = "model.safetensors"

LAYER_IDX = 0
BLOCK_SIZE = 16


# =============================================================================
# Checkpoint files
# =============================================================================


def _env_checkpoint() -> str | None:
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set "
            f"{CHECKPOINT_ENV} to a local copy of {MODEL_ID} at revision "
            f"{HF_REVISION}."
        )
    return path


def get_checkpoint() -> str:
    """Return a local directory with the full checkpoint (weights included).

    Use ``JINA_V5_CHECKPOINT`` when it is set. Otherwise download the pinned
    revision of ``MODEL_ID`` (about 440 MB) without the task adapters, which
    the implementation does not apply.
    """
    path = _env_checkpoint()
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, ignore_patterns=["adapters/*"]
    )


def get_reference_files() -> str:
    """Return a local directory with the config and the remote code only.

    Use ``JINA_V5_CHECKPOINT`` when it is set. Otherwise download
    ``config.json`` and the ``*.py`` files of the pinned revision (no
    weights).
    """
    path = _env_checkpoint()
    if path:
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["config.json", *REMOTE_CODE_FILES],
    )


def load_config_dict(checkpoint: str) -> dict:
    """Return the raw ``config.json`` dict. A dict is picklable."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return json.load(f)


def weights_header(checkpoint: str) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return ``{name: (shape, dtype)}`` of the checkpoint weights.

    Read the safetensors header of the local weights file when the directory
    has it. Otherwise fetch only the header of the pinned revision from the
    Hub. Neither way reads tensor data.
    """
    path = os.path.join(checkpoint, WEIGHTS_FILE)
    if os.path.isfile(path):
        with open(path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(header_len))
        return {
            k: (tuple(v["shape"]), v["dtype"])
            for k, v in header.items()
            if k != "__metadata__"
        }
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(MODEL_ID, revision=HF_REVISION)
    out = {}
    for file_metadata in metadata.files_metadata.values():
        for name, info in file_metadata.tensors.items():
            out[name] = (tuple(info.shape), info.dtype)
    return out


# =============================================================================
# HF reference
# =============================================================================


def load_hf_encoder(checkpoint: str, dtype: torch.dtype) -> nn.Module:
    """Load the checkpoint's ``EuroBertModel`` with eager attention.

    The base encoder weights have no key prefix, so they load directly into
    ``EuroBertModel``.
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    hf_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    encoder_cls = get_class_from_dynamic_module(
        "modeling_eurobert.EuroBertModel", checkpoint
    )
    model = encoder_cls.from_pretrained(
        checkpoint,
        config=hf_config,
        dtype=dtype,
        attn_implementation="eager",
    )
    return model.eval()


@torch.no_grad()
def hf_last_hidden(model: nn.Module, token_ids: list[int]) -> torch.Tensor:
    """Return the ``[L, H]`` final hidden states of one unpadded sequence."""
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
    return out.last_hidden_state[0].detach()


@torch.no_grad()
def hf_layer_attention(
    model: nn.Module, hidden: torch.Tensor, layer_idx: int = LAYER_IDX
) -> torch.Tensor:
    """Return the ``[L, H]`` output of one HF attention module.

    ``hidden`` is ``[L, H]`` with no padding. A ``None`` mask gives full
    bidirectional attention over the ``L`` tokens.
    """
    dtype = next(model.parameters()).dtype
    h = hidden.to(dtype).unsqueeze(0)
    pos = torch.arange(h.shape[1], dtype=torch.long).unsqueeze(0)
    position_embeddings = model.rotary_emb(h, pos)
    out, _ = model.layers[layer_idx].self_attn(
        h, position_embeddings=position_embeddings, attention_mask=None
    )
    return out[0].detach()


def pool_last_normalize(hidden: torch.Tensor, real_len: int) -> torch.Tensor:
    """Apply the checkpoint ``custom_st`` pooling to ``[T, H]`` hidden states."""
    return F.normalize(hidden[real_len - 1].float(), p=2, dim=-1)


def hf_embeddings(
    checkpoint: str, token_ids: list[list[int]]
) -> dict[str, torch.Tensor]:
    """Return the FP32 and BF16 HF embeddings, ``[N, H]`` each, of the inputs."""
    out = {}
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        model = load_hf_encoder(checkpoint, dtype)
        out[name] = torch.stack(
            [
                pool_last_normalize(hf_last_hidden(model, ids), len(ids))
                for ids in token_ids
            ]
        )
        del model
    return out


# =============================================================================
# Tiny random-weight checkpoint
# =============================================================================

# A EuroBERT encoder of the checkpoint's architecture, scaled down. At TP 2
# each rank has 2 query heads of head_dim 64 and 256 MLP channels. The RoPE
# theta, the norm epsilon and the special token IDs stay those of the real
# config. ``vocab_size`` is a multiple of the TP degree.
TINY_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 2,
    "mask_token_id": 3,
}


def make_tiny_checkpoint(
    reference_dir: str, model_dir: str, num_key_value_heads: int, seed: int = 0
) -> str:
    """Write a random-weight tiny checkpoint of the architecture to ``model_dir``.

    The checkpoint has the real ``config.json`` with ``TINY_OVERRIDES``, the
    remote code of ``reference_dir``, and BF16 weights with the key names of
    the real checkpoint. The norm weights are random too, so a norm in the
    wrong place changes the result.

    Args:
        reference_dir: Directory with the real ``config.json`` and remote code.
        model_dir: Output directory.
        num_key_value_heads: KV head count (4 is MHA, 2 is GQA).
        seed: Seed of the random weights.

    Returns:
        ``model_dir``.
    """
    from safetensors.torch import save_file
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    os.makedirs(model_dir, exist_ok=True)
    for name in REMOTE_CODE_FILES:
        shutil.copy(os.path.join(reference_dir, name), model_dir)
    config_dict = load_config_dict(reference_dir)
    config_dict.update(TINY_OVERRIDES, num_key_value_heads=num_key_value_heads)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    config_cls = get_class_from_dynamic_module(
        "configuration_eurobert.EuroBertConfig", model_dir
    )
    encoder_cls = get_class_from_dynamic_module(
        "modeling_eurobert.EuroBertModel", model_dir
    )
    hf_config = config_cls(
        **{k: v for k, v in config_dict.items() if k not in ("auto_map",)}
    )
    torch.manual_seed(seed)
    model = encoder_cls(hf_config)
    state = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("norm.weight"):
            tensor = 1.0 + 0.2 * torch.randn_like(tensor)
        else:
            tensor = 0.05 * torch.randn_like(tensor)
        state[name] = tensor.to(torch.bfloat16).contiguous()
    save_file(state, os.path.join(model_dir, WEIGHTS_FILE))
    return model_dir


# =============================================================================
# Inputs
# =============================================================================


def random_token_ids(
    seed: int, length: int, low: int, high: int, eos_token_id: int
) -> list[int]:
    """Return ``length`` seeded token IDs that end with the EOS token.

    The tokenizer of the checkpoint adds no BOS token and appends EOS, so a
    tokenized input ends with ``eos_token_id``. The other IDs are drawn from
    ``[low, high)``, which the caller keeps clear of the special tokens.
    """
    generator = torch.Generator().manual_seed(seed)
    body = torch.randint(low, high, (length - 1,), generator=generator)
    return body.tolist() + [eos_token_id]


def padded_positions(real_len: int, bucket: int) -> torch.Tensor:
    """Return the runner positions of one sequence in a padded bucket.

    The runner gives each pad token the last real position.
    """
    positions = torch.arange(bucket, dtype=torch.int32)
    positions[real_len:] = real_len - 1
    return positions


def padded_token_ids(token_ids: list[int], bucket: int, pad_id: int) -> torch.Tensor:
    ids = torch.full((bucket,), pad_id, dtype=torch.int32)
    ids[: len(token_ids)] = torch.tensor(token_ids, dtype=torch.int32)
    return ids


def build_attn_metadata(num_layers: int, bucket: int) -> dict:
    """Return the per-layer attention metadata of one prefill in a bucket.

    The runner pads the prompt to the bucket and reports the bucket size as
    ``max_query_len``.
    """
    blocks = (bucket + BLOCK_SIZE - 1) // BLOCK_SIZE
    layer = {
        "max_query_len": bucket,
        "decode_token_threshold": 1,
        "slot_mapping": torch.arange(bucket, dtype=torch.int64),
        "block_size": BLOCK_SIZE,
        "block_table_tensor": torch.arange(blocks, dtype=torch.int64).view(1, -1),
        "cached_seq_len": None,
        "kv_segment_size": None,
        "max_blocks_per_seq": blocks,
    }
    return {f"layers.{i}.self_attn": dict(layer) for i in range(num_layers)}


# =============================================================================
# Modules under test (run inside MPExecutor workers)
# =============================================================================


class AttentionUnderTest(nn.Module):
    """Run the attention of ``src/`` on the SP slice of this rank.

    The wrapper computes RoPE and the key bounds with the ``src/`` code, as
    the encoder does.
    """

    def __init__(self, attn: nn.Module, rotary: nn.Module, rank: int, world_size: int):
        super().__init__()
        self.attn = attn
        self.rotary = rotary
        self.rank = rank
        self.world_size = world_size

    def forward(self, hidden_states, positions):
        build_key_bounds = src_module("model").build_key_bounds

        per_rank = hidden_states.shape[0] // self.world_size
        start = self.rank * per_rank
        local = hidden_states[start : start + per_rank]
        position_embeddings = self.rotary(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        key_bounds = build_key_bounds(positions, self.attn.num_attention_heads_per_rank)
        return self.attn(local, position_embeddings, key_bounds)


class EncoderUnderTest(nn.Module):
    """Run the full encoder of ``src/`` (all layers) with the runner inputs."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, positions, attn_metadata):
        return self.encoder(input_ids, positions.to(torch.int32), attn_metadata)


def _src_config(config_dict: dict):
    from vllm_neuron.model.neuron_config import NeuronConfig

    jina_v5_config_from_hf = src_module("config").jina_v5_config_from_hf
    return jina_v5_config_from_hf(config_dict, NeuronConfig(), torch.bfloat16)


def load_attention(checkpoint: str, config_dict: dict) -> nn.Module:
    """Build and load the layer-0 attention on CPU (``MPExecutor`` model_load)."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    model = src_module("model")
    config = _src_config(config_dict)
    attn = model.JinaEmbeddingsV5Attention(config, layer_idx=LAYER_IDX)
    prefix = f"layers.{LAYER_IDX}.self_attn"
    mappings = {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
    }
    rank, world_size = dist.get_rank(), dist.get_world_size()
    result = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        rank, world_size, attn, mappings, "cpu"
    )
    attn.load_state_dict(result.state_dict, strict=False, assign=True)
    wrapper = AttentionUnderTest(
        attn, model.JinaEmbeddingsV5RotaryEmbedding(config), rank, world_size
    )
    return wrapper.eval()


def load_encoder(checkpoint: str, config_dict: dict) -> nn.Module:
    """Build and load the full encoder on CPU (``MPExecutor`` model_load).

    The load uses the loader of the serving path. It fails if a checkpoint
    tensor is not used or a parameter stays unloaded.
    """
    model = src_module("model")
    config = _src_config(config_dict)
    with torch.device("meta"):
        encoder = model.JinaEmbeddingsV5Encoder(config)
    result = model.load_encoder_weights(
        encoder,
        checkpoint,
        "cpu",
        None,
        prefix="",
        rank=dist.get_rank(),
        pipelined=False,
    )
    if result.unexpected_keys:
        raise RuntimeError(
            f"{len(result.unexpected_keys)} checkpoint tensors are not used, "
            f"for example {sorted(result.unexpected_keys)[:3]}."
        )
    meta = [n for n, p in encoder.named_parameters() if p.device.type == "meta"]
    if meta:
        raise RuntimeError(f"Parameters stay on the meta device: {meta[:3]}.")
    return EncoderUnderTest(encoder).eval()
