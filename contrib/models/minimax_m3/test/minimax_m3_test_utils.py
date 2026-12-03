# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiniMax-M3 contrib tests.

* The pinned checkpoint: its ``config.json``, its weight index and its
  tokenizer files come from ``MINIMAX_M3_CHECKPOINT_DIR`` (a local snapshot of
  the pinned revision; the weight shards are not needed) or from the
  Hugging Face Hub at the pinned revision. No test here reads a weight shard
  of the real checkpoint.
* A seeded tiny checkpoint in the key layout of the real checkpoint
  (``language_model.model.*`` with per-expert ``w1``/``w2``/``w3`` tensors, an
  fp32 router and score correction bias, the sparse attention indexer tensors
  and the vision tower tensors), and the transformers reference model that
  loads it.
* A thread harness that runs one TP rank in each thread, with a fake TP group
  that gives the all-gather, reduce-scatter and all-reduce of the ranks.
"""

import json
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

ARCHITECTURE = "MiniMaxM3SparseForConditionalGeneration"
MODEL_ID = "MiniMaxAI/MiniMax-M3"
# The HF revision that the tests and the README pin.
REVISION = "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe"
# A local snapshot of REVISION. The unit tests read only its config.json,
# model.safetensors.index.json and tokenizer files.
CHECKPOINT_ENV = "MINIMAX_M3_CHECKPOINT_DIR"
TEXT_PREFIX = "language_model.model."

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
)


def checkpoint_file(name: str) -> str:
    """Return the path of one small file of the pinned checkpoint."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        path = os.path.join(local, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local!r} has no {name}. Point it to a snapshot "
                f"of {MODEL_ID} at revision {REVISION}."
            )
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def read_weight_map() -> dict[str, str]:
    """Return the tensor-to-shard map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def copy_tokenizer(directory: str) -> None:
    """Copy the tokenizer files of the pinned checkpoint into ``directory``."""
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(directory, name))


def key_pattern(key: str) -> str:
    """Replace each layer and expert index of a checkpoint key with ``N``."""
    return re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", key))


# -- Tiny checkpoint ----------------------------------------------------------


@dataclass(frozen=True)
class TinyDims:
    """A tiny MiniMax-M3 with the head geometry of the real one at TP 8.

    8 Q heads and 2 KV heads: TP 8 gives each rank 1 Q head (padded to 2) and
    1 KV head, and each KV head is on 4 ranks, as TP 64 does for the 64 Q
    heads and 4 KV heads of MiniMax-M3. TP 8 gives each rank 2 of the 16
    experts, as TP 64 does for the 128 experts. Layer 0 is dense with full
    attention; layers 1 and 2 are MoE layers with the sparse attention
    indexer, as layers 3 to 59 are.
    """

    vocab_size: int = 512
    hidden_size: int = 256
    num_hidden_layers: int = 3
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 128
    rotary_dim: int = 64
    dense_intermediate_size: int = 256
    intermediate_size: int = 64
    shared_intermediate_size: int = 64
    num_local_experts: int = 16
    num_experts_per_tok: int = 4
    index_heads: int = 2
    index_dim: int = 128
    moe_layer_freq: tuple[int, ...] = (0, 1, 1)


def tiny_config_dict(dims: TinyDims = TinyDims()) -> dict:
    """Return a ``config.json`` in the layout of the pinned checkpoint."""
    freq = list(dims.moe_layer_freq)
    text = {
        "hidden_size": dims.hidden_size,
        "intermediate_size": dims.intermediate_size,
        "num_hidden_layers": dims.num_hidden_layers,
        "num_attention_heads": dims.num_attention_heads,
        "num_key_value_heads": dims.num_key_value_heads,
        "head_dim": dims.head_dim,
        "vocab_size": dims.vocab_size,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-06,
        "use_gemma_norm": True,
        "attention_output_gate": False,
        "rope_theta": 5000000,
        "rotary_dim": dims.rotary_dim,
        "partial_rotary_factor": dims.rotary_dim / dims.head_dim,
        "hidden_act": "swigluoai",
        "use_qk_norm": True,
        "tie_word_embeddings": False,
        "dense_intermediate_size": dims.dense_intermediate_size,
        "shared_intermediate_size": dims.shared_intermediate_size,
        "num_local_experts": dims.num_local_experts,
        "num_experts_per_tok": dims.num_experts_per_tok,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "use_routing_bias": True,
        "moe_layer_freq": freq,
        "qk_norm_type": "per_head",
        "num_mtp_modules": 7,
        "num_nextn_predict_layers": 1,
        "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0,
        "routed_scaling_factor": 2.0,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_index_dim": dims.index_dim,
            "sparse_num_index_heads": dims.index_heads,
            "sparse_topk_blocks": 16,
            "sparse_block_size": 128,
            "sparse_disable_index_value": freq,
            "sparse_score_type": "max",
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_attention_freq": freq,
        },
        "bos_token_id": 1,
        "eos_token_id": 2,
        "architectures": ["MiniMaxM3SparseForCausalLM"],
    }
    vision = {
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "patch_size": 14,
        "image_size": 56,
        "projection_dim": dims.hidden_size,
        "position_embedding_type": "rope",
        "rope_mode": "3d",
        "rope_theta": 10000.0,
        "attention_dropout": 0.0,
        "hidden_act": "gelu",
        "initializer_factor": 1.0,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-05,
        "model_type": "clip_vision_model",
        "num_channels": 3,
        "vocab_size": 32000,
        "img_token_compression_config": {
            "image_token_compression_method": "patch_merge",
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_segment_max_frames": 4,
    }
    return {
        "architectures": [ARCHITECTURE],
        # The pinned config.json names its remote config class too. The tests
        # do not ship that file, so a load that ran remote code would fail.
        "auto_map": {"AutoConfig": "configuration_minimax_m3_vl.MiniMaxM3VLConfig"},
        "model_type": "minimax_m3_vl",
        "text_config": text,
        "vision_config": vision,
        "img_token_compression_config": {
            "image_token_compression_method": "patch_merge",
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "image_seq_length": 4,
        "image_token_index": 3,
        "video_token_index": 4,
        "multimodal_projector_bias": True,
        "num_reward_heads": 0,
        "process_image_mode": "dynamic_res",
        "projector_hidden_act": "gelu",
        "vision_feature_layer": -1,
        "vision_feature_select_strategy": "full",
        "torch_dtype": "bfloat16",
        "projector_hidden_size": dims.hidden_size,
    }


# The scale of the expert, shared expert and dense MLP gate and up weights.
# The projections then reach the SwiGLU clamp limit (7) for some channels.
_MLP_SCALE = 5.0


def tiny_text_state_dict(dims: TinyDims, seed: int) -> dict[str, torch.Tensor]:
    """Return the text tensors of a tiny checkpoint in the real key layout.

    The router weight and the score correction bias are fp32, as in the
    pinned checkpoint. Every other tensor is bf16.
    """
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=1.0, dtype=torch.bfloat16):
        fan_in = shape[-1]
        w = torch.randn(*shape, generator=gen) * (scale / fan_in**0.5)
        return w.to(dtype)

    def norm(n):
        return (torch.randn(n, generator=gen) * 0.1).to(torch.bfloat16)

    h, d = dims.hidden_size, dims.head_dim
    sd = {
        TEXT_PREFIX + "embed_tokens.weight": rand(dims.vocab_size, h, scale=16.0),
        TEXT_PREFIX + "norm.weight": norm(h),
        "language_model.lm_head.weight": rand(dims.vocab_size, h),
    }
    for i, moe in enumerate(dims.moe_layer_freq):
        p = f"{TEXT_PREFIX}layers.{i}."
        sd[p + "input_layernorm.weight"] = norm(h)
        sd[p + "post_attention_layernorm.weight"] = norm(h)
        a = p + "self_attn."
        sd[a + "q_proj.weight"] = rand(dims.num_attention_heads * d, h)
        sd[a + "k_proj.weight"] = rand(dims.num_key_value_heads * d, h)
        sd[a + "v_proj.weight"] = rand(dims.num_key_value_heads * d, h)
        sd[a + "o_proj.weight"] = rand(h, dims.num_attention_heads * d)
        sd[a + "q_norm.weight"] = norm(d)
        sd[a + "k_norm.weight"] = norm(d)
        if moe:
            # The sparse attention indexer: kept in the checkpoint, not loaded.
            sd[a + "index_q_proj.weight"] = rand(dims.index_heads * dims.index_dim, h)
            sd[a + "index_k_proj.weight"] = rand(dims.index_dim, h)
            sd[a + "index_q_norm.weight"] = norm(dims.index_dim)
            sd[a + "index_k_norm.weight"] = norm(dims.index_dim)
            m = p + "block_sparse_moe."
            sd[m + "gate.weight"] = rand(
                dims.num_local_experts, h, scale=2.0, dtype=torch.float32
            )
            sd[m + "e_score_correction_bias"] = (
                torch.rand(dims.num_local_experts, generator=gen) * 0.5
            ).to(torch.float32)
            inter = dims.intermediate_size
            for e in range(dims.num_local_experts):
                x = f"{m}experts.{e}."
                sd[x + "w1.weight"] = rand(inter, h, scale=_MLP_SCALE)
                sd[x + "w3.weight"] = rand(inter, h, scale=_MLP_SCALE)
                sd[x + "w2.weight"] = rand(h, inter)
            s = m + "shared_experts."
            shared = dims.shared_intermediate_size
            sd[s + "gate_proj.weight"] = rand(shared, h, scale=_MLP_SCALE)
            sd[s + "up_proj.weight"] = rand(shared, h, scale=_MLP_SCALE)
            sd[s + "down_proj.weight"] = rand(h, shared)
        else:
            inter = dims.dense_intermediate_size
            sd[p + "mlp.gate_proj.weight"] = rand(inter, h, scale=_MLP_SCALE)
            sd[p + "mlp.up_proj.weight"] = rand(inter, h, scale=_MLP_SCALE)
            sd[p + "mlp.down_proj.weight"] = rand(h, inter)
    return sd


# transformers parameter name prefix -> checkpoint key prefix, for the vision
# tower and the projector (the inverse of the transformers key renaming).
_VISION_RENAMES = (
    (
        "model.vision_tower.embeddings.proj.",
        "vision_tower.vision_model.embeddings.patch_embedding.",
    ),
    ("model.vision_tower.layers.", "vision_tower.vision_model.encoder.layers."),
    ("model.vision_tower.pre_layrnorm.", "vision_tower.vision_model.pre_layrnorm."),
    ("model.multi_modal_projector.linear_1.", "multi_modal_projector.linear_1."),
    ("model.multi_modal_projector.linear_2.", "multi_modal_projector.linear_2."),
    ("model.multi_modal_projector.merge_linear_1.", "patch_merge_mlp.linear_1."),
    ("model.multi_modal_projector.merge_linear_2.", "patch_merge_mlp.linear_2."),
)


def tiny_vision_state_dict(config_dir: str, seed: int) -> dict[str, torch.Tensor]:
    """Return seeded vision tower and projector tensors in the checkpoint layout.

    The text model does not load them. They are in the tiny checkpoint so that
    the loader runs on a checkpoint that has them, as the real one has.
    """
    from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl as hf

    # The transformers config class, by name: vLLM registers its own config
    # class for the model type with AutoConfig.
    config = hf.MiniMaxM3VLConfig.from_pretrained(config_dir)
    torch.manual_seed(seed)
    vision = hf.MiniMaxM3VLVisionModel(config.vision_config)
    projector = hf.MiniMaxM3VLMultiModalProjector(config)
    named = {f"model.vision_tower.{k}": v for k, v in vision.state_dict().items()}
    named.update(
        {
            f"model.multi_modal_projector.{k}": v
            for k, v in projector.state_dict().items()
        }
    )
    out = {}
    for name, tensor in named.items():
        for src, dst in _VISION_RENAMES:
            if name.startswith(src):
                out[dst + name[len(src) :]] = tensor.detach().to(torch.bfloat16)
                break
        else:
            raise KeyError(f"No checkpoint name for the vision tensor {name}.")
    return out


def write_tiny_checkpoint(
    directory: str, dims: TinyDims = TinyDims(), seed: int = 0, shards: int = 2
) -> str:
    """Write a seeded tiny checkpoint in the layout of the pinned checkpoint."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(tiny_config_dict(dims), f, indent=2)
    tensors = tiny_text_state_dict(dims, seed)
    tensors.update(tiny_vision_state_dict(directory, seed + 1))
    names = sorted(tensors)
    weight_map = {}
    for s in range(shards):
        part = names[s::shards]
        file = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        save_file(
            {k: tensors[k].contiguous() for k in part}, os.path.join(directory, file)
        )
        weight_map.update({k: file for k in part})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    return directory


def read_checkpoint(directory: str) -> dict[str, torch.Tensor]:
    """Read every tensor of a checkpoint directory in its stored dtype."""
    from safetensors.torch import load_file

    out = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(".safetensors"):
            out.update(load_file(os.path.join(directory, name)))
    return out


# -- transformers reference ---------------------------------------------------


def load_hf_reference(directory: str, dtype: torch.dtype):
    """Load the transformers MiniMax-M3 model of a checkpoint, in eval mode.

    The model loads in fp32, so the fp32 router tensors keep their checkpoint
    values. For ``dtype=torch.bfloat16`` the function then casts every other
    parameter and persistent buffer to bf16 in place, as a BF16 load does. The
    tensors that the checkpoint stores in fp32 (the router weight and the
    score correction bias) stay in fp32, as the Neuron model keeps them.

    Returns:
        ``(model, loading_info)``.
    """
    from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl as hf

    model, info = hf.MiniMaxM3SparseForConditionalGeneration.from_pretrained(
        directory,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    if dtype != torch.float32:
        cast_except_fp32_checkpoint_tensors(model, directory, dtype)
    return model.eval(), info


def cast_except_fp32_checkpoint_tensors(model, directory: str, dtype: torch.dtype):
    """Cast the model to ``dtype`` in place, except the router fp32 tensors.

    The router weight (``mlp.gate.weight``) and the score correction bias
    (``mlp.gate.e_score_correction_bias``) keep fp32. The non-persistent
    buffers (the RoPE ``inv_freq``) stay in fp32, as in a BF16 load.
    """
    keep = []
    for name, module in model.named_modules():
        if name.endswith(".mlp.gate") and hasattr(module, "e_score_correction_bias"):
            keep.append(module)
    keep_ids = {id(t) for m in keep for t in (m.weight, m.e_score_correction_bias)}
    for param in model.parameters():
        if id(param) not in keep_ids:
            param.data = param.data.to(dtype)
    persistent = set(model.state_dict(keep_vars=True))
    for prefix, module in model.named_modules():
        for name, buf in list(module.named_buffers(recurse=False)):
            full = f"{prefix}.{name}" if prefix else name
            if (
                full in persistent
                and buf.is_floating_point()
                and id(buf) not in keep_ids
            ):
                module._buffers[name] = buf.to(dtype)
    model.config.dtype = dtype
    return model


# -- Thread TP harness ------------------------------------------------------


class ThreadGroup:
    """Collectives between threads. Each thread is one TP rank.

    Each collective adds or concatenates the tensors of all ranks in rank
    order, so every rank gets the same result.
    """

    def __init__(self, world_size: int, timeout: float = 600.0):
        self.world_size = world_size
        self._slots: list[torch.Tensor | None] = [None] * world_size
        self._barrier = threading.Barrier(world_size, timeout=timeout)

    def abort(self) -> None:
        self._barrier.abort()

    def _exchange(self, rank: int, x: torch.Tensor) -> list[torch.Tensor]:
        self._slots[rank] = x
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values


class FakeTPGroup:
    """The TP group of one rank: the subset of ``GroupCoordinator`` that the model uses."""

    device_group = None

    def __init__(self, group: ThreadGroup, rank: int):
        self._group = group
        self.rank_in_group = rank
        self.world_size = group.world_size
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        values = self._group._exchange(self.rank_in_group, x)
        total = values[0]
        for v in values[1:]:
            total = total + v
        return total

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat(self._group._exchange(self.rank_in_group, x), dim=dim)

    def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        total = self.all_reduce(x)
        return torch.chunk(total, self.world_size, dim=dim)[self.rank_in_group]


_CURRENT = threading.local()


def current_tp_group():
    """Return the fake TP group of the rank that runs in this thread."""
    return _CURRENT.group


def run_ranks(fn, world_size: int) -> list:
    """Run ``fn(rank)`` on one thread for each rank, and return the results.

    In each thread, ``current_tp_group()`` returns the fake TP group of the
    rank. A failure on one rank aborts the collectives of the other ranks.
    """
    group = ThreadGroup(world_size)

    def task(rank):
        _CURRENT.group = FakeTPGroup(group, rank)
        try:
            return fn(rank)
        except BaseException:
            group.abort()
            raise

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(task, r) for r in range(world_size)]
        return [f.result() for f in futures]
