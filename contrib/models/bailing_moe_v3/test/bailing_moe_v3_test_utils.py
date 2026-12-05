# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the BailingMoeV3 contrib tests.

- The pinned ``config.json`` of ``inclusionAI/Ling-3.0-tiny``, so that the
  config tests need no download.
- The HF tensor names and shapes of a config, written out from the HF module
  structure (``modeling_bailing_moe_v3.py``), with the dtypes of the pinned
  safetensors files.
- A random-weight tiny checkpoint with the Ling-3.0 file layout.
- A fake TP group, so that a test can build the model at any TP degree
  without a process group.
- The step metadata of Model Runner V2 for direct calls of one layer.
"""

import json
import os
import shutil
from types import SimpleNamespace

import torch

MODEL_ID = "inclusionAI/Ling-3.0-tiny"
HF_REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
CHECKPOINT_ENV = "BAILING_MOE_V3_CHECKPOINT"
ARCHITECTURE = "BailingMoeV3ForCausalLM"

# The tensor-parallel degree of the integration test. The 16 attention heads
# give 2 heads of each mixer on each rank (2 MLA heads, 2 KDA heads), and the
# 512-wide expert intermediate gives 64 columns of each expert on each rank.
DEVICE_TP = 8

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_bailing_moe_v3.BailingMoeV3Config",
        "AutoModel": "modeling_bailing_moe_v3.BailingMoeV3Model",
        "AutoModelForCausalLM": "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
    },
    "embedding_dropout": 0.0,
    "eos_token_id": 156895,
    "expert_swiglu_limit_list": None,
    "first_k_dense_replace": 1,
    "gated_attention_proj_granularity_type": "head_wise",
    "group_norm_size": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1536,
    "initializer_range": 0.02,
    "intermediate_size": 4608,
    "kda_lower_bound": -5,
    "kda_safe_gate": True,
    "kv_lora_rank": 512,
    "layer_group_size": 4,
    "linear_silu": True,
    "max_position_embeddings": 131072,
    "max_window_layers": 20,
    "moe_intermediate_size": 512,
    "moe_router_enable_expert_bias": True,
    "moe_shared_expert_intermediate_size": 512,
    "mtp_loss_scaling_factor": 0,
    "mtp_use_kda": False,
    "n_group": 8,
    "no_kda_lora": True,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 16,
    "num_kv_heads_for_linear_attn": 0,
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 1,
    "output_dropout": 0.0,
    "output_router_logits": False,
    "pad_token_id": 156892,
    "partial_rotary_factor": 0.5,
    "q_lora_rank": 256,
    "qk_head_dim": 192,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06,
    "rope_interleave": True,
    "rope_scaling": None,
    "rope_theta": 6000000,
    "rotary_dim": 64,
    "routed_scaling_factor": 2.5,
    "router_dtype": "fp32",
    "scale_router_input": False,
    "score_function": "sigmoid",
    "scoring_func": "sigmoid",
    "seq_aux": True,
    "share_expert_swiglu_limit_list": None,
    "short_conv_kernel_size": 4,
    "tie_word_embeddings": False,
    "topk_group": 4,
    "topk_method": "noaux_tc",
    "transformers_version": "4.45.0",
    "up_proj_norm": False,
    "use_bias": False,
    "use_cache": True,
    "use_kda_lora": False,
    "use_mla_nope": False,
    "use_nGPT": False,
    "use_qk_norm": True,
    "use_qkv_bias": False,
    "v_head_dim": 128,
    "value_norm": False,
    "vocab_size": 157184,
    "model_type": "bailing_hybrid",
    "torch_dtype": "bfloat16",
}

# The tensor count of model.safetensors.index.json of MODEL_ID at HF_REVISION.
PINNED_NUM_TENSORS = 9283

# The tiny checkpoint of the CPU tests: the Ling-3.0 layer pattern with a
# group of 3 (two KDA layers, then one MLA layer) over 7 layers, so that the
# HF rule also makes the last layer, after the last full group, an MLA layer.
# Layer 0 is dense and layers 1 to 6 are MoE. At TP 2 each rank has 2 heads of
# each mixer and 16 columns of each expert.
TINY_TP = 2
TINY_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 128,
    "intermediate_size": 192,
    "num_hidden_layers": 7,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "layer_group_size": 3,
    "q_lora_rank": 48,
    "kv_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "qk_head_dim": 48,
    "rotary_dim": 16,
    "v_head_dim": 32,
    "rope_theta": 10000,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 32,
    "moe_shared_expert_intermediate_size": 32,
    "n_group": 4,
    "topk_group": 2,
    "max_position_embeddings": 4096,
    "pad_token_id": 0,
    "eos_token_id": 1,
}
TINY_MLA_LAYERS = [2, 5, 6]
TINY_KDA_LAYERS = [0, 1, 3, 4]
# The time that a test waits for the CPU worker processes of MPExecutor.
COLLECT_TIMEOUT_S = 1800.0

_CONFIG_MODULE = "configuration_bailing_moe_v3"


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned Ling-3.0-tiny checkpoint.

    ``BAILING_MOE_V3_CHECKPOINT`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace Hub:
    the config, tokenizer and safetensors files (about 16 GB) and the code of
    the checkpoint (``*.py``), which ``trust_remote_code`` loads.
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
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja"],
    )


def _write_config(directory: str, config: dict) -> str:
    """Write ``config.json`` with the test config class of ``configuration_bailing_moe_v3.py``."""
    os.makedirs(directory, exist_ok=True)
    shutil.copy(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"{_CONFIG_MODULE}.py"
        ),
        os.path.join(directory, f"{_CONFIG_MODULE}.py"),
    )
    config = dict(config)
    config["auto_map"] = {"AutoConfig": f"{_CONFIG_MODULE}.BailingMoeV3Config"}
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``.

    The ``auto_map`` names the test config class instead of the remote code of
    the checkpoint, so that ``AutoConfig`` loads it with no download.
    """
    return _write_config(directory, PINNED_CONFIG)


def load_hf_config(directory: str):
    """Load the config of a checkpoint directory as vLLM does."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory, trust_remote_code=True)


def tiny_config(**overrides) -> dict:
    """Return the config dict of the tiny checkpoint."""
    config = json.loads(json.dumps(PINNED_CONFIG))
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def _is_mla(cfg: dict, i: int) -> bool:
    group, n = cfg["layer_group_size"], cfg["num_hidden_layers"]
    return (i + 1) % group == 0 or i >= n // group * group


def hf_tensor_shapes(cfg: dict) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return the HF tensor names of ``cfg`` with their shapes and checkpoint dtypes.

    The names follow the modules of the HF ``BailingMoeV3ForCausalLM``. The
    checkpoint stores ``A_log``, ``dt_bias`` and ``expert_bias`` in FP32 and
    every other tensor in BF16.
    """
    bf16, fp32 = torch.bfloat16, torch.float32
    d, v, nh = cfg["hidden_size"], cfg["vocab_size"], cfg["num_attention_heads"]
    hd, w = cfg["head_dim"], cfg["short_conv_kernel_size"]
    qk = cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]
    kv_rank, rope = cfg["kv_lora_rank"], cfg["qk_rope_head_dim"]
    out = {
        "model.word_embeddings.weight": ((v, d), bf16),
        "model.norm.weight": ((d,), bf16),
        "lm_head.weight": ((v, d), bf16),
    }

    def mlp(prefix: str, inter: int) -> None:
        out[prefix + "gate_proj.weight"] = ((inter, d), bf16)
        out[prefix + "up_proj.weight"] = ((inter, d), bf16)
        out[prefix + "down_proj.weight"] = ((d, inter), bf16)

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        out[p + "input_layernorm.weight"] = ((d,), bf16)
        out[p + "post_attention_layernorm.weight"] = ((d,), bf16)
        a = p + "attention."
        if _is_mla(cfg, i):
            q_rank = cfg["q_lora_rank"]
            out[a + "q_a_proj.weight"] = ((q_rank, d), bf16)
            out[a + "q_a_layernorm.weight"] = ((q_rank,), bf16)
            out[a + "q_b_proj.weight"] = ((nh * qk, q_rank), bf16)
            out[a + "kv_a_proj_with_mqa.weight"] = ((kv_rank + rope, d), bf16)
            out[a + "kv_a_layernorm.weight"] = ((kv_rank,), bf16)
            out[a + "kv_b_proj.weight"] = (
                (nh * (cfg["qk_nope_head_dim"] + cfg["v_head_dim"]), kv_rank),
                bf16,
            )
            out[a + "g_proj.weight"] = ((nh, d), bf16)
            out[a + "dense.weight"] = ((d, nh * cfg["v_head_dim"]), bf16)
        else:
            for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                out[a + f"{name}.weight"] = ((nh * hd, d), bf16)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                out[a + f"{name}.weight"] = ((nh * hd, 1, w), bf16)
            out[a + "A_log"] = ((nh,), fp32)
            out[a + "dt_bias"] = ((nh * hd,), fp32)
            out[a + "b_proj.weight"] = ((nh, d), bf16)
            out[a + "o_norm.weight"] = ((hd,), bf16)
            out[a + "o_proj.weight"] = ((d, nh * hd), bf16)
        if cfg["num_experts"] is not None and i >= cfg["first_k_dense_replace"]:
            e = cfg["num_experts"]
            out[p + "mlp.gate.weight"] = ((e, d), bf16)
            out[p + "mlp.gate.expert_bias"] = ((e,), fp32)
            for j in range(e):
                mlp(p + f"mlp.experts.{j}.", cfg["moe_intermediate_size"])
            if cfg["num_shared_experts"]:
                mlp(
                    p + "mlp.shared_experts.",
                    cfg["moe_shared_expert_intermediate_size"]
                    * cfg["num_shared_experts"],
                )
        else:
            mlp(p + "mlp.", cfg["intermediate_size"])
    return out


def make_tiny_checkpoint(
    directory: str, seed: int = 42, stable_routing: bool = True, **overrides
) -> str:
    """Save a random-weight tiny BailingMoeV3 checkpoint into ``directory``.

    The tensors have the names, layouts and dtypes of the pinned checkpoint
    (``hf_tensor_shapes``), in two safetensors shards with an index. The norm
    weights are random around 1, ``A_log`` and ``dt_bias`` give decays in the
    range of a trained KDA layer, and the expert bias is random, so that the
    bias changes the routing. The directory also gets the config class of
    ``configuration_bailing_moe_v3.py``, which the ``auto_map`` names.

    A random router has many near ties, and the BF16 rounding of two runs then
    selects different experts for some tokens. With ``stable_routing`` (the
    default) the router logits are small and the expert bias is large, so the
    BF16 runs of vLLM and of the reference select the same experts and their
    logits can be compared. ``stable_routing=False`` gives token-dependent
    routing with near ties, for the FP32 component tests.
    """
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(seed)
    cfg = tiny_config(**overrides)

    def randn(shape, std):
        return torch.randn(shape, generator=gen) * std

    state = {}
    for name, (shape, dtype) in hf_tensor_shapes(cfg).items():
        if name.endswith("norm.weight"):
            t = 1.0 + randn(shape, 0.2)
        elif name.endswith("A_log"):
            t = torch.log(torch.rand(shape, generator=gen) * 15.0 + 1.0)
        elif name.endswith("dt_bias"):
            t = randn(shape, 0.5)
        elif name.endswith("expert_bias"):
            t = randn(shape, 1.0 if stable_routing else 0.05)
        elif "conv1d" in name:
            t = randn(shape, 0.3)
        elif name.endswith("word_embeddings.weight"):
            t = randn(shape, 0.5)
        elif name.endswith("mlp.gate.weight"):
            t = randn(shape, 0.02 if stable_routing else 0.1)
        else:
            t = randn(shape, 0.08)
        state[name] = t.to(dtype).contiguous()

    os.makedirs(directory, exist_ok=True)
    keys = sorted(state)
    half = len(keys) // 2
    shards = {
        "model-00001-of-00002.safetensors": keys[:half],
        "model-00002-of-00002.safetensors": keys[half:],
    }
    weight_map = {}
    for file_name, shard_keys in shards.items():
        save_file(
            {k: state[k] for k in shard_keys},
            os.path.join(directory, file_name),
            metadata={"format": "pt"},
        )
        weight_map.update({k: file_name for k in shard_keys})
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return _write_config(directory, cfg)


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of a checkpoint without the src loaders."""
    from safetensors.torch import load_file

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    tensors = {}
    for name in files:
        tensors.update(load_file(os.path.join(checkpoint, name)))
    return tensors


def load_rank_shard(model, checkpoint: str, rank: int) -> None:
    """Load the shard of ``rank`` of every parameter of ``model``, in process.

    Each parameter goes through the weight loader that the model attaches to
    it, with the checkpoint keys of ``model.checkpoint_mappings()``, as
    ``load_weights`` does, and is cast to the dtype of the parameter. The
    checkpoint loader of ``load_weights`` needs a process group;
    this helper does not, so a test can load one rank of any TP degree.
    """
    from safetensors import safe_open

    from vllm_neuron.utils.weight_loader import get_weight_loader

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    handles = {
        name: safe_open(os.path.join(checkpoint, name), framework="pt")
        for name in sorted(set(weight_map.values()))
    }
    mappings = model.checkpoint_mappings()
    state = {}
    for name, param in model.named_parameters():
        keys = mappings.get(name, name)
        keys = [keys] if isinstance(keys, str) else keys
        slices = [handles[weight_map[key]].get_slice(key) for key in keys]
        state[name] = get_weight_loader(param).load(slices, rank).to(param.dtype)
    model.load_state_dict(state, strict=True, assign=True)


# =============================================================================
# TP without a process group
# =============================================================================


class FakeTPGroup:
    """A TP group of one process that stands for one rank of ``world_size``.

    ``all_gather`` repeats the input and ``reduce_scatter`` keeps the first
    shard, so a test can run the layers of one rank and compare the partial
    sums. ``all_reduce`` leaves the input unchanged.
    """

    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat([x] * self.world_size, dim=dim)

    def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.chunk(x, self.world_size, dim=dim)[0]

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x


def patch_tp_group(monkeypatch, model_module, world_size: int, rank: int = 0) -> None:
    """Give the model code and its parallel layers the same TP size and rank.

    The model reads its TP geometry from ``get_tp_group``. The embedding and
    the LM head read the size and rank of their process group through
    ``torch.distributed``; the fake below answers for those modules only.
    """
    import vllm_neuron.nn.cpl as cpl
    import vllm_neuron.nn.embedding as embedding

    group = FakeTPGroup(world_size, rank)
    monkeypatch.setattr(model_module, "get_tp_group", lambda: group)
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda group=None: world_size,
        get_rank=lambda group=None: rank,
        group=SimpleNamespace(WORLD=None),
    )
    for module in (cpl, embedding):
        monkeypatch.setattr(module, "dist", fake_dist)


# =============================================================================
# Step metadata of Model Runner V2
# =============================================================================


def attention_metadata(
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
) -> dict:
    """Return the metadata of an MLA layer, as the forward adapter gives it."""
    return {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.int64),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }


def recurrent_metadata(
    max_query_len: int,
    pages: list[int],
    cold: list[bool],
) -> dict:
    """Return the metadata of a KDA layer that reads and writes one page per row.

    Page 0 is the null page: a row that reads it reads zeros, and a row that
    writes it writes nothing.
    """
    rows = len(pages)
    page_ids = torch.tensor(pages, dtype=torch.int32).view(rows, 1)
    return {
        "block_table_tensor": page_ids.clone(),
        "slot_mapping": torch.zeros(rows, dtype=torch.int64),
        "max_query_len": max_query_len,
        "block_size": 1,
        "max_blocks_per_seq": 1,
        "decode_token_threshold": 1,
        "recurrent_state_read_page_ids": page_ids.clone(),
        "recurrent_state_write_page_ids": page_ids.clone(),
        "recurrent_state_read_valid": torch.tensor(
            [p > 0 and not c for p, c in zip(pages, cold, strict=True)],
            dtype=torch.bool,
        ),
        "recurrent_state_write_valid_mask": torch.tensor(
            [[p > 0] for p in pages], dtype=torch.bool
        ),
        "recurrent_state_cold": torch.tensor(cold, dtype=torch.bool),
        "recurrent_cache_mode": "none",
        "recurrent_num_speculative_blocks": 0,
    }


@torch.no_grad()
def reference_teacher_forced_logits(
    reference, prompt: list[int], tokens: list[int]
) -> torch.Tensor:
    """Return the FP32 logits of the reference that select each of ``tokens``.

    One forward over the prompt and the tokens, without a cache. Row ``i``
    holds the logits after the prompt and ``tokens[:i]``.
    """
    ids = torch.tensor([prompt + tokens[:-1]], dtype=torch.long)
    logits = reference(ids).logits[0].float()
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]
