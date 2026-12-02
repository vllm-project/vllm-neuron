# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Falcon (tiiuae/falcon-40b) contrib tests.

This file travels with the model. It sits at the ``test/`` root because
``test/unit`` and ``test/integration`` both use it. Tests load it with
``_local_src.helper("falcon_test_utils")``, and it reaches the implementation
under ``src/`` through ``_local_src`` as well.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``) and a copy of its
  ``config.json``. ``FALCON_CHECKPOINT_PATH`` points at a local copy of the
  checkpoint. Without it, ``resolve_checkpoint`` downloads the safetensors files
  of the pinned revision from the HuggingFace Hub (about 84 GB).
- The HF reference loader of the integration test. It loads the
  ``FalconForCausalLM`` class of transformers, not the remote code that the
  checkpoint's ``auto_map`` names.
- A tiny random-weight checkpoint with the Falcon-40B structure, and the
  picklable ``MPExecutor`` harness that runs it on CPU ranks. The unit tests
  use them, so they need no download.
"""

import importlib.util
import os
import pathlib
import sys

import torch
from torch import nn


def _load_local_src():
    name = "contrib_falcon_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# =============================================================================
# The pinned checkpoint
# =============================================================================

MODEL_ID = "tiiuae/falcon-40b"
HF_REVISION = "05ab2ee8d6b593bdbab17d728de5c028a7a94d83"
CHECKPOINT_ENV = "FALCON_CHECKPOINT_PATH"
ARCHITECTURE = "FalconForCausalLM"

# The files that the tests read. The checkpoint also has PyTorch .bin copies of
# the weights and remote modeling code, and the tests need neither.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors"]

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "alibi": False,
    "apply_residual_connection_post_layernorm": False,
    "architectures": ["FalconForCausalLM"],
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_falcon.FalconConfig",
        "AutoModel": "modeling_falcon.FalconModel",
        "AutoModelForSequenceClassification": "modeling_falcon.FalconForSequenceClassification",
        "AutoModelForTokenClassification": "modeling_falcon.FalconForTokenClassification",
        "AutoModelForQuestionAnswering": "modeling_falcon.FalconForQuestionAnswering",
        "AutoModelForCausalLM": "modeling_falcon.FalconForCausalLM",
    },
    "bias": False,
    "bos_token_id": 11,
    "eos_token_id": 11,
    "hidden_dropout": 0.0,
    "hidden_size": 8192,
    "initializer_range": 0.02,
    "layer_norm_epsilon": 1e-05,
    "model_type": "falcon",
    "new_decoder_architecture": True,
    "num_attention_heads": 128,
    "num_hidden_layers": 60,
    "num_kv_heads": 8,
    "parallel_attn": True,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.27.4",
    "use_cache": True,
    "vocab_size": 65024,
}

# The single-node tensor-parallel degree of the integration test and the
# README. 128 Q heads and 8 KV heads: TP 32 gives 4 Q heads and 1 KV head per
# rank (each KV head is on 4 ranks).
TP_SIZE = 32


def resolve_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint.

    ``FALCON_CHECKPOINT_PATH`` wins. Otherwise download the JSON and
    safetensors files of ``HF_REVISION`` (the HF cache keeps them).
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isdir(local):
            raise FileNotFoundError(f"{CHECKPOINT_ENV}={local} is not a directory.")
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def hf_config(checkpoint: str | None = None, **overrides):
    """Return the transformers FalconConfig of the checkpoint.

    Without a checkpoint, use ``PINNED_CONFIG``. The class is the one that
    transformers ships, so the ``auto_map`` remote code is never imported.
    """
    from transformers import FalconConfig as HFFalconConfig

    if checkpoint is None:
        config = {k: v for k, v in PINNED_CONFIG.items() if k != "auto_map"}
        return HFFalconConfig(**{**config, **overrides})
    return HFFalconConfig.from_pretrained(checkpoint, **overrides)


def reference_loader(model_checkpoint: str, dtype: torch.dtype, config=None, **_):
    """Load the HF reference model for ``get_cached_reference_goldens``.

    The default loader of ``vllm_neuron.accuracy`` sets
    ``trust_remote_code=True``, which would run the remote code that the
    checkpoint's ``auto_map`` names. This loader uses the ``FalconForCausalLM``
    class of transformers with SDPA attention, which is the default attention
    of the shared loader. It loads the BF16 weights, then casts to ``dtype``.
    """
    from transformers import FalconForCausalLM as HFFalconForCausalLM

    if config is None or getattr(config, "model_type", "") != "falcon":
        config = hf_config(model_checkpoint)
    model = HFFalconForCausalLM.from_pretrained(
        model_checkpoint,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    return model.to(dtype).eval()


# =============================================================================
# A tiny checkpoint with the Falcon-40B structure
# =============================================================================

# Grouped QKV, two parallel LayerNorms, RoPE, no bias, exact GELU, tied
# embeddings. At TP 4 each rank holds 2 Q heads and 1 KV head, and each KV head
# is on 2 ranks, as each KV head of Falcon-40B is on 4 ranks at TP 32.
TINY_CONFIG = {
    "hidden_size": 512,
    "num_attention_heads": 8,
    "num_kv_heads": 2,
    "ffn_hidden_size": 1024,
    "vocab_size": 1024,
    "num_hidden_layers": 2,
    "new_decoder_architecture": True,
    "parallel_attn": True,
    "bias": False,
    "alibi": False,
    "layer_norm_epsilon": 1e-5,
    "max_position_embeddings": 2048,
}
TINY_TP = 4
BLOCK_SIZE = 32
# The cache has NUM_BLOCKS blocks. Block 0 is the null block, as in the vLLM
# scheduler, and the sequence uses blocks 1 to SEQ_BLOCKS. The last block is
# never used, so a write to it is a write through a padding slot.
NUM_BLOCKS = 20
SEQ_BLOCKS = 16


def write_tiny_checkpoint(path: str, seed: int = 0) -> str:
    """Save a random-weight HF Falcon checkpoint with ``TINY_CONFIG`` in BF16."""
    from transformers import FalconConfig as HFFalconConfig
    from transformers import FalconForCausalLM as HFFalconForCausalLM

    torch.manual_seed(seed)
    config = HFFalconConfig(**TINY_CONFIG, dtype="bfloat16")
    model = HFFalconForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".ln_" in name and name.endswith("weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif ".ln_" in name and name.endswith("bias"):
                param.copy_(0.1 * torch.randn_like(param))
    model.to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    return path


def hf_tiny_logits(path: str, token_ids: list[int], dtype: torch.dtype):
    """Return the HF logits [T, V] of ``token_ids`` in one causal pass."""
    model = reference_loader(path, dtype)
    with torch.no_grad():
        out = model(torch.tensor([token_ids]), use_cache=False)
    return out.logits[0].float()


def sequence_slots(positions: torch.Tensor) -> torch.Tensor:
    """Return the KV cache slot of each position of the test sequence."""
    blocks = 1 + positions // BLOCK_SIZE
    return blocks * BLOCK_SIZE + positions % BLOCK_SIZE


def attention_metadata(
    num_layers: int,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    decode: bool = False,
) -> dict:
    """Return the per-layer attention metadata of one step of the sequence."""
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": torch.arange(1, SEQ_BLOCKS + 1, dtype=torch.int32)[None],
        "cached_seq_len": None,
        "kv_segment_size": None,
    }
    if decode:
        meta["max_blocks_per_seq"] = SEQ_BLOCKS
    return {f"layers.{i}.self_attn": dict(meta) for i in range(num_layers)}


def expected_shard(name: str, tensors: dict, rank: int, tp: int) -> torch.Tensor:
    """Return the shard of parameter ``name`` on ``rank``, from the HF tensors.

    The shards come from the HF layout and the HF ``_split_heads``, not from the
    weight loaders of ``src/``.
    """
    from transformers import FalconConfig as HFFalconConfig
    from transformers.models.falcon.modeling_falcon import FalconAttention

    config = HFFalconConfig(**TINY_CONFIG)
    heads, kv = config.num_attention_heads, config.num_kv_heads
    head_dim = config.hidden_size // heads
    q_per_rank = heads // tp
    group = heads // kv

    def part(t, dim, size):
        return t.narrow(dim, rank * size, size)

    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        w = tensors["transformer.word_embeddings.weight"]
        return part(w, 0, w.shape[0] // tp)
    if name.startswith("model.norm."):
        return tensors[name.replace("model.norm.", "transformer.ln_f.")]
    layer = name.split(".")[2]
    prefix = f"transformer.h.{layer}."
    leaf = name.split(".", 3)[3]
    if leaf.startswith(("ln_attn.", "ln_mlp.")):
        return tensors[prefix + leaf]
    if leaf == "self_attn.qkv_proj_weight":
        w = tensors[prefix + "self_attention.query_key_value.weight"]
        with torch.device("meta"):
            hf_attn = FalconAttention(config, layer_idx=0)
        q, k, v = hf_attn._split_heads(w.transpose(0, 1).unsqueeze(0))
        q_heads = range(rank * q_per_rank, (rank + 1) * q_per_rank)
        kv_heads = sorted({h // group for h in q_heads})
        return torch.cat(
            [q[0, :, h] for h in q_heads]
            + [k[0, :, g * group] for g in kv_heads]
            + [v[0, :, g * group] for g in kv_heads],
            dim=-1,
        )
    if leaf == "self_attn.o_proj_weight":
        w = tensors[prefix + "self_attention.dense.weight"]
        return part(w, 1, q_per_rank * head_dim).T
    if leaf == "mlp.up_proj_weight":
        w = tensors[prefix + "mlp.dense_h_to_4h.weight"]
        return part(w, 0, w.shape[0] // tp).T
    if leaf == "mlp.down_proj_weight":
        w = tensors[prefix + "mlp.dense_4h_to_h.weight"]
        return part(w, 1, w.shape[1] // tp).T
    raise KeyError(name)


class TinyModelHarness(nn.Module):
    """Run the Falcon model of ``src/`` on one CPU rank with its own KV cache.

    ``forward("shards")`` compares every parameter of this rank with
    ``expected_shard`` and returns the count. ``forward("step", ...)`` runs one
    model step and returns the logits and the sum of the last cache block.
    """

    def __init__(self, model: nn.Module, checkpoint: str):
        super().__init__()
        self.model = model
        self.checkpoint = checkpoint
        self.caches = {}
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            shape = (
                NUM_BLOCKS,
                attn.num_key_value_heads_per_rank,
                BLOCK_SIZE,
                attn.head_dim,
            )
            self.caches[f"layers.{i}.self_attn"] = [
                torch.zeros(shape, dtype=attn.dtype),
                torch.zeros(shape, dtype=attn.dtype),
            ]
        model.bind_kv_cache(self.caches)

    def _check_shards(self) -> torch.Tensor:
        from safetensors.torch import load_file

        tensors = {}
        for f in sorted(pathlib.Path(self.checkpoint).glob("*.safetensors")):
            tensors.update(load_file(str(f)))
        rank, tp = self.model.rank, self.model.world_size
        mismatched = []
        names = sorted(n for n, _ in self.model.named_parameters())
        for name, param in self.model.named_parameters():
            expected = expected_shard(name, tensors, rank, tp)
            if param.shape != expected.shape or not torch.equal(param, expected):
                mismatched.append(name)
        assert not mismatched, f"rank {rank}: shards differ: {mismatched[:6]}"
        return torch.tensor([len(names)])

    def forward(self, mode: str, *args):
        if mode == "shards":
            return self._check_shards()
        input_ids, positions, attn_metadata, sampling_positions = args
        logits = self.model(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
        )
        last_block = sum(
            cache[-1].float().abs().sum() for kv in self.caches.values() for cache in kv
        )
        return logits.float(), last_block.reshape(1)


def tiny_model_load(checkpoint: str, device: str) -> nn.Module:
    """Build the factory's model on meta and load it with ``load_weights``.

    This is the order of the vLLM Neuron model runner: construct on the meta
    device, then ``load_weights`` assigns the shards of this rank.
    """
    factory = _local_src.load().FalconForCausalLM
    config = hf_config(checkpoint)
    with torch.device("meta"):
        model = factory.from_configs(config, None)
    model.load_weights(checkpoint, torch.device(device), None)
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"load_weights left parameters on meta: {on_meta[:4]}"
    return TinyModelHarness(model.eval(), checkpoint)


class MappingCheckHarness(nn.Module):
    """Check the checkpoint mappings of the Falcon-40B model of ``src/``.

    The model is built on the meta device. Every parameter must have a mapping,
    every mapping must read an HF tensor name, and every HF tensor name except
    the tied ``lm_head.weight`` must be read. ``forward`` returns the parameter
    count.
    """

    def __init__(self, model: nn.Module, hf_names: set[str]):
        super().__init__()
        names = sorted(n for n, _ in model.named_parameters())
        mappings = model.checkpoint_mappings()
        assert sorted(mappings) == names, (
            f"parameters without a mapping: {sorted(set(names) - set(mappings))[:6]}, "
            f"mappings without a parameter: {sorted(set(mappings) - set(names))[:6]}"
        )
        sources = set(mappings.values())
        missing = sorted(sources - hf_names)
        assert not missing, f"mapped names that HF does not have: {missing[:6]}"
        assert mappings["lm_head.weight"] == "transformer.word_embeddings.weight"
        unread = sorted(hf_names - sources)
        assert unread == ["lm_head.weight"], (
            f"HF names that no mapping reads: {unread[:6]}"
        )
        self.count = len(names)

    def forward(self):
        return torch.tensor([self.count])


def pinned_model_mapping_check(device: str) -> nn.Module:
    """Build the Falcon-40B model of ``src/`` and the HF model on meta, and check."""
    from transformers import FalconForCausalLM as HFFalconForCausalLM

    factory = _local_src.load().FalconForCausalLM
    with torch.device("meta"):
        model = factory.from_configs(hf_config(), None)
        hf_names = set(HFFalconForCausalLM(hf_config()).state_dict())
    return MappingCheckHarness(model, hf_names)
