# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the TP 64 layout of the integration test on the pinned checkpoint.

The tests read only the pinned ``config.json`` and weight index (about
7 MB, from the Hugging Face Hub or ``MIMO_V2_5_CHECKPOINT_DIR``). They check:

1. Every text tensor of the checkpoint loads on some rank of TP 64, every
   key that a rank maps is in the checkpoint, and the vision, audio and
   multi-token-prediction tensors are not read.
2. The fused qkv layout of the checkpoint: 4 row chunks, each with its own
   FP8 scale grid (13,568 rows and 108 scale rows for a full-attention layer,
   14,848 rows and 116 scale rows for a sliding-window layer).
3. The reference loader of the tests maps every parameter of the reference
   model to a checkpoint tensor.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mimo_v2_5_pro/test/unit/test_checkpoint_layout.py -v
"""

import importlib.util
import pathlib
import sys
from dataclasses import dataclass

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_mimo_v2_5_pro_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("mimo_v2_test_utils")
L = _local_src.load("layers")
M = _local_src.load("mappings")
W = _local_src.load("weights")

# The layout of the integration test: one trn2.48xlarge, TP 64.
WORLD_SIZE = 64

# The keys that the model reads by their own name (no loader mapping).
GLOBAL_KEYS = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
NORM_KEYS = ("input_layernorm.weight", "post_attention_layernorm.weight")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")


@dataclass
class TPLayout:
    world_size: int
    rank: int = 0


@pytest.fixture(scope="module")
def code_dir():
    return utils.remote_code_dir()


@pytest.fixture(scope="module")
def checkpoint(code_dir):
    weight_map, metadata = utils.read_index(code_dir)
    config = _local_src.load().MiMoV2Config.from_configs(
        utils.transformers_config(code_dir)
    )
    return config, set(weight_map), metadata


def _rank_keys(config, names: set[str], rank: int, chunks: int) -> set[str]:
    """Return the checkpoint keys that the loaders of one rank map."""
    keys = set(GLOBAL_KEYS)
    layout = TPLayout(WORLD_SIZE, rank)
    with torch.device("meta"):
        for i in range(config.num_hidden_layers):
            attn = L.MiMoV2Attention(config, i, tp_group=layout)
            parts = [M.attention_mappings(attn, i, names, chunks)]
            if config.is_moe_layer(i):
                moe = L.MiMoV2MoE(config, tp_group=layout)
                parts.append(M.moe_mappings(moe, i, names, rank))
            else:
                mlp = L.MiMoV2DenseMLP(config, tp_group=layout)
                parts.append(M.dense_mappings(mlp, i, names))
            for part in parts:
                for value in part.values():
                    keys.update([value] if isinstance(value, str) else value)
            keys.update(f"model.layers.{i}.{n}" for n in NORM_KEYS)
    return keys


def test_tp64_loads_every_text_tensor(checkpoint):
    config, names, metadata = checkpoint
    chunks = int(metadata["tp_size"])
    assert chunks == 4
    union: set[str] = set()
    for rank in range(WORLD_SIZE):
        keys = _rank_keys(config, names, rank, chunks)
        missing = keys - names
        assert not missing, f"rank {rank} maps absent keys: {sorted(missing)[:5]}"
        union |= keys
    text = {k for k in names if k in GLOBAL_KEYS or k.startswith("model.layers.")}
    assert union == text, sorted(text - union)[:5]
    others = names - text
    prefixes = {
        ".".join(k.split(".")[:2]) if k.startswith("model.") else k.split(".")[0]
        for k in others
    }
    assert prefixes == {"visual", "audio_encoder", "speech_embeddings", "model.mtp"}


@pytest.mark.parametrize("layer, rows, scale_rows", [(0, 13568, 108), (1, 14848, 116)])
def test_fused_qkv_layout_of_checkpoint(checkpoint, layer, rows, scale_rows):
    config, _, metadata = checkpoint
    chunks = int(metadata["tp_size"])
    is_swa = config.is_swa_layer(layer)
    heads = config.swa_num_attention_heads if is_swa else config.num_attention_heads
    kv = config.swa_num_key_value_heads if is_swa else config.num_key_value_heads
    layout = W.QKVLayout(heads, kv, config.head_dim, config.v_head_dim, chunks)
    layout.check(rows)
    assert layout.chunk_rows * chunks == rows
    for chunk in range(chunks):
        assert layout.scale_origin(chunk, scale_rows) == (
            chunk * layout.chunk_rows,
            chunk * (scale_rows // chunks),
        )
    with pytest.raises(ValueError, match="scale has"):
        layout.scale_origin(0, scale_rows + 1)
    # Rank 63 owns query head 63 and the last KV head, all in the last chunk.
    ranges = W.qkv_rows(63, WORLD_SIZE, layout)
    assert {chunk for chunk, _, _ in ranges} == {chunks - 1}
    total = sum(end - start for _, start, end in ranges)
    assert total == 2 * config.head_dim + config.v_head_dim


def test_reference_maps_every_parameter(checkpoint, code_dir):
    """Each reference parameter has a checkpoint tensor (no weight is read)."""
    config, names, _ = checkpoint
    hf = utils.transformers_config(code_dir)
    model = utils.MiMoV2TextReference(hf, code_dir)
    expert_free = [n for n, _ in model.named_parameters() if ".experts." not in n]
    for name in expert_free:
        key = name if name.startswith("lm_head.") else f"model.{name}"
        assert key in names, key
    for i in range(config.num_hidden_layers):
        if config.is_moe_layer(i):
            for e in range(config.n_routed_experts):
                for p in ("gate", "up", "down"):
                    pre = f"model.layers.{i}.mlp.experts.{e}.{p}_proj"
                    assert (
                        f"{pre}.weight" in names and f"{pre}.weight_scale_inv" in names
                    )
