# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight loaders and checkpoint mappings of the NVLM-D contrib model. CPU only.

These tests check:

1. The fused Q, K and V bias loader gives each rank the bias rows of the
   weight columns that ``fused_qkv_weight_loader`` gives it, at TP 64 (each
   of the 8 KV heads on 8 ranks) and at TP 4 (2 KV heads on each rank).
2. The vision QKV loader gives each encoder TP rank its heads of Q, K and V,
   with the zero heads of the checkpoint on the last rank, at encoder TP 8.
3. The text mappings name every tensor of the transformers
   ``Qwen2ForCausalLM`` under ``language_model.``, and the text and vision
   mappings together name every tensor of the tiny checkpoint, which has the
   key names of the real one.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nvlm_d/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_nvlm_d_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("nvlm_d_reference")


class _Slice:
    """The slicing interface of a safetensors slice, over a tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        return self.tensor[index]

    def get_shape(self):
        return list(self.tensor.shape)


@pytest.mark.parametrize(
    "num_heads, num_kv_heads, tp",
    [(64, 8, 64), (64, 8, 32), (8, 8, 4)],
)
def test_qkv_bias_follows_weight_layout(num_heads, num_kv_heads, tp):
    """Each rank gets the bias rows of its fused Q, K and V weight columns."""
    from vllm_neuron.utils.weight_loader import fused_qkv_weight_loader

    text_model = _local_src.load("text_model")
    loaders = _local_src.load("weight_loaders")
    head_dim, hidden = 4, 8
    q_heads, kv_heads, replicas = text_model.attention_head_split(
        num_heads, num_kv_heads, tp
    )
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim

    gen = torch.Generator().manual_seed(0)
    weights = [
        torch.randn(n * head_dim, hidden, generator=gen)
        for n in (num_heads, num_kv_heads, num_kv_heads)
    ]
    # Each bias row equals the first input column of its weight row, so the
    # bias of a rank must equal row 0 of the rank's fused weight.
    biases = [w[:, 0].clone() for w in weights]
    weight_loader = fused_qkv_weight_loader(
        q_size=q_size,
        kv_size=kv_size,
        shard_dim=1,
        num_shards=tp,
        is_storage_transposed=True,
        num_kv_replicas=replicas,
    )
    bias_loader = loaders.fused_qkv_bias_loader(
        q_size=q_size,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        num_kv_heads_per_rank=kv_heads,
        num_kv_replicas=replicas,
    )
    seen_q = []
    for rank in range(tp):
        w = weight_loader.load([_Slice(t) for t in weights], rank)
        b = bias_loader.load([_Slice(t) for t in biases], rank)
        assert w.shape == (hidden, q_size + 2 * kv_size)
        assert torch.equal(b, w[0]), f"rank {rank}"
        seen_q.append(b[:q_size])
    # The Q rows of all ranks are the Q bias in order.
    assert torch.equal(torch.cat(seen_q), biases[0])


def test_vision_qkv_loader_at_encoder_tp8():
    """Encoder TP 8 gives each rank 4 of the 32 padded heads of Q, K and V."""
    loaders = _local_src.load("weight_loaders")
    heads, head_dim, hidden, tp = 32, 2, 6, 8
    padded = heads * head_dim
    per_rank = padded // tp
    w = torch.arange(3 * padded * hidden, dtype=torch.float32).reshape(
        3 * padded, hidden
    )
    loader = loaders.vis_qkv_weight_loader(heads // tp, head_dim, padded)
    for rank in range(tp):
        out = loader.load([_Slice(w)], rank)
        assert out.shape == (hidden, 3 * per_rank)
        for block in range(3):
            start = block * padded + rank * per_rank
            expected = w[start : start + per_rank].T
            assert torch.equal(
                out[:, block * per_rank : (block + 1) * per_rank], expected
            )


def test_mappings_name_every_checkpoint_tensor():
    """The mappings cover the transformers Qwen2 names and the tiny checkpoint."""
    from transformers import Qwen2ForCausalLM

    text_model = _local_src.load("text_model")
    config_module = _local_src.load("config")
    vision_encoder = _local_src.load("vision_encoder")

    text_config = config_module.NVLMDTextConfig.from_hf_config(
        _reference.TINY_TEXT_CONFIG
    )
    with torch.device("meta"):
        hf_model = Qwen2ForCausalLM(
            _reference.qwen2_config(_reference.TINY_TEXT_CONFIG)
        )
    hf_names = {f"language_model.{name}" for name in hf_model.state_dict()}

    # Build the mappings without a model: the method reads only the layers.
    holder = type("Holder", (), {})()
    holder.model = type("Model", (), {})()
    holder.model.layers = [None] * text_config.num_hidden_layers
    mappings = text_model.NVLMDTextForCausalLM.checkpoint_mappings(holder)
    text_keys = set()
    for keys in mappings.values():
        text_keys.update(keys if isinstance(keys, list) else [keys])
    assert text_keys == hf_names

    vision_keys = set(
        vision_encoder.NVLMDVisionModel.build_weight_mappings(
            _reference.TINY_VISION_CONFIG["num_hidden_layers"]
        ).values()
    )
    assert text_keys | vision_keys == set(_reference.tiny_state())
    assert not text_keys & vision_keys
