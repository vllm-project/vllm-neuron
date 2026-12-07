# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings against the pinned checkpoint, at TP 64 and EP 16. CPU only.

The test reads the name, shape and dtype of every tensor of the pinned
checkpoint from the safetensors headers: from the local snapshot of
``STEP3_CHECKPOINT_DIR`` when it holds the shard files, and from the Hub
otherwise (the headers only, not the weights). It builds the model on the
meta device for three ranks of the tested layout (TP 64, EP 16) and checks:

- every text tensor loads into exactly one parameter, with the shard shape of
  that parameter, and only the vision tensors stay unmapped;
- the per-rank layout: 1 Q head, 3 local experts with 1280 intermediate
  columns, 288 columns of the dense MLP, 80 of the shared expert, and 2013
  vocabulary rows of the embedding and the LM head (128,832 padded rows);
- the BF16 bytes of the parameters of one rank.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/step3/test/unit -v
"""

import importlib.util
import json
import os
import pathlib
import struct
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_step3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("step3_reference")

TP = 64
EP = 16
EP_TP = TP // EP


def _local_header(path: str) -> dict:
    """Read the JSON header of a safetensors file. Reads no tensor data."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


@pytest.fixture(scope="module")
def tensor_metadata():
    """Return ``{name: (shape, dtype)}`` of every tensor of the checkpoint."""
    with open(_reference.checkpoint_file("model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    local = os.environ.get(_reference.CHECKPOINT_ENV)
    files = sorted(set(weight_map.values()))
    tensors = {}
    if local and all(os.path.exists(os.path.join(local, n)) for n in files):
        for name in files:
            for key, info in _local_header(os.path.join(local, name)).items():
                tensors[key] = (tuple(info["shape"]), info["dtype"])
    else:
        from huggingface_hub import get_safetensors_metadata

        metadata = get_safetensors_metadata(
            _reference.MODEL_ID, revision=_reference.REVISION
        )
        for file_metadata in metadata.files_metadata.values():
            for key, info in file_metadata.tensors.items():
                tensors[key] = (tuple(info.shape), info.dtype)
    assert set(tensors) == set(weight_map)
    return tensors


@pytest.mark.parametrize("rank", [0, 37, TP - 1])
def test_checkpoint_mapping_at_tested_layout(monkeypatch, tensor_metadata, rank):
    """Every text tensor loads into exactly one parameter with its shard shape."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    model_module = _local_src.load("model")
    config_cls = _local_src.load("config").Step3Config

    text_keys = {k for k in tensor_metadata if _reference.is_text_key(k)}
    vision_keys = set(tensor_metadata) - text_keys
    assert vision_keys, "The checkpoint has vision tensors; the loader skips them."
    assert all(k.startswith(_reference.VISION_PREFIXES) for k in vision_keys)
    # Every text tensor is BF16, the dtype that the model serves.
    assert {tensor_metadata[k][1] for k in text_keys} == {"BF16"}

    _reference.patch_world(monkeypatch, model_module, TP, rank)
    _reference.patch_ep(monkeypatch, EP, rank // EP_TP, EP_TP, rank % EP_TP)
    config = config_cls.from_configs(_reference.real_config())
    with torch.device("meta"):
        model = model_module.Step3ForCausalLM(config)
    mappings = model.checkpoint_mappings()

    used = []
    param_bytes = 0
    for name, param in model.named_parameters():
        key = mappings.get(name, name)
        assert key in tensor_metadata, f"Parameter {name} maps to missing key {key}"
        used.append(key)
        shape, _ = tensor_metadata[key]
        source = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        loaded = get_weight_loader(param).load([_reference.FakeSlice(source)], rank)
        assert tuple(loaded.shape) == tuple(param.shape), (
            name,
            tuple(loaded.shape),
            tuple(param.shape),
        )
        assert param.dtype == torch.bfloat16
        param_bytes += param.numel() * param.element_size()
    assert len(used) == len(set(used)), "A checkpoint key loads twice."
    assert set(used) == text_keys

    # Per-rank layout of TP 64 with EP 16.
    attn = model.model.layers[0].self_attn
    assert attn.num_heads_per_rank == 1
    assert attn.num_key_value_heads_per_rank == 1
    assert model.model.layers[0].mlp.intermediate_size_per_rank == 288
    moe_layer = model.model.layers[4]
    assert moe_layer.moe.ep_rank == rank // EP_TP
    assert moe_layer.moe.num_local_experts == 3
    assert moe_layer.moe.intermediate_per_rank == 1280
    assert moe_layer.share_expert.intermediate_size_per_rank == 80
    assert tuple(model.lm_head.weight.shape) == (2013, 7168)
    assert tuple(model.model.embed_tokens.weight.shape) == (2013, 7168)
    assert model.padded_vocab_size == 128832

    # The BF16 parameters of one rank: 12,127,856,640 bytes (11.29 GiB), of
    # the 24 GiB of HBM that a rank has at LNC 2.
    assert param_bytes == 12_127_856_640

    spec = model.get_kv_spec()
    assert len(spec.layers) == 61
    assert {(s.num_kv_heads, s.head_size) for s in spec.layers} == {(1, 256)}


def test_lm_head_pad_columns_are_masked():
    """At TP 64 the last rank holds 1996 real vocabulary columns and 17 pad columns."""
    from types import SimpleNamespace

    model_module = _local_src.load("model")
    head = SimpleNamespace(
        padded_vocab_size=128832,
        vocab_size=128815,
        vocab_size_per_rank=2013,
        rank=0,
        tp_group=None,
    )
    logits = torch.zeros(2, 2013)
    last = model_module.Step3ForCausalLM._mask_pad_columns(
        head, logits, torch.tensor([TP - 1], dtype=torch.int32)
    )
    real_cols = 128815 - (TP - 1) * 2013
    assert real_cols == 1996
    assert torch.all(last[:, :real_cols] == 0)
    assert torch.all(last[:, real_cols:] == torch.finfo(torch.float32).min)
    first = model_module.Step3ForCausalLM._mask_pad_columns(
        head, logits, torch.tensor([0], dtype=torch.int32)
    )
    assert torch.all(first == 0)
