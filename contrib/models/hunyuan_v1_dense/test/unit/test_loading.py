# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HunYuan Dense V1 checkpoint loading tests.

Load the real tencent/Hunyuan-7B-Instruct checkpoint into the full Neuron model
(all 32 layers) on each TP rank. Then check the result on every rank:
  - Every mapped parameter loads with the expected shape and dtype.
  - No parameter or buffer stays on the meta device.
  - All loaded values are finite.
  - The embedding shard and the tied lm_head shard equal their slices of the
    checkpoint's embedding (both hold ``ceil(128167 / TP)`` rows per rank).
  - The pad vocab rows (128167 does not divide by TP) are zero.
  - q_norm / k_norm hold query_layernorm / key_layernorm.
  - The fused QKV, O, and MLP shards are equal to the checkpoint slices of
    this rank for a representative first and last layer.

Every rank does the checks and returns a report. A failure on one rank fails
the test.

The full-load tests read the real checkpoint (about 15 GB) and skip unless
``HUNYUAN_7B_CHECKPOINT_PATH`` points at a local snapshot of the pinned
revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 HUNYUAN_7B_CHECKPOINT_PATH=/path/to/Hunyuan-7B-Instruct \
        pytest contrib/models/hunyuan_v1_dense/test/unit/test_loading.py -v
"""

import json
import os
from functools import partial

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.executor import MPExecutor

from _local_src import src_module
from hunyuan_test_utils import WORLD_SIZE, local_checkpoint_or_skip

CHECK_LAYERS = (0, 31)

pytestmark = pytest.mark.usefixtures("dist_cleanup")


def _read_tensor(checkpoint_path: str, key: str) -> torch.Tensor:
    """Read one tensor from the safetensors shards of the checkpoint."""
    from safetensors import safe_open

    index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            filename = json.load(f)["weight_map"][key]
    else:
        filename = "model.safetensors"
    with safe_open(os.path.join(checkpoint_path, filename), framework="pt") as f:
        return f.get_tensor(key)


class _Report(nn.Module):
    """Return the load report of this rank when the executor calls it.

    The executor sends only tensors back to the parent process. Thus the
    module encodes the report as JSON bytes in a uint8 tensor.
    """

    def __init__(self, report: dict):
        super().__init__()
        data = json.dumps(report).encode("utf-8")
        self.register_buffer(
            "encoded", torch.tensor(list(data), dtype=torch.uint8), persistent=False
        )

    def forward(self) -> torch.Tensor:
        return self.encoded


def _decode_report(encoded: torch.Tensor) -> dict:
    """Decode the report that ``_Report`` encodes."""
    return json.loads(bytes(encoded.to(torch.uint8).tolist()).decode("utf-8"))


def _check_rank(model, checkpoint_path: str, rank: int, ws: int) -> dict:
    """Return the report of this rank. An empty ``errors`` list means pass."""
    cfg = model.config
    errors = []

    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.is_meta:
            errors.append(f"{name} is on the meta device")
        elif t.is_floating_point() and not torch.isfinite(t).all():
            errors.append(f"{name} has non-finite values")

    for name, t in model.named_parameters():
        if t.dtype != torch.bfloat16:
            errors.append(f"{name} has dtype {t.dtype}, expected bfloat16")

    # The embedding and the tied LM head load the same checkpoint tensor. Each
    # has its own shard width: ceil(vocab / TP) rows for the embedding, and
    # padded_vocab_size / TP for the LM head (the same value).
    ref_embed = _read_tensor(checkpoint_path, "model.embed_tokens.weight")
    for name, weight, per_rank in (
        ("embed", model.model.embed_tokens.weight, -(-cfg.vocab_size // ws)),
        ("lm_head", model.lm_head.weight, model.vocab_size_per_rank),
    ):
        if tuple(weight.shape) != (per_rank, cfg.hidden_size):
            errors.append(f"{name} shape {tuple(weight.shape)}")
            continue
        start = rank * per_rank
        real_rows = max(0, min(per_rank, cfg.vocab_size - start))
        if real_rows < per_rank and weight[real_rows:].abs().sum() != 0:
            errors.append(f"{name} pad vocab rows are not zero")
        if not torch.equal(weight[:real_rows], ref_embed[start : start + real_rows]):
            errors.append(f"{name} shard is not equal to the checkpoint slice")
    del ref_embed

    for layer_id in CHECK_LAYERS:
        p = f"model.layers.{layer_id}"
        layer = model.model.layers[layer_id]
        attn = layer.self_attn
        mlp = layer.mlp

        for ours, key in (
            (attn.q_norm.weight, f"{p}.self_attn.query_layernorm.weight"),
            (attn.k_norm.weight, f"{p}.self_attn.key_layernorm.weight"),
            (layer.input_layernorm.weight, f"{p}.input_layernorm.weight"),
            (
                layer.post_attention_layernorm.weight,
                f"{p}.post_attention_layernorm.weight",
            ),
        ):
            if not torch.equal(ours, _read_tensor(checkpoint_path, key)):
                errors.append(f"{key} is not equal to the loaded parameter")

        hd = attn.head_dim
        nq = attn.num_attention_heads_per_rank
        nkv = attn.num_key_value_heads_per_rank
        kv_head = rank // attn.num_kv_replicas
        q_ref = _read_tensor(checkpoint_path, f"{p}.self_attn.q_proj.weight")
        k_ref = _read_tensor(checkpoint_path, f"{p}.self_attn.k_proj.weight")
        v_ref = _read_tensor(checkpoint_path, f"{p}.self_attn.v_proj.weight")
        q_rows = slice(rank * nq * hd, (rank + 1) * nq * hd)
        kv_rows = slice(kv_head * nkv * hd, (kv_head + 1) * nkv * hd)
        expected_qkv = torch.cat(
            [q_ref[q_rows].T, k_ref[kv_rows].T, v_ref[kv_rows].T], dim=1
        )
        if not torch.equal(attn.qkv_proj_weight, expected_qkv):
            errors.append(f"layer {layer_id} fused QKV shard is wrong")

        o_ref = _read_tensor(checkpoint_path, f"{p}.self_attn.o_proj.weight")
        if not torch.equal(attn.o_proj_weight, o_ref[:, q_rows].T):
            errors.append(f"layer {layer_id} o_proj shard is wrong")

        isz = mlp.intermediate_size_per_rank
        i_rows = slice(rank * isz, (rank + 1) * isz)
        for ours, key, transform in (
            (mlp.gate_proj_weight, f"{p}.mlp.gate_proj.weight", lambda w: w[i_rows].T),
            (mlp.up_proj_weight, f"{p}.mlp.up_proj.weight", lambda w: w[i_rows].T),
            (
                mlp.down_proj_weight,
                f"{p}.mlp.down_proj.weight",
                lambda w: w[:, i_rows].T,
            ),
        ):
            if not torch.equal(ours, transform(_read_tensor(checkpoint_path, key))):
                errors.append(f"{key} shard is wrong")

    return {"rank": rank, "world_size": ws, "errors": errors}


def _loading_model_load(hf_config, checkpoint_path: str, device: str):
    """Top-level picklable model load. Build the full model and load all weights."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    HunYuanDenseV1ForCausalLM = src_module("model").HunYuanDenseV1ForCausalLM

    rank = dist.get_rank()
    ws = dist.get_world_size()
    model = HunYuanDenseV1ForCausalLM.from_configs(hf_config, NeuronConfig())
    checkpoint = SafetensorsCheckpoint(checkpoint_path, None)
    shards = checkpoint.load_sharded(
        rank, ws, model, model.checkpoint_mappings(), device, strict=True
    )
    model.load_state_dict(shards.state_dict, strict=False, assign=True)
    return _Report(_check_rank(model, checkpoint_path, rank, ws))


def test_hunyuan_load_report_transport():
    """The executor returns only tensors. The report must survive the encoding."""
    report = {"rank": 7, "world_size": 8, "errors": ["layer 31 o_proj shard is wrong"]}
    encoded = _Report(report)()
    assert isinstance(encoded, torch.Tensor)
    assert encoded.dtype == torch.uint8
    assert _decode_report(torch.from_numpy(encoded.numpy())) == report


@pytest.mark.parametrize("world_size", [1, WORLD_SIZE])
def test_hunyuan_load_full_checkpoint(world_size: int):
    """Load all 32 layers on every rank and check the shards."""
    from transformers import AutoConfig

    checkpoint_path = local_checkpoint_or_skip()
    hf_config = AutoConfig.from_pretrained(checkpoint_path)
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            _loading_model_load,
            hf_config=hf_config,
            checkpoint_path=checkpoint_path,
            device="cpu",
        ),
        device="cpu",
    )
    executor.dispatch()
    reports = [_decode_report(out) for out in executor.collect(timeout=3600)]

    assert len(reports) == world_size
    assert sorted(r["rank"] for r in reports) == list(range(world_size))
    failures = {r["rank"]: r["errors"] for r in reports if r["errors"]}
    assert not failures, f"Load checks failed on these ranks: {failures}"
