# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings and loaders of the EXAONE 4.5 text decoder. CPU only.

These tests check:

1. ``test_mappings_cover_checkpoint``: against ``model.safetensors.index.json``
   of the pinned revision, every model parameter maps to checkpoint tensors
   that exist, each text tensor is used once, and the tensors that no
   parameter uses are exactly the vision tower (``model.visual.*``) and the
   multi-token-prediction head (``mtp.*``).
2. ``test_tp8_loaders_give_rank_slices``: at TP 8, the loaders of the fused
   QKV, the O projection, the MLP and the LM head give each rank its part of
   each tensor (mock tensors, no checkpoint).
3. ``test_tp4_mlp_chunks``: at TP 4, the MLP shard of a rank is two
   3424-column chunks in order.
4. ``test_load_weights_tiny_checkpoint``: ``load_weights`` reads a tiny
   random-weight HF ``Exaone4_5_ForConditionalGeneration`` checkpoint (with
   its vision tower) and gives the HF tensors, in BF16.

Test 1 downloads ``model.safetensors.index.json`` of the pinned revision
(unless ``EXAONE4_5_CHECKPOINT_PATH`` is set), but no weights.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/exaone4_5/test/unit/test_weight_mapping.py -v
"""

import copy
import importlib.util
import json
import pathlib
import sys

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_exaone4_5_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("exaone4_5_test_utils")
model_module = _local_src.load("model")
Exaone4_5TextConfig = _local_src.load("config").Exaone4_5TextConfig

NUM_Q_HEADS = 40
NUM_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 27392
VOCAB = 153600
# Mock tensors use a small hidden size; the loaders shard the other dimension.
MOCK_HIDDEN = 16


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


class _Slice:
    """Checkpoint slice stub with the safetensors slice interface."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, key):
        return self.tensor[key]

    def get_shape(self):
        return list(self.tensor.shape)


def _patch_tp(monkeypatch, world_size: int) -> None:
    monkeypatch.setattr(model_module, "get_tp_group", lambda: FakeTPGroup(world_size))


def _pinned_text_config(**overrides):
    text = {**copy.deepcopy(utils.PINNED_TEXT_CONFIG), **overrides}
    return Exaone4_5TextConfig.from_configs(
        {"tie_word_embeddings": False, "text_config": text}, NeuronConfig()
    )


def test_mappings_cover_checkpoint(monkeypatch):
    """Every parameter maps to real tensors; only vision and MTP stay unused."""
    with open(utils.pinned_file("model.safetensors.index.json")) as f:
        checkpoint = set(json.load(f)["weight_map"])
    assert len(checkpoint) == utils.NUM_CHECKPOINT_KEYS
    assert checkpoint == utils.checkpoint_keys()

    _patch_tp(monkeypatch, 1)
    with torch.device("meta"):
        model = model_module.Exaone4_5TextForCausalLM(_pinned_text_config())
    mappings = model_module.build_text_weight_mappings(64, False)
    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params

    used: list[str] = []
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    assert len(used) == len(set(used)), "a checkpoint tensor is mapped twice"
    assert set(used) <= checkpoint
    unused = checkpoint - set(used)
    assert all(k.startswith(("model.visual.", "mtp.")) for k in unused)
    assert len(unused) == 28 * 12 + 6 + 11 + 4
    # A tied config maps the LM head to the embedding.
    tied = model_module.build_text_weight_mappings(1, True)
    assert tied["lm_head.weight"] == "model.language_model.embed_tokens.weight"


def test_tp8_loaders_give_rank_slices(monkeypatch):
    """At TP 8, each loader gives the rank's rows of each tensor."""
    cfg = _pinned_text_config()
    # The MLP loaders split the hidden dimension of the shard into chunks, so
    # the MLP is built for the hidden size of the mock tensors.
    mlp_cfg = _pinned_text_config(hidden_size=MOCK_HIDDEN)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(NUM_Q_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    k = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    v = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    o = torch.randn(MOCK_HIDDEN, NUM_Q_HEADS * HEAD_DIM, generator=gen)
    gate = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    up = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    down = torch.randn(MOCK_HIDDEN, INTERMEDIATE, generator=gen)
    lm_head = torch.randn(VOCAB, MOCK_HIDDEN, generator=gen)

    q_rows, kv_rows, inter = 5 * HEAD_DIM, HEAD_DIM, INTERMEDIATE // 8
    for rank in range(8):
        monkeypatch.setattr(
            model_module, "get_tp_group", lambda rank=rank: FakeTPGroup(8, rank)
        )
        with torch.device("meta"):
            attn = model_module.Exaone4_5TextAttention(cfg, layer_idx=0)
            mlp = model_module.Exaone4_5TextMLP(mlp_cfg)
            head = model_module.Exaone4_5TextForCausalLM(
                _pinned_text_config(num_hidden_layers=1, layer_types=None)
            )

        qkv = get_weight_loader(attn.qkv_proj_weight).load(
            [_Slice(q), _Slice(k), _Slice(v)], rank
        )
        expected = torch.cat(
            [
                q[rank * q_rows : (rank + 1) * q_rows],
                k[rank * kv_rows : (rank + 1) * kv_rows],
                v[rank * kv_rows : (rank + 1) * kv_rows],
            ]
        ).T
        torch.testing.assert_close(qkv, expected, rtol=0, atol=0)

        o_shard = get_weight_loader(attn.o_proj_weight).load([_Slice(o)], rank)
        torch.testing.assert_close(
            o_shard, o[:, rank * q_rows : (rank + 1) * q_rows].T, rtol=0, atol=0
        )

        rows = slice(rank * inter, (rank + 1) * inter)
        for weight, param in ((gate, mlp.gate_proj_weight), (up, mlp.up_proj_weight)):
            shard = get_weight_loader(param).load([_Slice(weight)], rank)
            assert tuple(shard.shape) == (1, MOCK_HIDDEN, inter)
            torch.testing.assert_close(shard[0], weight[rows].T, rtol=0, atol=0)
        shard = get_weight_loader(mlp.down_proj_weight).load([_Slice(down)], rank)
        assert tuple(shard.shape) == (1, inter, MOCK_HIDDEN)
        torch.testing.assert_close(shard[0], down[:, rows].T, rtol=0, atol=0)

        vocab_rows = slice(rank * (VOCAB // 8), (rank + 1) * (VOCAB // 8))
        shard = get_weight_loader(head.lm_head.weight).load([_Slice(lm_head)], rank)
        torch.testing.assert_close(shard, lm_head[vocab_rows].T, rtol=0, atol=0)


def test_tp4_mlp_chunks(monkeypatch):
    """At TP 4, the 6848-column shard is two 3424-column chunks in order."""
    cfg = _pinned_text_config(hidden_size=MOCK_HIDDEN)
    gen = torch.Generator().manual_seed(1)
    gate = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    down = torch.randn(MOCK_HIDDEN, INTERMEDIATE, generator=gen)
    rank, inter = 1, INTERMEDIATE // 4
    monkeypatch.setattr(model_module, "get_tp_group", lambda: FakeTPGroup(4, rank))
    with torch.device("meta"):
        mlp = model_module.Exaone4_5TextMLP(cfg)
    assert (mlp.num_chunks, mlp.chunk_size) == (2, 3424)
    shard = get_weight_loader(mlp.gate_proj_weight).load([_Slice(gate)], rank)
    down_shard = get_weight_loader(mlp.down_proj_weight).load([_Slice(down)], rank)
    for c in range(2):
        rows = slice(rank * inter + c * 3424, rank * inter + (c + 1) * 3424)
        torch.testing.assert_close(shard[c], gate[rows].T, rtol=0, atol=0)
        torch.testing.assert_close(down_shard[c], down[:, rows].T, rtol=0, atol=0)


@pytest.fixture
def single_process_group(tmp_path):
    """Give the pipelined checkpoint loader a one-rank gloo process group.

    The group uses a file store in ``tmp_path``, so it opens no network port.
    """
    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'pg_store'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("single_process_group")
def test_load_weights_tiny_checkpoint(monkeypatch, tmp_path):
    """load_weights gives the HF tensors and skips the vision tower."""
    from transformers import Exaone4_5_Config, Exaone4_5_ForConditionalGeneration

    tiny = _local_src.helper("exaone4_5_tiny")
    hf_config = Exaone4_5_Config(**tiny.tiny_config_dict())
    torch.manual_seed(0)
    hf = Exaone4_5_ForConditionalGeneration(hf_config).to(torch.bfloat16)
    model_dir = tmp_path / "checkpoint"
    hf.save_pretrained(model_dir)
    state = hf.state_dict()
    assert any(k.startswith("model.visual.") for k in state)

    _patch_tp(monkeypatch, 1)
    model = model_module.Exaone4_5TextForCausalLM.from_configs(
        hf_config, NeuronConfig()
    )
    model.load_weights(str(model_dir), torch.device("cpu"))
    params = dict(model.named_parameters())
    prefix = "model.language_model"
    for i in range(hf_config.text_config.num_hidden_layers):
        ours = f"language_model.layers.{i}"
        theirs = f"{prefix}.layers.{i}"
        qkv = torch.cat([state[f"{theirs}.self_attn.{p}_proj.weight"] for p in "qkv"]).T
        torch.testing.assert_close(params[f"{ours}.self_attn.qkv_proj_weight"], qkv)
        torch.testing.assert_close(
            params[f"{ours}.self_attn.o_proj_weight"],
            state[f"{theirs}.self_attn.o_proj.weight"].T,
        )
        for p in ("gate", "up"):
            torch.testing.assert_close(
                params[f"{ours}.mlp.{p}_proj_weight"][0],
                state[f"{theirs}.mlp.{p}_proj.weight"].T,
            )
        torch.testing.assert_close(
            params[f"{ours}.mlp.down_proj_weight"][0],
            state[f"{theirs}.mlp.down_proj.weight"].T,
        )
        for ours_name, hf_name in (
            ("self_attn.q_layernorm.weight", "self_attn.q_norm.weight"),
            ("self_attn.k_layernorm.weight", "self_attn.k_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_layernorm.weight"),
            ("post_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"),
        ):
            torch.testing.assert_close(
                params[f"{ours}.{ours_name}"], state[f"{theirs}.{hf_name}"]
            )
    torch.testing.assert_close(
        params["language_model.embed_tokens.weight"],
        state[f"{prefix}.embed_tokens.weight"],
    )
    torch.testing.assert_close(
        params["language_model.norm.weight"], state[f"{prefix}.norm.weight"]
    )
    torch.testing.assert_close(params["lm_head.weight"], state["lm_head.weight"].T)
    assert all(p.dtype == torch.bfloat16 for p in params.values())
