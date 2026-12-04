# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings and loaders of the Cohere Compass text decoder. CPU only.

These tests check:

1. ``test_mappings_cover_checkpoint``: against the safetensors header of the
   pinned revision, every model parameter maps to checkpoint tensors that
   exist with the expected shapes, each text tensor is used once (the
   embedding twice, because the LM head is tied to it), and the tensors that
   no parameter uses are exactly the vision tower (``model.visual.*``).
2. ``test_tp8_loaders_give_rank_slices``: at TP 8, the loaders of the fused
   QKV, the O projection, the MLP and the tied LM head give each rank its part
   of each tensor (mock tensors, no checkpoint).
3. ``test_load_weights_tiny_checkpoint``: ``load_weights`` reads a tiny
   random-weight HF ``CohereCompassForConditionalGeneration`` checkpoint (with
   its vision tower and no ``lm_head`` tensor) and gives the HF tensors, in
   BF16, with the LM head equal to the embedding.

Test 1 reads only the safetensors header of the pinned revision (from
``COHERE_COMPASS_CHECKPOINT_PATH``, or from the Hub by HTTP range request), no
weights.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/cohere_compass/test/unit/test_weight_mapping.py -v
"""

import collections
import copy
import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_cohere_compass_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("cohere_compass_test_utils")
model_module = _local_src.load("model")
CohereCompassTextConfig = _local_src.load("config").CohereCompassTextConfig

HIDDEN = 2048
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 6144
VOCAB = 262144
EMBED_KEY = "model.language_model.embed_tokens.weight"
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
    return CohereCompassTextConfig.from_configs(
        {"tie_word_embeddings": True, "text_config": text}, NeuronConfig()
    )


def _expected_shape(key: str) -> list[int]:
    name = key.rsplit(".layers.", 1)[-1].split(".", 1)[-1]
    return {
        "self_attn.q_proj.weight": [NUM_Q_HEADS * HEAD_DIM, HIDDEN],
        "self_attn.k_proj.weight": [NUM_KV_HEADS * HEAD_DIM, HIDDEN],
        "self_attn.v_proj.weight": [NUM_KV_HEADS * HEAD_DIM, HIDDEN],
        "self_attn.o_proj.weight": [HIDDEN, NUM_Q_HEADS * HEAD_DIM],
        "mlp.gate_proj.weight": [INTERMEDIATE, HIDDEN],
        "mlp.up_proj.weight": [INTERMEDIATE, HIDDEN],
        "mlp.down_proj.weight": [HIDDEN, INTERMEDIATE],
        "input_layernorm.weight": [HIDDEN],
        "language_model.embed_tokens.weight": [VOCAB, HIDDEN],
        "language_model.norm.weight": [HIDDEN],
    }[name if ".layers." in key else key.split(".", 1)[1]]


def test_mappings_cover_checkpoint(monkeypatch):
    """Every parameter maps to real tensors; only the vision tower stays unused."""
    shapes = utils.checkpoint_tensor_shapes()
    checkpoint = set(shapes)
    assert len(checkpoint) == utils.NUM_CHECKPOINT_TENSORS
    text_keys = {k for k in checkpoint if k.startswith("model.language_model.")}
    assert len(text_keys) == utils.NUM_TEXT_TENSORS
    expected_text = {EMBED_KEY, "model.language_model.norm.weight"} | {
        f"model.language_model.layers.{i}.{name}"
        for i in range(28)
        for name in utils.TEXT_LAYER_TENSORS
    }
    assert text_keys == expected_text
    assert "lm_head.weight" not in checkpoint

    _patch_tp(monkeypatch, 1)
    with torch.device("meta"):
        model = model_module.CohereCompassTextForCausalLM(_pinned_text_config())
    mappings = model_module.build_text_weight_mappings(28, True)
    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params

    used: list[str] = []
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    counts = collections.Counter(used)
    # The tied LM head reads the embedding; every other tensor is read once.
    assert counts.pop(EMBED_KEY) == 2
    assert set(counts.values()) == {1}
    assert set(used) == text_keys
    for key in text_keys:
        assert shapes[key] == _expected_shape(key), key
    unused = checkpoint - set(used)
    assert all(k.startswith("model.visual.") for k in unused)
    assert len(unused) == utils.NUM_CHECKPOINT_TENSORS - utils.NUM_TEXT_TENSORS
    # An untied config reads a separate lm_head tensor.
    untied = model_module.build_text_weight_mappings(1, False)
    assert untied["lm_head.weight"] == "lm_head.weight"


def test_tp8_loaders_give_rank_slices(monkeypatch):
    """At TP 8, each loader gives the rank's rows of each tensor."""
    cfg = _pinned_text_config()
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(NUM_Q_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    k = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    v = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    o = torch.randn(MOCK_HIDDEN, NUM_Q_HEADS * HEAD_DIM, generator=gen)
    gate = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    up = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    down = torch.randn(MOCK_HIDDEN, INTERMEDIATE, generator=gen)
    embed = torch.randn(VOCAB, MOCK_HIDDEN, generator=gen)

    # 2 Q heads and 1 KV head per rank.
    q_rows, kv_rows, inter = 2 * HEAD_DIM, HEAD_DIM, INTERMEDIATE // 8
    for rank in range(8):
        monkeypatch.setattr(
            model_module, "get_tp_group", lambda rank=rank: FakeTPGroup(8, rank)
        )
        with torch.device("meta"):
            attn = model_module.CohereCompassAttention(cfg, layer_idx=0)
            mlp = model_module.CohereCompassMLP(cfg)
            head = model_module.CohereCompassTextForCausalLM(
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
            torch.testing.assert_close(shard, weight[rows].T, rtol=0, atol=0)
        shard = get_weight_loader(mlp.down_proj_weight).load([_Slice(down)], rank)
        torch.testing.assert_close(shard, down[:, rows].T, rtol=0, atol=0)

        # The tied LM head reads the embedding tensor [vocab, hidden].
        vocab_rows = slice(rank * (VOCAB // 8), (rank + 1) * (VOCAB // 8))
        shard = get_weight_loader(head.lm_head.weight).load([_Slice(embed)], rank)
        torch.testing.assert_close(shard, embed[vocab_rows].T, rtol=0, atol=0)


@pytest.fixture
def single_process_group(tmp_path):
    """Give the pipelined checkpoint loader a one-rank gloo process group.

    The group meets through a file store in ``tmp_path``, not a TCP store.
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
    """load_weights gives the HF tensors, ties the LM head, skips the vision tower."""
    from safetensors import safe_open
    from transformers import CohereCompassConfig

    tiny = _local_src.helper("cohere_compass_tiny")
    model_dir = tiny.write_tiny_checkpoint(str(tmp_path / "checkpoint"), seed=0)
    hf_config = CohereCompassConfig(**tiny.tiny_config_dict())
    with safe_open(f"{model_dir}/model.safetensors", "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    assert any(k.startswith("model.visual.") for k in state)
    assert "lm_head.weight" not in state

    _patch_tp(monkeypatch, 1)
    model = model_module.CohereCompassTextForCausalLM.from_configs(
        hf_config, NeuronConfig()
    )
    model.load_weights(model_dir, torch.device("cpu"))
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
        for p in ("gate", "up", "down"):
            torch.testing.assert_close(
                params[f"{ours}.mlp.{p}_proj_weight"],
                state[f"{theirs}.mlp.{p}_proj.weight"].T,
            )
        torch.testing.assert_close(
            params[f"{ours}.input_layernorm.weight"],
            state[f"{theirs}.input_layernorm.weight"],
        )
    embed = state[f"{prefix}.embed_tokens.weight"]
    torch.testing.assert_close(params["language_model.embed_tokens.weight"], embed)
    torch.testing.assert_close(
        params["language_model.norm.weight"], state[f"{prefix}.norm.weight"]
    )
    torch.testing.assert_close(params["lm_head.weight"], embed.T)
    assert all(p.dtype == torch.bfloat16 for p in params.values())
