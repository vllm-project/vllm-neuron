# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping and loading of the Aion Instruct model. CPU only.

1. ``test_mappings_cover_checkpoint``: the 310 tensors of the pinned
   checkpoint are the published layout, every model parameter maps to them,
   and each tensor is used once. The tied LM head maps to the embedding.
2. ``test_tp8_loaders_give_rank_slices``: at TP 8, the QKV, O, MLP and LM head
   loaders give each rank its rows of the checkpoint tensors (3 Q heads and
   1 KV head per rank).
3. ``test_vocab_padding``: at TP 8 the 200,029-token vocabulary pads to
   200,032, and the pad rows of the last rank are zero.
4. ``test_load_weights_tiny_checkpoint``: ``load_weights`` reads a tiny tied
   checkpoint and gives the checkpoint tensors in the model layout, with the
   LM head from the embedding.

Tests 1 and 3 read the safetensors header of the pinned revision (from
``AION_INSTRUCT_CHECKPOINT_PATH`` or with ranged requests to the Hub), but no
weights.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/aion_instruct/test/unit/test_weight_mapping.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.weight_loader import get_weight_loader


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_aion_instruct_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("aion_instruct_test_utils")
model_module = _local_src.load("model")
AionInstructConfig = _local_src.load("config").AionInstructConfig

NUM_Q_HEADS = 24
NUM_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 8192
VOCAB = 200029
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


def _patch_tp(monkeypatch, world_size: int, rank: int = 0) -> None:
    monkeypatch.setattr(
        model_module, "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )


def _pinned(**overrides) -> AionInstructConfig:
    config = {**utils.PINNED_CONFIG, **overrides}
    return AionInstructConfig.from_configs(config, NeuronConfig())


def test_mappings_cover_checkpoint(monkeypatch):
    """Every parameter maps to real tensors, and every tensor is used once."""
    shapes = utils.pinned_tensor_shapes()
    assert len(shapes) == utils.NUM_CHECKPOINT_KEYS
    assert set(shapes) == utils.checkpoint_keys()
    assert {dtype for _, dtype in shapes.values()} == {"BF16"}
    assert shapes["model.embed_tokens.weight"][0] == [VOCAB, 2048]
    assert shapes["model.layers.0.self_attn.q_proj.weight"][0] == [3072, 2048]
    assert shapes["model.layers.0.self_attn.k_proj.weight"][0] == [1024, 2048]
    assert shapes["model.layers.0.mlp.down_proj.weight"][0] == [2048, INTERMEDIATE]

    _patch_tp(monkeypatch, 1)
    with torch.device("meta"):
        model = model_module.AionInstructForCausalLM(_pinned())
    mappings = model.get_weight_mappings()
    params = {name for name, _ in model.named_parameters()}
    assert set(mappings) == params
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"

    used: list[str] = []
    for value in mappings.values():
        used.extend(value if isinstance(value, list) else [value])
    # The tied LM head and the embedding read the same tensor.
    assert used.count("model.embed_tokens.weight") == 2
    others = [k for k in used if k != "model.embed_tokens.weight"]
    assert len(others) == len(set(others)), "a checkpoint tensor is mapped twice"
    assert set(used) == set(shapes)

    untied = model_module.aion_instruct_weight_mappings(1, False)
    assert untied["lm_head.weight"] == "lm_head.weight"


def test_tp8_loaders_give_rank_slices(monkeypatch):
    """At TP 8, each loader gives the rank's rows of each tensor."""
    cfg = _pinned()
    # The MLP loaders split the hidden dimension of the shard into chunks, so
    # the MLP is built for the hidden size of the mock tensors.
    mlp_cfg = _pinned(hidden_size=MOCK_HIDDEN)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(NUM_Q_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    k = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    v = torch.randn(NUM_KV_HEADS * HEAD_DIM, MOCK_HIDDEN, generator=gen)
    o = torch.randn(MOCK_HIDDEN, NUM_Q_HEADS * HEAD_DIM, generator=gen)
    gate = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    up = torch.randn(INTERMEDIATE, MOCK_HIDDEN, generator=gen)
    down = torch.randn(MOCK_HIDDEN, INTERMEDIATE, generator=gen)

    q_rows, kv_rows, inter = 3 * HEAD_DIM, HEAD_DIM, INTERMEDIATE // 8
    for rank in range(8):
        _patch_tp(monkeypatch, 8, rank)
        with torch.device("meta"):
            attn = model_module.AionInstructAttention(cfg, layer_idx=0)
            mlp = model_module.AionInstructMLP(mlp_cfg)
        assert attn.num_attention_heads_per_rank == 3
        assert attn.num_key_value_heads_per_rank == 1
        assert (mlp.num_chunks, mlp.chunk_size) == (1, inter)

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


def test_vocab_padding(monkeypatch):
    """At TP 8 the vocabulary pads to 200,032 and the pad rows are zero."""
    gen = torch.Generator().manual_seed(1)
    embed = torch.randn(VOCAB, MOCK_HIDDEN, generator=gen)
    per_rank = 25004
    for rank in (0, 7):
        _patch_tp(monkeypatch, 8, rank)
        with torch.device("meta"):
            model = model_module.AionInstructForCausalLM(
                _pinned(hidden_size=MOCK_HIDDEN, num_hidden_layers=1, layer_types=None)
            )
        assert model.vocab_size_per_rank == per_rank
        assert model.padded_vocab_size == 200032
        shard = get_weight_loader(model.lm_head.weight).load([_Slice(embed)], rank)
        start = rank * per_rank
        real = embed[start : min(start + per_rank, VOCAB)]
        expected = torch.cat([real, torch.zeros(per_rank - real.shape[0], MOCK_HIDDEN)])
        assert tuple(shard.shape) == (per_rank, MOCK_HIDDEN)
        torch.testing.assert_close(shard, expected, rtol=0, atol=0)
        # The last rank holds 25,001 real rows and 3 pad rows.
        assert real.shape[0] == (per_rank if rank < 7 else 25001)


def test_mask_local_pad_logits(monkeypatch):
    """The pad columns of the last rank get the lowest logit, and no other column."""
    _patch_tp(monkeypatch, 8, 7)
    with torch.device("meta"):
        model = model_module.AionInstructForCausalLM(
            _pinned(hidden_size=MOCK_HIDDEN, num_hidden_layers=1, layer_types=None)
        )
    logits = torch.zeros(2, 25004)
    masked = model._mask_local_pad_logits(logits, torch.tensor([7]))
    lowest = torch.finfo(logits.dtype).min
    assert torch.all(masked[:, 25001:] == lowest)
    assert torch.all(masked[:, :25001] == 0)
    first = model._mask_local_pad_logits(logits, torch.tensor([0]))
    assert torch.all(first == 0)
    # A full-vocabulary structured-output mask pads to the padded vocabulary.
    mask = torch.ones(2, VOCAB, dtype=torch.bool)
    padded = model._pad_logit_mask(mask)
    assert tuple(padded.shape) == (2, 200032)
    assert not padded[:, VOCAB:].any()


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
    """load_weights gives the checkpoint tensors, and the LM head from the embedding."""
    from safetensors.torch import load_file

    tiny = _local_src.helper("aion_instruct_tiny")
    reference = _local_src.helper("aion_instruct_reference")
    model_dir = tiny.write_tiny_checkpoint(str(tmp_path / "checkpoint"), reference)
    state = load_file(f"{model_dir}/model.safetensors")
    assert set(state) == utils.checkpoint_keys(tiny.NUM_LAYERS)

    _patch_tp(monkeypatch, 1)
    model = model_module.AionInstructForCausalLM.from_configs(
        f"{model_dir}/config.json", NeuronConfig()
    )
    model.load_weights(model_dir, torch.device("cpu"))
    params = dict(model.named_parameters())
    for i in range(tiny.NUM_LAYERS):
        prefix = f"model.layers.{i}"
        qkv = torch.cat([state[f"{prefix}.self_attn.{p}_proj.weight"] for p in "qkv"]).T
        torch.testing.assert_close(params[f"{prefix}.self_attn.qkv_proj_weight"], qkv)
        torch.testing.assert_close(
            params[f"{prefix}.self_attn.o_proj_weight"],
            state[f"{prefix}.self_attn.o_proj.weight"].T,
        )
        for p in ("gate", "up"):
            torch.testing.assert_close(
                params[f"{prefix}.mlp.{p}_proj_weight"][0],
                state[f"{prefix}.mlp.{p}_proj.weight"].T,
            )
        torch.testing.assert_close(
            params[f"{prefix}.mlp.down_proj_weight"][0],
            state[f"{prefix}.mlp.down_proj.weight"].T,
        )
        for name in (
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ):
            torch.testing.assert_close(
                params[f"{prefix}.{name}"], state[f"{prefix}.{name}"]
            )
    embed = state["model.embed_tokens.weight"]
    torch.testing.assert_close(params["model.embed_tokens.weight"], embed)
    torch.testing.assert_close(params["model.norm.weight"], state["model.norm.weight"])
    # The LM head weight is [vocab, hidden], as the embedding.
    torch.testing.assert_close(params["lm_head.weight"], embed)
    assert all(p.dtype == torch.bfloat16 for p in params.values())
