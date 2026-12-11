# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the MiMo-V2 weight loaders and blocks against the remote code.

The tests write a tiny random checkpoint in the format of the real one (see
``mimo_v2_test_utils.write_tiny_checkpoint``) and check, at TP 4:

1. The loaders of ``src/weights.py`` give each rank the right rows of the
   fused qkv weight (from its row chunks, in the padded head layout), of the
   o_proj, dense MLP and expert weights, and the transposed router weight.
   The values are compared with the independent dequantization of the tests.
2. The KV-cache write sends a padding slot (-1) to the null block.
3. The attention of a full-attention layer and of a sliding-window layer
   (sink logits, V scale, window), the dense MLP and the MoE block (prefill
   and decode paths) agree with the remote-code modules of the checkpoint.
   Each test builds the shard of every rank with the plugin loaders, calls
   ``partial()`` and sums the shards in fp32, as the all-reduce does.

In CPU mode each ``vllm_neuron.functional`` call takes its torch path.

Run:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/mimo_v2_5_pro/test/unit/test_components.py -v
"""

import importlib.util
import pathlib
import sys
from dataclasses import dataclass

import pytest
import torch
from torch import nn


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
ops = _local_src.load("ops")

TP = 4
BLOCK_SIZE = 16
# Longer than the sliding window (32) of the tiny config.
PREFILL_LEN = 45
DECODE_STEPS = 3


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("This is a CPU test. Set VLLM_NEURON_CPU_MODE=1 to run it.")
    torch.manual_seed(42)


@dataclass
class TPLayout:
    """The TP degree of one shard. Only ``forward`` needs a process group."""

    world_size: int
    rank: int = 0

    @property
    def rank_in_group_tensor(self) -> torch.Tensor:
        return torch.tensor([self.rank], dtype=torch.int32)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Write the tiny checkpoint once. Return (path, plugin config, HF config, reader)."""
    path = utils.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_mimo_v2")), utils.remote_code_dir()
    )
    config = _local_src.load().MiMoV2Config.from_configs(
        utils.transformers_config(path)
    )
    return path, config, utils.transformers_config(path), utils.CheckpointReader(path)


def _load_shard(module: nn.Module, mappings: dict, reader, rank: int) -> nn.Module:
    """Load the rank shard of each mapped parameter with its plugin loader."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    for name, keys in mappings.items():
        param = getattr(module, name)
        slices = [reader.get_slice(k) for k in keys]
        tensor = get_weight_loader(param).load(slices, rank)
        assert tuple(tensor.shape) == tuple(param.shape), name
        setattr(module, name, nn.Parameter(tensor.to(param.dtype), requires_grad=False))
    return module


def _names(reader) -> set[str]:
    return set(reader.weight_map)


def _attention_shard(config, reader, layer: int, rank: int, blocks: int):
    attn = L.MiMoV2Attention(config, layer, tp_group=TPLayout(TP, rank))
    mappings = M.attention_mappings(attn, layer, _names(reader), utils.TINY_QKV_CHUNKS)
    _load_shard(attn, mappings, reader, rank)
    shape = (blocks, attn.kv_per_rank, BLOCK_SIZE, attn.head_pad)
    attn.k_cache = torch.zeros(shape, dtype=attn.dtype)
    attn.v_cache = torch.zeros(shape, dtype=attn.dtype)
    return attn


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).float()


def _assert_close(got: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    """Compare a plugin output with an fp32 reference at the bf16 tolerance."""
    from vllm_neuron.accuracy.testing import assert_close

    assert_close(got.to(torch.bfloat16), ref.to(torch.bfloat16), name=name)


# -- Loaders -------------------------------------------------------------------


@pytest.mark.parametrize("layer", [0, 1])
def test_qkv_shards_reconstruct_checkpoint(tiny, layer):
    """Each rank gets its padded Q, K and V heads from the chunked checkpoint."""
    _, config, hf, reader = tiny
    is_swa = config.is_swa_layer(layer)
    ref = reader.qkv(f"model.layers.{layer}.self_attn.qkv_proj", hf, is_swa)
    heads = config.swa_num_attention_heads if is_swa else config.num_attention_heads
    kv = config.swa_num_key_value_heads if is_swa else config.num_key_value_heads
    d, dv = config.head_dim, config.v_head_dim
    q_ref = ref[: heads * d].view(heads, d, -1)
    k_ref = ref[heads * d : (heads + kv) * d].view(kv, d, -1)
    v_ref = ref[(heads + kv) * d :].view(kv, dv, -1) * config.attention_value_scale
    cols = W.qk_pad_columns(d, config.rope_dim(layer))
    src = torch.tensor([c for c in cols if c >= 0])
    dst = torch.tensor([i for i, c in enumerate(cols) if c >= 0])
    for rank in range(TP):
        attn = _attention_shard(config, reader, layer, rank, 4)
        w = attn.qkv_weight.float().t()  # [(q + 2 kv) * pad, H]
        pad = attn.head_pad
        q, k, v = w.split([attn.q_size, attn.k_size, attn.k_size])
        kv_head = rank // (TP // kv) if TP >= kv else rank
        assert torch.equal(q.view(1, pad, -1)[0][dst], _bf16(q_ref[rank][src]))
        assert torch.equal(k.view(1, pad, -1)[0][dst], _bf16(k_ref[kv_head][src]))
        assert torch.equal(v.view(1, pad, -1)[0][:dv], _bf16(v_ref[kv_head]))
        # The pad columns are zero.
        unused = torch.tensor([i for i, c in enumerate(cols) if c < 0])
        assert not q.view(pad, -1)[unused].any() and not v.view(pad, -1)[dv:].any()
        o_ref = reader.get(f"model.layers.{layer}.self_attn.o_proj.weight").float()
        o_rows = o_ref[:, rank * dv : (rank + 1) * dv].t()
        assert torch.equal(attn.o_weight.float(), _bf16(o_rows))


def test_mlp_expert_and_router_shards_reconstruct_checkpoint(tiny):
    """The dense MLP rows, the local experts and the fp32 router of each rank."""
    _, config, _, reader = tiny
    gate_ref = reader.linear("model.layers.0.mlp.gate_proj")
    down_ref = reader.linear("model.layers.0.mlp.down_proj")
    shard = config.intermediate_size // TP
    for rank in range(TP):
        mlp = L.MiMoV2DenseMLP(config, tp_group=TPLayout(TP, rank))
        _load_shard(mlp, M.dense_mappings(mlp, 0, _names(reader)), reader, rank)
        rows = slice(rank * shard, (rank + 1) * shard)
        assert torch.equal(mlp.gate_weight.float(), _bf16(gate_ref[rows].t()))
        assert torch.equal(mlp.down_weight.float(), _bf16(down_ref[:, rows].t()))

        moe = L.MiMoV2MoE(config, tp_group=TPLayout(TP, rank))
        _load_shard(moe, M.moe_mappings(moe, 1, _names(reader), rank), reader, rank)
        assert moe.router_weight.dtype == torch.float32
        router = reader.get("model.layers.1.mlp.gate.weight")
        assert torch.equal(moe.router_weight, router.t())
        for local in range(moe.num_local):
            e = rank * moe.num_local + local
            pre = f"model.layers.1.mlp.experts.{e}"
            gate = _bf16(reader.linear(f"{pre}.gate_proj").t())
            up = _bf16(reader.linear(f"{pre}.up_proj").t())
            down = _bf16(reader.linear(f"{pre}.down_proj").t())
            assert torch.equal(moe.gate_up_weight[local, :, 0].float(), gate)
            assert torch.equal(moe.gate_up_weight[local, :, 1].float(), up)
            assert torch.equal(moe.down_weight[local].float(), down)


def test_kv_write_sends_padding_slot_to_null_block():
    """A -1 slot writes to block 0 and leaves the last block unchanged."""
    k_cache = torch.zeros(3, 1, 4, 8)
    v_cache = torch.zeros(3, 1, 4, 8)
    k = torch.ones(1, 3, 8)
    v = 2 * torch.ones(1, 3, 8)
    ops.write_paged_kv(k_cache, v_cache, k, v, torch.tensor([5, 6, -1]), 4)
    assert torch.equal(k_cache[1, 0, 1:3], torch.ones(2, 8))
    assert torch.equal(v_cache[1, 0, 1:3], 2 * torch.ones(2, 8))
    assert not k_cache[2].any() and not v_cache[2].any()
    assert torch.equal(k_cache[0, 0, 0], torch.ones(8))


# -- Blocks against the remote-code modules --------------------------------------


def _on_meta(factory):
    with torch.device("meta"):
        return factory()


def _assign(module: nn.Module, state: dict) -> nn.Module:
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    assert not unexpected, unexpected
    assert not [n for n, p in module.named_parameters() if p.is_meta]
    return module.eval()


def _hf_attention(path, hf, reader, layer: int):
    cls = utils.hf_module_class(path, "MiMoV2Attention")
    is_swa = hf.hybrid_layer_pattern[layer] == 1
    attn = _on_meta(lambda: cls(hf, is_swa, layer, projection_layout="fused_qkv"))
    pre = f"model.layers.{layer}.self_attn"
    state = {
        "qkv_proj.weight": reader.qkv(f"{pre}.qkv_proj", hf, is_swa),
        "o_proj.weight": reader.get(f"{pre}.o_proj.weight").float(),
    }
    if attn.attention_sink_bias is not None:
        state["attention_sink_bias"] = reader.get(f"{pre}.attention_sink_bias").float()
    return _assign(attn, state)


def _block_table(tokens: int) -> torch.Tensor:
    """Return a shuffled block table [1, nb]. Block 0 is the null block."""
    nb = -(-tokens // BLOCK_SIZE)
    gen = torch.Generator().manual_seed(7)
    return (torch.randperm(2 * nb, generator=gen)[:nb] + 1).to(torch.int32).view(1, nb)


def _slots(table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    blocks = table[0, positions.long() // BLOCK_SIZE].long()
    return blocks * BLOCK_SIZE + positions.long() % BLOCK_SIZE


def _meta(layer, table, positions, query_len, offset=None, full_table=None) -> dict:
    meta = {
        "max_query_len": query_len,
        "decode_token_threshold": 1,
        "slot_mapping": _slots(
            full_table if full_table is not None else table, positions
        ),
        "block_size": BLOCK_SIZE,
        "block_table_tensor": table,
    }
    if offset is not None:
        meta["swa_kv_pos_offset"] = offset
    return {f"layers.{layer}.self_attn": meta}


def _random_hidden(tokens: int, hidden: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, hidden, generator=gen).to(torch.bfloat16)


@pytest.mark.parametrize("layer", [0, 1])
def test_attention_prefill_decode_matches_hf(tiny, layer):
    """Layer 0 is full attention; layer 1 has the window, the sink and a trimmed table."""
    path, config, hf, reader = tiny
    total = PREFILL_LEN + DECODE_STEPS
    x = _random_hidden(total, config.hidden_size, seed=layer)
    pos = torch.arange(total, dtype=torch.int32)

    # The remote-code attention over the full K/V history, in fp32.
    attn_hf = _hf_attention(path, hf, reader, layer)
    rotary = utils.hf_module_class(path, "MiMoV2RotaryEmbedding")(
        config=hf, is_swa=attn_hf.is_swa
    )
    cache = utils.ConcatCache()
    expected = []
    for lo, hi in [(0, PREFILL_LEN)] + [(t, t + 1) for t in range(PREFILL_LEN, total)]:
        h = x[lo:hi].float()[None]
        p = pos[lo:hi].long()
        mask = utils.additive_mask(
            p, torch.arange(hi), attn_hf.sliding_window, torch.float32
        )
        with torch.no_grad():
            out, _ = attn_hf(h, rotary(h, p[None]), mask, past_key_values=cache)
        expected.append(out[0])

    table = _block_table(total)
    got = [torch.zeros_like(e) for e in expected]
    for rank in range(TP):
        attn = _attention_shard(config, reader, layer, rank, int(table.max()) + 1)
        with torch.no_grad():
            meta = _meta(layer, table, pos[:PREFILL_LEN], PREFILL_LEN)
            got[0] += attn.partial(x[:PREFILL_LEN], pos[:PREFILL_LEN], meta)
            for step, t in enumerate(range(PREFILL_LEN, total), start=1):
                view, offset = table, None
                if attn.is_swa:
                    # The runner trims the blocks out of the window.
                    first = max(0, t - config.sliding_window + 1) // BLOCK_SIZE
                    offset = torch.tensor([first * BLOCK_SIZE], dtype=torch.int32)
                    view = table[:, first:]
                meta = _meta(layer, view, pos[t : t + 1], 1, offset, table)
                got[step] += attn.partial(x[t : t + 1], pos[t : t + 1], meta)
    for step, (g, e) in enumerate(zip(got, expected, strict=True)):
        _assert_close(g, e, f"attention_l{layer}_step{step}")


def test_dense_mlp_matches_hf(tiny):
    path, config, hf, reader = tiny
    cls = utils.hf_module_class(path, "MiMoV2MLP")
    mlp_hf = _on_meta(lambda: cls(hf))
    state = {
        f"{p}.weight": reader.linear(f"model.layers.0.mlp.{p}")
        for p in ("gate_proj", "up_proj", "down_proj")
    }
    _assign(mlp_hf, state)
    x = _random_hidden(20, config.hidden_size, seed=11)
    with torch.no_grad():
        expected = mlp_hf(x.float())
        got = 0
        for rank in range(TP):
            mlp = L.MiMoV2DenseMLP(config, tp_group=TPLayout(TP, rank))
            _load_shard(mlp, M.dense_mappings(mlp, 0, _names(reader)), reader, rank)
            got = got + mlp.partial(x)
    _assert_close(got, expected, "dense_mlp_l0")


@pytest.mark.parametrize("layer", [1, 2])
def test_moe_prefill_and_decode_match_hf(tiny, layer):
    """The router, the blockwise prefill path and the decode path of a MoE layer."""
    path, config, hf, reader = tiny
    cls = utils.hf_module_class(path, "MiMoV2MoE")
    moe_hf = _on_meta(lambda: cls(hf))
    pre = f"model.layers.{layer}.mlp"
    moe_hf.experts = nn.ModuleList(
        utils.FP8Expert(
            *(
                reader.raw_linear(f"{pre}.experts.{e}.{p}_proj")
                for p in ("gate", "up", "down")
            ),
            dtype=torch.float32,
        )
        for e in range(config.n_routed_experts)
    )
    _assign(
        moe_hf,
        {
            "gate.weight": reader.get(f"{pre}.gate.weight").float(),
            "gate.e_score_correction_bias": reader.get(
                f"{pre}.gate.e_score_correction_bias"
            ).float(),
        },
    )
    x = _random_hidden(24, config.hidden_size, seed=20 + layer)
    positions = torch.arange(x.shape[0], dtype=torch.int32)
    with torch.no_grad():
        expected = moe_hf(x.float()[None])[0]
        prefill, decode = 0, 0
        for rank in range(TP):
            moe = L.MiMoV2MoE(config, tp_group=TPLayout(TP, rank))
            _load_shard(
                moe, M.moe_mappings(moe, layer, _names(reader), rank), reader, rank
            )
            rank_t = torch.tensor(rank, dtype=torch.int32)
            prefill = prefill + moe.partial(x, rank_t, True, positions)
            decode = decode + moe.partial(x, rank_t, False)
    _assert_close(prefill, expected, f"moe_l{layer}_prefill")
    _assert_close(decode, expected, f"moe_l{layer}_decode")


def test_router_matches_hf_selection(tiny):
    """The noaux_tc router selects the HF experts and gives the HF weights."""
    path, config, hf, reader = tiny
    router = _local_src.load("router")
    cls = utils.hf_module_class(path, "MiMoV2MoEGate")
    gate_hf = _on_meta(lambda: cls(hf))
    w = torch.randn(config.n_routed_experts, config.hidden_size) * 0.1
    bias = torch.randn(config.n_routed_experts) * 0.05
    _assign(gate_hf, {"weight": w, "e_score_correction_bias": bias})
    x = torch.randn(32, config.hidden_size)
    with torch.no_grad():
        idx_hf, w_hf = gate_hf(x[None])
    aff, idx = router.router_noaux_tc(
        x, w.t().contiguous(), bias, config.num_experts_per_tok
    )
    assert torch.equal(idx.sort(dim=-1).values.long(), idx_hf.sort(dim=-1).values)
    dense = torch.zeros(32, config.n_routed_experts).scatter(1, idx_hf, w_hf)
    torch.testing.assert_close(aff, dense, rtol=1e-6, atol=1e-7)
