# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""ERNIE 4.5 MoE CPU tests: checkpoint mapping and weight loaders.

Coverage:
  - The weight mapping against every tensor name of a tiny checkpoint in the
    layout of the hub checkpoint: each mapped key exists, each key loads one
    time (the tied LM head reads the embedding a second time), and no key
    stays unused.
  - The weight transforms against independent formulas: the expert gate/up
    and down packing per TP rank, the correction bias, the 3-part BF16 split
    of the FP32 router weight and the Q/K column permutation.
  - The loaders of one MoE layer at TP 4 on CPU ranks (``MPExecutor``), with
    ``SafetensorsCheckpoint.load_sharded``. The shards of each rank are
    compared with slices of the tensors that the test reads from the
    safetensors file of the tiny checkpoint.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_moe/test/unit/test_weight_loading.py -v
"""

import functools
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_ernie4_5_moe_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.load_helper("ernie_moe_utils")

TP_SIZE = 4
LAYER_IDX = 1


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return _utils.write_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_ernie_moe_load"))
    )


# =============================================================================
# Checkpoint key coverage
# =============================================================================


def test_weight_mapping_covers_checkpoint(tiny_checkpoint):
    with open(os.path.join(tiny_checkpoint, "model.safetensors.index.json")) as f:
        ckpt_keys = set(json.load(f)["weight_map"])

    cfg = _local_src.load("config").Ernie45MoeConfig.from_configs(
        os.path.join(tiny_checkpoint, "config.json")
    )
    mappings = _local_src.load("model").ernie45_weight_mappings(cfg)

    mapped = []
    for target in mappings.values():
        mapped.extend(target if isinstance(target, list) else [target])

    # The norms and the embedding load by their own names.
    by_name = {"model.embed_tokens.weight", "model.norm.weight"}
    for i in range(cfg.num_hidden_layers):
        by_name.add(f"model.layers.{i}.input_layernorm.weight")
        by_name.add(f"model.layers.{i}.post_attention_layernorm.weight")

    missing = sorted(k for k in set(mapped) | by_name if k not in ckpt_keys)
    assert not missing, f"Mapped keys absent from the checkpoint: {missing[:10]}"

    # The tied LM head reads the embedding a second time. Each other key is
    # used one time only.
    counts: dict[str, int] = {}
    for k in mapped:
        counts[k] = counts.get(k, 0) + 1
    dup = sorted(k for k, n in counts.items() if n > 1)
    assert not dup, f"Keys mapped more than one time: {dup[:10]}"
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"
    assert not (set(mapped) - {"model.embed_tokens.weight"}) & by_name

    unused = sorted(ckpt_keys - set(mapped) - by_name)
    assert not unused, f"Checkpoint keys that no parameter loads: {unused[:10]}"

    # Layers 1 and 2 are MoE layers. Each packs E gate and E up keys.
    n_exp = cfg.moe_num_experts
    assert len([k for k in mappings if ".mlp.gate_up_proj_weight" in k]) == 2
    assert len(mappings[f"model.layers.{LAYER_IDX}.mlp.gate_up_proj_weight"]) == (
        2 * n_exp
    )


def test_weight_mapping_of_the_real_geometry():
    """The 28-layer map: layer 0 dense, layers 1 to 27 MoE with 64 experts."""
    cfg = _local_src.load("config").Ernie45MoeConfig.from_configs(
        _utils.CHECKPOINT_CONFIG
    )
    mappings = _local_src.load("model").ernie45_weight_mappings(cfg)
    assert mappings["model.layers.0.mlp.gate_proj_weight"] == (
        "model.layers.0.mlp.gate_proj.weight"
    )
    moe = [k for k in mappings if k.endswith(".mlp.gate_up_proj_weight")]
    assert len(moe) == 27
    p = "model.layers.27.mlp"
    assert len(mappings[f"{p}.gate_up_proj_weight"]) == 128
    assert len(mappings[f"{p}.down_proj_weight"]) == 64
    assert mappings[f"{p}.router_weight"] == f"{p}.gate.weight"
    assert mappings[f"{p}.e_score_correction_bias"] == (
        f"{p}.moe_statics.e_score_correction_bias"
    )
    # The multi-token prediction head (mtp_*) is not part of the causal LM.
    targets = [
        t for v in mappings.values() for t in (v if isinstance(v, list) else [v])
    ]
    assert not any("mtp" in t for t in targets)


# =============================================================================
# Weight transforms (expert packing, bias, router split, Q/K permutation)
# =============================================================================


def test_weight_transforms():
    model = _local_src.load("model")
    n_exp, hidden, inter_full, ws = 8, 64, 48, 4
    i_r = inter_full // ws
    gates = [torch.randn(inter_full, hidden) for _ in range(n_exp)]
    ups = [torch.randn(inter_full, hidden) for _ in range(n_exp)]
    downs = [torch.randn(hidden, inter_full) for _ in range(n_exp)]
    x = torch.randn(5, hidden)

    for rank in range(ws):
        gu = model.pack_expert_gate_up(gates + ups, rank, ws, n_exp, i_r)
        dn = model.pack_expert_down(downs, rank, ws, i_r)
        assert gu.shape == (n_exp, hidden, 2 * i_r)
        assert dn.shape == (n_exp, i_r, hidden)
        rows = slice(rank * i_r, (rank + 1) * i_r)
        for e in range(n_exp):
            # The kernels reshape to [E, H, 2, I]: index 0 is gate, 1 is up.
            gu4 = gu[e].reshape(hidden, 2, i_r)
            torch.testing.assert_close(x @ gu4[:, 0, :], x @ gates[e][rows].T)
            torch.testing.assert_close(x @ gu4[:, 1, :], x @ ups[e][rows].T)
            torch.testing.assert_close(dn[e], downs[e][:, rows].T)

    # The sum over the TP ranks gives the full expert MLP.
    e = 3
    silu = torch.nn.functional.silu
    full = silu(x @ gates[e].T) * (x @ ups[e].T) @ downs[e].T
    partial_sum = torch.zeros_like(full)
    for rank in range(ws):
        gu = model.pack_expert_gate_up(gates + ups, rank, ws, n_exp, i_r)[e]
        gu = gu.reshape(hidden, 2, i_r)
        dn = model.pack_expert_down(downs, rank, ws, i_r)[e]
        partial_sum += (silu(x @ gu[:, 0, :]) * (x @ gu[:, 1, :])) @ dn
    torch.testing.assert_close(partial_sum, full, rtol=1e-4, atol=1e-4)

    bias = torch.randn(1, 64)
    torch.testing.assert_close(model.load_correction_bias([bias], rank=0), bias[0])

    # Router split: 3 BF16 parts in the [H, 3 * E] layout of the router
    # kernel. Column p * E + e is part p of expert e, and the exact sum of the
    # parts is the FP32 weight.
    w_router = torch.randn(64, hidden) * 0.02
    kparts = model.split_router_weight_kernel([w_router], rank=0)
    assert model.ROUTER_WEIGHT_PARTS == 3
    assert kparts.shape == (hidden, 3 * 64) and kparts.dtype == torch.bfloat16
    parts = kparts.double().reshape(hidden, 3, 64)
    assert torch.equal(parts.sum(1).T, w_router.double())
    # Part 0 is the BF16 rounding of the weight.
    assert torch.equal(kparts[:, :64].T, w_router.to(torch.bfloat16))

    # Q/K permutation: each head of Q and K is reordered, V is unchanged.
    head_dim, nq, nkv = 8, 3, 1
    q_size, kv_size = nq * head_dim, nkv * head_dim
    w = torch.randn(hidden, q_size + 2 * kv_size)
    out = model.permute_qk_columns(w, q_size, kv_size, head_dim)
    perm = _utils.interleave_to_half_perm(head_dim)
    for h in range(nq):
        cols = [h * head_dim + c for c in perm]
        torch.testing.assert_close(
            out[:, h * head_dim : (h + 1) * head_dim], w[:, cols]
        )
    k_cols = [q_size + c for c in perm]
    torch.testing.assert_close(out[:, q_size : q_size + kv_size], w[:, k_cols])
    torch.testing.assert_close(out[:, q_size + kv_size :], w[:, q_size + kv_size :])


# =============================================================================
# One MoE layer loaded at TP 4 on CPU ranks
# =============================================================================


def _expected_shards(ref, cfg, rank: int, world_size: int, expert: int) -> dict:
    p = f"model.layers.{LAYER_IDX}"
    d = cfg.head_dim
    q_per_rank = cfg.num_attention_heads // world_size
    perm = _utils.interleave_to_half_perm(d)

    q_rows = ref[f"{p}.self_attn.q_proj.weight"][
        rank * q_per_rank * d : (rank + 1) * q_per_rank * d
    ]
    # TP 4 with 4 KV heads: each rank holds one KV head.
    kv_rows = slice(rank * d, (rank + 1) * d)
    k_rows = ref[f"{p}.self_attn.k_proj.weight"][kv_rows]
    v_rows = ref[f"{p}.self_attn.v_proj.weight"][kv_rows]

    def heads_perm(rows):
        return torch.cat(
            [rows[h * d : (h + 1) * d][perm] for h in range(rows.shape[0] // d)]
        )

    qkv = torch.cat([heads_perm(q_rows).T, heads_perm(k_rows).T, v_rows.T], dim=1)
    o_full = ref[f"{p}.self_attn.o_proj.weight"]
    o = o_full[:, rank * q_per_rank * d : (rank + 1) * q_per_rank * d].T

    i_r = cfg.moe_intermediate_size // world_size
    rows = slice(rank * i_r, (rank + 1) * i_r)
    gate_up = torch.cat(
        [
            ref[f"{p}.mlp.experts.{expert}.gate_proj.weight"][rows].T,
            ref[f"{p}.mlp.experts.{expert}.up_proj.weight"][rows].T,
        ],
        dim=1,
    )
    down = ref[f"{p}.mlp.experts.{expert}.down_proj.weight"][:, rows].T
    s_r = cfg.shared_intermediate_size // world_size
    s_rows = slice(rank * s_r, (rank + 1) * s_r)
    s = f"{p}.mlp.shared_experts"
    return {
        "qkv": qkv,
        "o": o,
        "gate_up": gate_up,
        "down": down,
        "sh_gate": ref[f"{s}.gate_proj.weight"][s_rows].T,
        "sh_up": ref[f"{s}.up_proj.weight"][s_rows].T,
        "sh_down": ref[f"{s}.down_proj.weight"][:, s_rows].T,
    }


def test_moe_layer_load_tp4(tiny_checkpoint):
    from vllm_neuron.utils.executor import MPExecutor

    with open(os.path.join(tiny_checkpoint, "config.json")) as f:
        cfg = _local_src.load("config").Ernie45MoeConfig.from_configs(json.load(f))
    assert cfg.num_key_value_heads == TP_SIZE
    expert = cfg.moe_num_experts - 3

    executor = MPExecutor(
        world_size=TP_SIZE,
        model_load=functools.partial(
            _utils.load_layer_probe,
            checkpoint_dir=tiny_checkpoint,
            layer_idx=LAYER_IDX,
            device="cpu",
        ),
        device="cpu",
        load_timeout=1800,
    )
    executor.dispatch(torch.tensor([expert]))
    outputs = executor.collect(timeout=1800)
    assert len(outputs) == TP_SIZE

    p = f"model.layers.{LAYER_IDX}"
    s = f"{p}.mlp.shared_experts"
    ref = _utils.read_tensors(
        tiny_checkpoint,
        [
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate.weight",
            f"{p}.mlp.moe_statics.e_score_correction_bias",
            f"{p}.mlp.experts.{expert}.gate_proj.weight",
            f"{p}.mlp.experts.{expert}.up_proj.weight",
            f"{p}.mlp.experts.{expert}.down_proj.weight",
            f"{s}.gate_proj.weight",
            f"{s}.up_proj.weight",
            f"{s}.down_proj.weight",
        ],
    )
    assert ref[f"{p}.mlp.gate.weight"].dtype == torch.float32

    for rank, out in enumerate(outputs):
        qkv, o, router, bias, gate_up, down, sh_gate, sh_up, sh_down, healthy = out
        assert healthy.item() == 1.0, f"rank {rank}: a parameter is meta or not finite"
        exp = _expected_shards(ref, cfg, rank, TP_SIZE, expert)
        for name, got in (
            ("qkv", qkv),
            ("o", o),
            ("gate_up", gate_up),
            ("down", down),
            ("sh_gate", sh_gate),
            ("sh_up", sh_up),
            ("sh_down", sh_down),
        ):
            want = exp[name].to(got.dtype)
            assert got.shape == want.shape, f"rank {rank}: {name} shape"
            assert torch.equal(got, want), f"rank {rank}: {name}"

        # The router weight holds 3 BF16 parts in the [H, 3 * E] layout of the
        # router kernel. Their exact sum is the FP32 checkpoint weight.
        gate_ref = ref[f"{p}.mlp.gate.weight"].float()
        n_exp, hid = gate_ref.shape
        assert router.dtype == torch.bfloat16
        assert router.shape == (hid, 3 * n_exp), f"rank {rank}: router shape"
        assert torch.equal(
            router.double().reshape(hid, 3, n_exp).sum(1).T, gate_ref.double()
        ), f"rank {rank}: the router weight parts do not sum to the checkpoint"
        assert bias.dtype == torch.float32
        assert torch.equal(
            bias,
            ref[f"{p}.mlp.moe_statics.e_score_correction_bias"].float().reshape(-1),
        )
