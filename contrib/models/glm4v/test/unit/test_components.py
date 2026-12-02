# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component checks of the GLM-4.6V text decoder. CPU only.

These tests check:

1. The RoPE: the load-time Q/K permutation with the contiguous RoPE equals the
   HF ``Glm4vTextRotaryEmbedding`` (M-RoPE) and ``apply_rotary_pos_emb`` for
   text positions (the same position on the three axes), and the inverse
   frequencies equal the HF values.
2. ``Glm4vRMSNorm`` equals the HF ``Glm4vRMSNorm``.
3. The fused QKV (weight and bias) loader and the fused gate/up loader at
   TP 8, the TP of the integration test, also when the loader is made in a
   meta device context.
4. The weight mapping against every tensor in the checkpoint index: each text
   tensor has a parameter, and only the vision tensors are not read.
5. The prefill KV write sends a padding slot (-1) to the null block, and the
   segmented-prefill block table fills the unused columns.

The tests that read the checkpoint metadata download ``config.json`` and the
weight index of the pinned revision unless ``GLM4V_CHECKPOINT_PATH`` is set.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/glm4v/test/unit -v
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
    name = "contrib_glm4v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("glm4v_test_utils")
MockSlice = _utils.MockSlice

# The TP size of the integration test: TP 8 gives each rank 4 query heads and
# one KV head (each of the 2 KV heads replicated on 4 ranks).
TP = 8
HIDDEN = 4096
HEAD_DIM = 128
ROTARY_DIM = 64
N_Q, N_KV = 32, 2
INTER = 13696


def _text_config():
    return _local_src.load("config").Glm4vTextConfig.from_configs(
        _utils.load_config_dict(_utils.metadata_path())
    )


def _hf_text_config():
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_utils.metadata_path()).text_config


def _wl():
    return _local_src.load("weight_loaders")


# =============================================================================
# RoPE layout and RMSNorm
# =============================================================================


def test_rope_permutation_matches_hf_mrope_for_text_positions():
    """The permuted contiguous RoPE equals the HF M-RoPE for text positions.

    For text input, HF gives the three M-RoPE axes the same position. The
    model then uses 1D positions. The rotated Q and K, and the Q.K scores,
    must match the HF result after the same head permutation.
    """
    from transformers.models.glm4v.modeling_glm4v import (
        Glm4vTextRotaryEmbedding as HFRotary,
    )
    from transformers.models.glm4v.modeling_glm4v import (
        apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
    )

    model = _local_src.load("model")
    cfg = _text_config()
    torch.manual_seed(42)
    seq_len, n_heads, head_dim = 96, 4, cfg.head_dim
    # Positions past the first few hundred reach every frequency band.
    positions = torch.arange(1000, 1000 + seq_len, dtype=torch.int64)

    q = torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32)
    k = torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32)
    mrope_positions = positions.view(1, 1, -1).expand(3, 1, -1)
    cos_hf, sin_hf = HFRotary(config=_hf_text_config())(q, mrope_positions)
    q_hf, k_hf = hf_apply_rotary_pos_emb(q, k, cos_hf, sin_hf)

    perm = _wl().glm4v_rope_permutation(head_dim, cfg.rotary_dim)
    cos, sin = model.Glm4vRotaryEmbedding(cfg)(
        positions, device=torch.device("cpu"), dtype=torch.float32
    )
    q_neuron = model._apply_rotary_emb(q[..., perm], cos, sin)
    k_neuron = model._apply_rotary_emb(k[..., perm], cos, sin)

    torch.testing.assert_close(q_neuron, q_hf[..., perm], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(k_neuron, k_hf[..., perm], rtol=1e-4, atol=1e-4)
    scores_hf = q_hf @ k_hf.transpose(-1, -2)
    scores_neuron = q_neuron @ k_neuron.transpose(-1, -2)
    torch.testing.assert_close(scores_neuron, scores_hf, rtol=1e-4, atol=1e-3)
    # The pass-through dims of each head do not rotate.
    half_d, half_r = head_dim // 2, cfg.rotary_dim // 2
    assert torch.all(cos[:, half_r:half_d] == 1.0)
    assert torch.all(sin[:, half_r:half_d] == 0.0)


def test_kernel_inv_freq_matches_hf():
    """The inverse frequencies equal the HF values, then zeros."""
    from transformers.models.glm4v.modeling_glm4v import (
        Glm4vTextRotaryEmbedding as HFRotary,
    )

    cfg = _text_config()
    hf_inv_freq = HFRotary(config=_hf_text_config()).inv_freq.float()
    inv_freq = _wl().glm4v_kernel_inv_freq(cfg.head_dim, cfg.rotary_dim, cfg.rope_theta)

    half_d, half_r = cfg.head_dim // 2, cfg.rotary_dim // 2
    assert inv_freq.shape == (half_d,)
    assert inv_freq.dtype == torch.float32
    assert hf_inv_freq.shape == (half_r,)
    torch.testing.assert_close(inv_freq[:half_r], hf_inv_freq, rtol=1e-6, atol=0)
    assert torch.all(inv_freq[half_r:] == 0.0)


@pytest.mark.parametrize("scale", [1.0, 1e-4, 300.0])
def test_rmsnorm_matches_hf(scale: float):
    """Glm4vRMSNorm in BF16 equals the HF Glm4vRMSNorm, which uses an FP32 variance."""
    from transformers.models.glm4v.modeling_glm4v import Glm4vRMSNorm as HFRMSNorm

    Glm4vRMSNorm = _local_src.load("model").Glm4vRMSNorm
    cfg = _text_config()
    torch.manual_seed(42)
    weight = (1.0 + 0.1 * torch.randn(cfg.hidden_size)).to(torch.bfloat16)
    hidden = (scale * torch.randn(64, cfg.hidden_size)).to(torch.bfloat16)
    # One row of zeros: the eps alone must keep this row finite.
    hidden[3] = 0.0

    norm = Glm4vRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, torch.bfloat16)
    hf_norm = HFRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(weight)
        hf_norm.weight.copy_(weight)
        out = norm(hidden)
        expected = hf_norm(hidden)

    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# =============================================================================
# Loaders (synthetic slices, real geometry)
# =============================================================================


def _qkv_tensors(is_bias: bool, dtype=torch.float32) -> list[torch.Tensor]:
    torch.manual_seed(42)
    shape_q = (N_Q * HEAD_DIM,) if is_bias else (N_Q * HEAD_DIM, HIDDEN)
    shape_kv = (N_KV * HEAD_DIM,) if is_bias else (N_KV * HEAD_DIM, HIDDEN)
    return [
        torch.randn(*shape_q, dtype=dtype),
        torch.randn(*shape_kv, dtype=dtype),
        torch.randn(*shape_kv, dtype=dtype),
    ]


def _qkv_loader_args(is_bias: bool) -> dict:
    return dict(
        q_size=N_Q * HEAD_DIM // TP,
        kv_size=HEAD_DIM,
        num_shards=TP,
        num_kv_replicas=TP // N_KV,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        is_bias=is_bias,
    )


@pytest.mark.parametrize("is_bias", [False, True])
@pytest.mark.parametrize("rank", [0, 3, 4, 7])
def test_fused_qkv_loader_tp8(rank, is_bias):
    """The QKV loader shards the heads, replicates KV, permutes Q/K and keeps V."""
    wl = _wl()
    q, k, v = _qkv_tensors(is_bias)
    q_size = N_Q * HEAD_DIM // TP
    kv_size = HEAD_DIM
    replicas = TP // N_KV
    out = wl.glm4v_fused_qkv_loader(**_qkv_loader_args(is_bias)).load(
        [MockSlice(q), MockSlice(k), MockSlice(v)], rank
    )

    perm = wl.glm4v_rope_permutation(HEAD_DIM, ROTARY_DIM)
    kv_rank = rank // replicas

    def heads(t, start_head, n_heads, permute):
        rows = []
        for h in range(start_head, start_head + n_heads):
            block = t[h * HEAD_DIM : (h + 1) * HEAD_DIM]
            rows.append(block[perm] if permute else block)
        return torch.cat(rows, dim=0)

    exp_q = heads(q, rank * (N_Q // TP), N_Q // TP, True)
    exp_k = heads(k, kv_rank, 1, True)
    exp_v = heads(v, kv_rank, 1, False)
    expected = torch.cat([exp_q, exp_k, exp_v], dim=0)
    if is_bias:
        assert out.shape == (1, q_size + 2 * kv_size)
        torch.testing.assert_close(out[0], expected, rtol=0, atol=0)
    else:
        assert out.shape == (HIDDEN, q_size + 2 * kv_size)
        torch.testing.assert_close(out, expected.T, rtol=0, atol=0)


def test_rope_permutation_ignores_meta_device_context():
    """The permutation is a CPU tensor in a meta device context.

    The model runner builds the model in ``torch.device("meta")``. A meta
    permutation there would make the loaded Q/K/V tensors meta tensors without
    data.
    """
    wl = _wl()
    with torch.device("meta"):
        perm = wl.glm4v_rope_permutation(HEAD_DIM, ROTARY_DIM)
    assert perm.device.type == "cpu"
    assert perm.tolist() == wl.glm4v_rope_permutation(HEAD_DIM, ROTARY_DIM).tolist()


@pytest.mark.parametrize("is_bias", [False, True])
def test_fused_qkv_loader_built_in_meta_context(is_bias):
    """A loader made in a meta device context gives the same CPU data."""
    wl = _wl()
    with torch.device("meta"):
        meta_loader = wl.glm4v_fused_qkv_loader(**_qkv_loader_args(is_bias))
    cpu_loader = wl.glm4v_fused_qkv_loader(**_qkv_loader_args(is_bias))

    slices = [MockSlice(t) for t in _qkv_tensors(is_bias, torch.bfloat16)]
    out = meta_loader.load(slices, 7)
    expected = cpu_loader.load(slices, 7)
    assert out.device.type == "cpu"
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 5, 7])
def test_gate_up_loader_tp8(rank):
    """The gate/up loader takes rows from the gate half and the up half."""
    wl = _wl()
    torch.manual_seed(42)
    shard = INTER // TP
    gate_up = torch.randn(2 * INTER, 64)
    gate = wl.glm4v_gate_up_loader(INTER, shard, TP, is_up=False).load(
        [MockSlice(gate_up)], rank
    )
    up = wl.glm4v_gate_up_loader(INTER, shard, TP, is_up=True).load(
        [MockSlice(gate_up)], rank
    )
    torch.testing.assert_close(gate, gate_up[rank * shard : (rank + 1) * shard].T)
    torch.testing.assert_close(
        up, gate_up[INTER + rank * shard : INTER + (rank + 1) * shard].T
    )
    with pytest.raises(ValueError, match="gate_up_proj"):
        wl.glm4v_gate_up_loader(INTER, shard, TP, is_up=False).load(
            [MockSlice(torch.randn(INTER, 64))], rank
        )


# =============================================================================
# Weight mapping coverage against the checkpoint index
# =============================================================================


def test_weight_mapping_covers_checkpoint():
    """The mapping reads every text tensor of the checkpoint and no other key."""
    Model = _local_src.load("model").Glm4vTextForCausalLM
    cfg = _text_config()
    ckpt_keys = set(_utils.load_weight_index(_utils.metadata_path()))

    mappings = Model.get_weight_mappings(cfg.num_hidden_layers, cfg.tie_word_embeddings)
    used = set()
    for value in mappings.values():
        used.update([value] if isinstance(value, str) else value)

    assert sorted(used - ckpt_keys) == [], "mapped keys missing in the checkpoint"
    unread = ckpt_keys - used
    assert unread, "the checkpoint has vision tensors"
    assert all(key.startswith("model.visual.") for key in unread), sorted(
        key for key in unread if not key.startswith("model.visual.")
    )
    # 13 tensors in each of the 40 layers, plus the embedding, the final norm
    # and the LM head.
    assert len(used) == 13 * cfg.num_hidden_layers + 3
    # Ten parameters in each layer: the fused QKV weight and bias, the O
    # projection, four norms, and the gate, up and down projections.
    layer_names = {k for k in mappings if k.startswith("model.layers.0.")}
    assert len(layer_names) == 10
    assert len(mappings) == 10 * cfg.num_hidden_layers + 3


# =============================================================================
# Prefill KV write and segmented prefill block table
# =============================================================================


def test_prefill_kv_write_sends_pad_slots_to_null_block():
    """A pad slot (-1) writes to the null block and keeps the live blocks."""
    Glm4vAttention = _local_src.load("model").Glm4vAttention

    torch.manual_seed(42)
    num_blocks, kv_heads, block_size, head_dim = 3, 1, 4, 8
    attn = Glm4vAttention.__new__(Glm4vAttention)
    torch.nn.Module.__init__(attn)
    attn.head_dim = head_dim
    attn.num_key_value_heads_per_rank = kv_heads
    attn.k_cache = torch.zeros(num_blocks, kv_heads, block_size, head_dim)
    attn.v_cache = torch.zeros(num_blocks, kv_heads, block_size, head_dim)

    # Two real tokens in the last block (block 2), then two pad tokens.
    slot_mapping = torch.tensor([8, 9, -1, -1], dtype=torch.int64)
    k = torch.randn(kv_heads, 4, head_dim)
    v = torch.randn(kv_heads, 4, head_dim)
    attn._write_prefill_kv(k, v, slot_mapping, block_size)

    for cache, src in ((attn.k_cache, k), (attn.v_cache, v)):
        torch.testing.assert_close(cache[2, 0, 0], src[0, 0])
        torch.testing.assert_close(cache[2, 0, 1], src[0, 1])
        # The pad tokens do not change the last positions of the last block.
        assert torch.count_nonzero(cache[2, 0, 2:]) == 0
        # Block 1 has no token, and the pad tokens do not write to it.
        assert torch.count_nonzero(cache[1]) == 0


def test_segmented_prefill_block_table_uses_first_block_of_row():
    """Each unused block column points at the first block of its row.

    A row without a block uses the null block (block 0).
    """
    fill = _local_src.load("model")._segmented_prefill_block_table
    block_table = torch.tensor(
        [[3, 5, -1, -1], [-1, -1, -1, -1], [7, -1, -1, -1]], dtype=torch.int32
    )
    out = fill(block_table)
    expected = torch.tensor(
        [[3, 5, 3, 3], [0, 0, 0, 0], [7, 7, 7, 7]], dtype=torch.int32
    )
    assert out.dtype == block_table.dtype
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
