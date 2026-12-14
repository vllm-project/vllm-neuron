# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Unit tests for the HunYuan-MoE-V1 model components.

These tests use no checkpoint weights and no Neuron device. They check:
  - The NTK-alpha RoPE and the RMSNorm against the ``transformers`` classes,
    at the checkpoint config.
  - The per-expert weight loaders: each rank gets the right experts and the
    right slice of their intermediate dimension, in the layout of the MoE
    kernels.
  - The parameter to checkpoint key mapping against the keys that the
    ``transformers`` class writes, and its size at the checkpoint config.
  - The vocab pad math and the pad-logit mask.
  - The paged KV write sends padding slots (-1) to the null block.
  - ``src/`` uses the KV-cache helper that vLLM Neuron ships.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \
        contrib/models/hunyuan_v1_moe/test/unit/test_components.py -v
"""

import math
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module
from hunyuan_moe_test_utils import tiny_hf_config, write_checkpoint_config

pytestmark = [pytest.mark.fast]


@pytest.fixture(scope="module")
def hf_config(tmp_path_factory):
    """The checkpoint's config.json, parsed by the ``transformers`` 5 class."""
    from transformers import AutoConfig

    path = write_checkpoint_config(tmp_path_factory.mktemp("a13b_config"))
    return AutoConfig.from_pretrained(path)


class TestHunYuanMoERotary:
    """The NTK-alpha RoPE must match the HF rotary embedding."""

    @pytest.mark.parametrize("seq_len", [16, 2048, 32768])
    def test_matches_hf_rotary(self, hf_config, seq_len):
        from transformers.models.hunyuan_v1_moe.modeling_hunyuan_v1_moe import (
            HunYuanMoEV1RotaryEmbedding,
        )

        config = src_module("config").HunYuanMoEV1Config.from_configs(hf_config)
        ours = src_module("model").HunYuanRotaryEmbedding(config)
        hf_rope = HunYuanMoEV1RotaryEmbedding(hf_config)

        torch.testing.assert_close(
            ours._compute_inv_freq(torch.device("cpu")), hf_rope.inv_freq
        )

        positions = torch.arange(seq_len, dtype=torch.int64)
        x = torch.zeros(1, seq_len, 8, dtype=torch.float32)
        hf_cos, hf_sin = hf_rope(x, positions.unsqueeze(0))
        cos, sin = ours(positions, device=torch.device("cpu"), dtype=torch.float32)
        torch.testing.assert_close(cos, hf_cos[0])
        torch.testing.assert_close(sin, hf_sin[0])


class TestHunYuanMoERMSNorm:
    """The RMSNorm casts to the input dtype before the weight multiply, as HF."""

    def test_matches_hf_rmsnorm_in_bf16(self):
        from transformers.models.hunyuan_v1_moe.modeling_hunyuan_v1_moe import (
            HunYuanMoEV1RMSNorm,
        )

        torch.manual_seed(42)
        ours = src_module("model").HunYuanRMSNorm(4096, 1e-5, torch.bfloat16)
        hf = HunYuanMoEV1RMSNorm(4096, eps=1e-5).to(torch.bfloat16)
        weight = torch.randn(4096).to(torch.bfloat16)
        ours.weight.data.copy_(weight)
        hf.weight.data.copy_(weight)
        x = torch.randn(7, 4096).to(torch.bfloat16)
        torch.testing.assert_close(ours(x), hf(x), rtol=0, atol=0)


class _Slice:
    """A stand-in for a safetensors slice: supports ``[...]`` like the real one."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        return self.tensor[index]

    def get_shape(self):
        return list(self.tensor.shape)


class TestHunYuanMoEExpertLoaders:
    """Per-expert checkpoint tensors become the fused per-rank MoE weights."""

    NUM_EXPERTS, HIDDEN, INTER = 8, 6, 4

    def _experts(self):
        torch.manual_seed(42)
        gate = [torch.randn(self.INTER, self.HIDDEN) for _ in range(self.NUM_EXPERTS)]
        up = [torch.randn(self.INTER, self.HIDDEN) for _ in range(self.NUM_EXPERTS)]
        down = [torch.randn(self.HIDDEN, self.INTER) for _ in range(self.NUM_EXPERTS)]
        return gate, up, down

    @pytest.mark.parametrize(
        "local_experts, start, size",
        [
            ([4, 5, 6, 7], 0, 4),  # EP: rank 1 of 2, the full intermediate dim
            (list(range(8)), 2, 2),  # TP: rank 1 of 2, half of every expert
        ],
    )
    def test_gate_up_and_down_layout(self, local_experts, start, size):
        model = src_module("model")
        gate, up, down = self._experts()
        gate_up_slices = []
        for e in range(self.NUM_EXPERTS):
            gate_up_slices += [_Slice(gate[e]), _Slice(up[e])]
        down_slices = [_Slice(d) for d in down]

        gate_up = model.expert_gate_up_loader(local_experts, start, size).load(
            gate_up_slices, 0
        )
        down_w = model.expert_down_loader(local_experts, start, size).load(
            down_slices, 0
        )
        assert gate_up.shape == (len(local_experts), self.HIDDEN, 2 * size)
        assert down_w.shape == (len(local_experts), size, self.HIDDEN)

        # The kernels read gate_up as [L, H, 2, I]: index 0 is gate, 1 is up.
        fused = gate_up.reshape(len(local_experts), self.HIDDEN, 2, size)
        x = torch.randn(3, self.HIDDEN)
        for i, e in enumerate(local_experts):
            rows = slice(start, start + size)
            torch.testing.assert_close(fused[i, :, 0], gate[e][rows].T)
            torch.testing.assert_close(fused[i, :, 1], up[e][rows].T)
            torch.testing.assert_close(down_w[i], down[e][:, rows].T)
            # The partial expert output of this slice of the intermediate dim.
            ours = (
                torch.nn.functional.silu(x @ fused[i, :, 0]) * (x @ fused[i, :, 1])
            ) @ down_w[i]
            ref = (
                torch.nn.functional.silu(x @ gate[e][rows].T) * (x @ up[e][rows].T)
            ) @ down[e][:, rows].T
            torch.testing.assert_close(ours, ref)

    def test_tp_shards_sum_to_the_full_expert(self):
        """With TP over the intermediate dim, the rank outputs sum to the expert."""
        model = src_module("model")
        gate, up, down = self._experts()
        gate_up_slices = []
        for e in range(self.NUM_EXPERTS):
            gate_up_slices += [_Slice(gate[e]), _Slice(up[e])]
        down_slices = [_Slice(d) for d in down]
        x = torch.randn(3, self.HIDDEN)
        experts = list(range(self.NUM_EXPERTS))
        total = torch.zeros(self.NUM_EXPERTS, 3, self.HIDDEN)
        tp, size = 2, self.INTER // 2
        for rank in range(tp):
            gu = model.expert_gate_up_loader(experts, rank * size, size).load(
                gate_up_slices, rank
            )
            dn = model.expert_down_loader(experts, rank * size, size).load(
                down_slices, rank
            )
            gu = gu.reshape(self.NUM_EXPERTS, self.HIDDEN, 2, size)
            for e in experts:
                total[e] += (
                    torch.nn.functional.silu(x @ gu[e, :, 0]) * (x @ gu[e, :, 1])
                ) @ dn[e]
        for e in experts:
            ref = (torch.nn.functional.silu(x @ gate[e].T) * (x @ up[e].T)) @ down[e].T
            torch.testing.assert_close(total[e], ref)


def _mappings(num_layers, num_experts):
    model = src_module("model")
    self_ns = SimpleNamespace(
        config=SimpleNamespace(num_experts=num_experts),
        model=SimpleNamespace(layers=[None] * num_layers),
    )
    return model.HunYuanMoEV1ForCausalLM.weight_mappings(self_ns)


def _checkpoint_keys(mappings) -> set[str]:
    keys = set()
    for value in mappings.values():
        keys.update([value] if isinstance(value, str) else value)
    return keys


class TestHunYuanMoECheckpointMappings:
    """Check the parameter to checkpoint key mapping without weights."""

    def test_matches_the_keys_that_transformers_writes(self, tmp_path):
        """Every key of a saved checkpoint is read, and no other key is."""
        from safetensors import safe_open
        from transformers import HunYuanMoEV1ForCausalLM

        config = tiny_hf_config(
            hidden_size=64, intermediate_size=32, moe_intermediate_size=32, head_dim=16
        )
        torch.manual_seed(42)
        HunYuanMoEV1ForCausalLM(config).save_pretrained(tmp_path)
        saved = set()
        for f in tmp_path.glob("*.safetensors"):
            with safe_open(str(f), "pt") as st:
                saved.update(st.keys())
        mappings = _mappings(config.num_hidden_layers, config.num_experts)
        assert _checkpoint_keys(mappings) == saved

    def test_size_at_the_checkpoint_config(self):
        """32 layers and 64 experts: the 6530 tensors of the checkpoint.

        Per layer: Q, K, V, O, the two QK-norms, the two layer norms, the
        router, the three shared-MLP projections and 3 x 64 expert
        projections (204). Plus the embedding and the final norm.
        """
        mappings = _mappings(32, 64)
        assert len(_checkpoint_keys(mappings)) == 32 * (12 + 3 * 64) + 2 == 6530
        assert mappings["lm_head.weight"] == "model.embed_tokens.weight"
        assert (
            mappings["model.layers.31.mlp.router_weight"]
            == "model.layers.31.mlp.gate.wg.weight"
        )
        gate_up = mappings["model.layers.0.mlp.gate_up_proj_weight"]
        assert gate_up[:4] == [
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.1.gate_proj.weight",
            "model.layers.0.mlp.experts.1.up_proj.weight",
        ]
        assert len(gate_up) == 128
        assert mappings["model.layers.0.self_attn.qkv_proj_weight"] == [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ]


class TestHunYuanMoEVocabPadding:
    """The vocab (128167) does not divide by TP. Check the pad and the mask."""

    @pytest.mark.parametrize("ws, expected", [(2, 128168), (8, 128168), (16, 128176)])
    def test_padded_vocab_size(self, ws, expected):
        per_rank = math.ceil(128167 / ws)
        assert per_rank * ws == expected

    @pytest.mark.parametrize("ws", [2, 16])
    def test_mask_pad_columns_sharded(self, ws):
        model = src_module("model")

        torch.manual_seed(42)
        vocab = 1001
        per_rank = math.ceil(vocab / ws)
        padded = per_rank * ws
        full = []
        for r in range(ws):
            self_ns = SimpleNamespace(
                vocab_size=vocab,
                padded_vocab_size=padded,
                vocab_size_per_rank=per_rank,
                rank=0,  # The rank tensor must win over this attribute.
            )
            logits = torch.randn(3, per_rank)
            out = model.HunYuanMoEV1ForCausalLM._mask_pad_columns(
                self_ns, logits, torch.tensor([r], dtype=torch.int32)
            )
            full.append(out)
        full = torch.cat(full, dim=-1)
        assert full.shape[-1] == padded
        assert (full[:, :vocab] > torch.finfo(full.dtype).min).all()
        assert (full[:, vocab:] == torch.finfo(full.dtype).min).all()

    def test_mask_uses_the_rank_attribute_without_a_rank_tensor(self):
        model = src_module("model")

        self_ns = SimpleNamespace(
            vocab_size=1001, padded_vocab_size=1008, vocab_size_per_rank=126, rank=7
        )
        out = model.HunYuanMoEV1ForCausalLM._mask_pad_columns(
            self_ns, torch.zeros(2, 126), None
        )
        # Rank 7 holds columns 882..1007: 119 real columns, then 7 pad columns.
        assert (out[:, :119] == 0).all()
        assert (out[:, 119:] == torch.finfo(out.dtype).min).all()

    def test_mask_is_noop_without_padding(self):
        model = src_module("model")

        self_ns = SimpleNamespace(
            vocab_size=1000, padded_vocab_size=1000, vocab_size_per_rank=125
        )
        logits = torch.zeros(2, 125)
        assert (
            model.HunYuanMoEV1ForCausalLM._mask_pad_columns(self_ns, logits, None)
            is logits
        )


class TestHunYuanMoEPagedKVWrite:
    """``write_paged_kv`` is the KV write of the prefill and the decode path."""

    def test_writes_each_head_to_its_slot(self):
        model = src_module("model")

        # 3 blocks of 4 slots, 2 KV heads, head_dim 2.
        k_cache = torch.zeros(3, 2, 4, 2)
        v_cache = torch.zeros(3, 2, 4, 2)
        slots = torch.tensor([5, 10])  # block 1 slot 1, block 2 slot 2
        rows = torch.arange(8, dtype=torch.float32).view(4, 2)  # head-major
        model.write_paged_kv(k_cache, v_cache, rows, rows + 100, slots, 4, 2)
        for head in range(2):
            for t, (blk, pos) in enumerate(((1, 1), (2, 2))):
                row = rows[head * 2 + t]
                torch.testing.assert_close(k_cache[blk, head, pos], row)
                torch.testing.assert_close(v_cache[blk, head, pos], row + 100)
        assert int((k_cache != 0).sum()) == 4 * 2 - 1  # row 0 of head 0 is [0, 1]

    def test_padding_slots_go_to_the_null_block(self):
        """A -1 slot (PAD_SLOT_ID) writes the null block, not the last block."""
        model = src_module("model")

        k_cache = torch.zeros(3, 1, 4, 2)
        v_cache = torch.zeros(3, 1, 4, 2)
        slots = torch.tensor([9, -1, -1])  # one real token, two pad tokens
        rows = torch.tensor([[1.0, 2.0], [7.0, 7.0], [8.0, 8.0]])
        model.write_paged_kv(k_cache, v_cache, rows, rows, slots, 4, 1)
        torch.testing.assert_close(k_cache[2, 0, 1], rows[0])
        # The pad rows land in block 0, the null block. Blocks 1 and 2 hold only
        # the real token.
        assert int((k_cache[1:] != 0).sum()) == 2
        assert (k_cache[2, 0, 2:] == 0).all() and (k_cache[2, 0, 0] == 0).all()
        assert (k_cache[0, 0, 0] != 0).all()

    def test_uses_the_shipped_helper(self):
        """``src/`` imports ``paged_slot_indices`` of vLLM Neuron, not a copy."""
        from vllm_neuron.model import kv_cache

        assert src_module("model").paged_slot_indices is kv_cache.paged_slot_indices
