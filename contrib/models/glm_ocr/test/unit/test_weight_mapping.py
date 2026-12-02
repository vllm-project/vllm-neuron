# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings, weight loaders and RoPE of the GLM-OCR contrib model. CPU only.

These tests check:

1. The weight mappings name the text decoder tensors of the HF
   ``GlmOcrForConditionalGeneration`` that the pinned config builds (the HF
   model's tensor names are the checkpoint keys): every mapped key exists,
   every text decoder and lm_head tensor is mapped, and only the vision
   encoder tensors are left. The multi-token prediction layer after the last
   decoder layer is not mapped.
2. The RoPE column permutation of the QKV loader keeps HF's interleaved RoPE
   attention scores, and the model's RoPE gives HF's cos and sin for text
   positions.
3. The QKV loader gives the same values when the model runner builds it in a
   meta device context, and the gate/up loader splits ``gate_up_proj`` as HF
   does.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/glm_ocr/test/unit -v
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
    name = "contrib_glm_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("glm_ocr_reference")

TP = 8


def _hf_tensor_names(config_dict: dict) -> set[str]:
    """Return the tensor names of the HF model that ``config_dict`` builds."""
    from transformers import GlmOcrForConditionalGeneration

    with torch.device("meta"):
        model = GlmOcrForConditionalGeneration(_reference.hf_config(config_dict))
    return set(model.state_dict().keys())


def test_mappings_cover_pinned_checkpoint():
    """The mappings read every text decoder and lm_head tensor and nothing else."""
    model_module = _local_src.load("model")
    config_dict = _reference.pinned_config_dict()
    num_layers = config_dict["text_config"]["num_hidden_layers"]
    hf_names = _hf_tensor_names(config_dict)

    mappings = model_module.build_text_weight_mappings(num_layers)
    mapped = set()
    for value in mappings.values():
        mapped.update(value if isinstance(value, list) else [value])

    assert not sorted(mapped - hf_names)
    left = hf_names - mapped
    assert left, "The vision encoder tensors are expected to stay unmapped."
    assert all(name.startswith(f"{_reference.HF_VISION_PREFIX}.") for name in left), (
        sorted(n for n in left if not n.startswith(_reference.HF_VISION_PREFIX))
    )
    # 10 tensors in each layer (q, k, v and o, the four norms, gate_up_proj and
    # down_proj), plus the embedding, the final norm and lm_head.
    assert len(mapped) == 10 * num_layers + 3

    mtp = f"{_reference.HF_TEXT_PREFIX}.layers.{num_layers}."
    assert not [key for key in mapped if key.startswith(mtp)]


def test_rope_permutation_keeps_attention_scores():
    """Split-half RoPE on the permuted Q and K gives HF's interleaved RoPE scores."""
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrTextRotaryEmbedding as HFRotary,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import apply_rotary_pos_emb

    weight_loaders = _local_src.load("weight_loaders")
    model_module = _local_src.load("model")
    config_dict = _reference.pinned_config_dict()
    hf_text = _reference.hf_config(config_dict).text_config
    ours = model_module.GlmOcrTextRotaryEmbedding(
        _local_src.load("config").GlmOcrTextConfig.from_configs(config_dict)
    )

    torch.manual_seed(42)
    head_dim, seq_len, num_heads = hf_text.head_dim, 64, 2
    q = torch.randn(1, num_heads, seq_len, head_dim)
    k = torch.randn(1, num_heads, seq_len, head_dim)
    positions = torch.arange(100, 100 + seq_len)

    # HF M-RoPE with the same position in the three sections, as for text.
    hf_cos, hf_sin = HFRotary(hf_text)(q, positions.view(1, 1, -1).expand(3, 1, -1))
    q_hf, k_hf = apply_rotary_pos_emb(q, k, hf_cos, hf_sin)
    scores_hf = q_hf @ k_hf.transpose(-1, -2)

    # The model's RoPE gives each HF frequency once.
    cos, sin = ours(positions, dtype=torch.float32)
    assert cos.shape == (seq_len, head_dim // 2)
    torch.testing.assert_close(cos, hf_cos[0, :, 0::2], rtol=0, atol=0)
    torch.testing.assert_close(sin, hf_sin[0, :, 0::2], rtol=0, atol=0)

    # Split-half RoPE, as the kernels apply it, on the permuted columns.
    perm = weight_loaders.rope_interleave_to_half_perm(head_dim)
    assert perm.tolist()[:4] == [0, 2, 4, 6]
    cos_full, sin_full = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)

    def rotate_half(x):
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    q_p, k_p = q[..., perm], k[..., perm]
    q_ours = q_p * cos_full + rotate_half(q_p) * sin_full
    k_ours = k_p * cos_full + rotate_half(k_p) * sin_full
    torch.testing.assert_close(q_ours, q_hf[..., perm], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        q_ours @ k_ours.transpose(-1, -2), scores_hf, rtol=1e-4, atol=1e-4
    )


def _slices(tmp_path, tensors: dict[str, torch.Tensor]):
    """Save ``tensors`` to a safetensors file and return the open file and its slices.

    The loaders read checkpoint tensors through safetensors slices, as in the
    weight load.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = str(tmp_path / "tensors.safetensors")
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)
    handle = safe_open(path, framework="pt", device="cpu")
    return handle, [handle.get_slice(name) for name in tensors]


def test_qkv_loader_built_on_meta_matches_cpu(tmp_path):
    """The QKV loader built under ``torch.device("meta")`` loads real CPU values."""
    weight_loaders = _local_src.load("weight_loaders")
    text = _reference.pinned_config_dict()["text_config"]
    head_dim = text["head_dim"]
    q_size = text["num_attention_heads"] // TP * head_dim
    kv_size = text["num_key_value_heads"] // TP * head_dim
    kwargs = dict(q_size=q_size, kv_size=kv_size, head_dim=head_dim, num_shards=TP)
    cpu_loader = weight_loaders.permuted_fused_qkv_weight_loader(**kwargs)
    with torch.device("meta"):
        meta_loader = weight_loaders.permuted_fused_qkv_weight_loader(**kwargs)

    torch.manual_seed(0)
    hidden = 64
    w_q = torch.randn(text["num_attention_heads"] * head_dim, hidden)
    w_k = torch.randn(text["num_key_value_heads"] * head_dim, hidden)
    w_v = torch.randn(text["num_key_value_heads"] * head_dim, hidden)
    w_q, w_k, w_v = (w.to(torch.bfloat16) for w in (w_q, w_k, w_v))
    handle, slices = _slices(tmp_path, {"q": w_q, "k": w_k, "v": w_v})
    perm = weight_loaders.rope_interleave_to_half_perm(head_dim)
    for rank in range(TP):
        expected = cpu_loader.load(slices, rank)
        fused = meta_loader.load(slices, rank)
        assert fused.device.type == "cpu", f"rank {rank}"
        assert torch.equal(fused, expected), f"rank {rank}"
        assert fused.shape == (hidden, q_size + 2 * kv_size)
        # The V columns are not permuted; the Q columns are, per head.
        v_rows = w_v[rank * kv_size : (rank + 1) * kv_size]
        assert torch.equal(fused[:, q_size + kv_size :], v_rows.T)
        q_rows = w_q[rank * q_size : (rank + 1) * q_size].view(-1, head_dim, hidden)
        q_expected = q_rows[:, perm].reshape(q_size, hidden).T
        assert torch.equal(fused[:, :q_size], q_expected)
        k_rows = w_k[rank * kv_size : (rank + 1) * kv_size].view(-1, head_dim, hidden)
        k_expected = k_rows[:, perm].reshape(kv_size, hidden).T
        assert torch.equal(fused[:, q_size : q_size + kv_size], k_expected)
    del handle


def test_gate_up_loader_splits_like_hf(tmp_path):
    """The gate/up loader gives HF's ``chunk(2)`` halves of ``gate_up_proj``."""
    weight_loaders = _local_src.load("weight_loaders")
    inter, hidden = 8 * 16, 32
    per_rank = inter // TP
    torch.manual_seed(0)
    gate_up = torch.randn(2 * inter, hidden).to(torch.bfloat16)
    gate_loader = weight_loaders.gate_up_split_weight_loader(inter, per_rank, "gate")
    up_loader = weight_loaders.gate_up_split_weight_loader(inter, per_rank, "up")
    handle, slices = _slices(tmp_path, {"gate_up": gate_up})
    gates = [gate_loader.load(slices, rank) for rank in range(TP)]
    ups = [up_loader.load(slices, rank) for rank in range(TP)]
    ref_gate, ref_up = gate_up.chunk(2, dim=0)
    assert torch.equal(torch.cat(gates, dim=1), ref_gate.T)
    assert torch.equal(torch.cat(ups, dim=1), ref_up.T)
    del handle
    with pytest.raises(ValueError, match="part"):
        weight_loaders.gate_up_split_weight_loader(inter, per_rank, "down")
