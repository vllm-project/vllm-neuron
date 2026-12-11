# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component checks of the ERNIE 4.5 VL MoE text decoder. CPU only.

Each test builds one component of ``src/model.py`` from the tiny random
checkpoint of ``test/ernie4_5_vl_reference.py`` (the head geometry of the
28B checkpoint, 3 layers, 8 text and 8 vision experts) and compares it with
the text math of the checkpoint's remote code, three ways: the FP32
reference is the baseline, the BF16 reference is the expected result and the
component in BF16 is the actual result (``assert_close_three_way`` at its
default thresholds).

The MLP and MoE tests emulate the TP ranks in one process: they build the
module of each rank, run it and add the partial sums, which is what the
all-reduce of the decoder layer returns. The MoE runs at TP 1, at TP 4 (the
tested degree: 2 whole experts of each modality per rank) and at TP 16 (two
ranks share each expert). Every fourth token is an image patch token, so the
vision router and the vision experts contribute as well.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")
_model = _local_src.load("model")

SEQ_LEN = 48
BLOCK_SIZE = 16
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny checkpoint, its config and its tensors."""
    path = _reference.save_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_ernie")))
    cfg = _local_src.load("config").Ernie4_5_VLMoeConfig.from_configs(
        f"{path}/config.json"
    )
    from safetensors.torch import load_file

    tensors = load_file(f"{path}/model.safetensors")
    return path, cfg, tensors


@pytest.fixture(scope="module")
def token_ids(tiny):
    """Seeded text token ids. Every fourth token is the image patch token."""
    _, cfg, _ = tiny
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(3, cfg.vocab_size, (SEQ_LEN,), generator=g)
    ids[ids == cfg.im_patch_id] = 3
    ids[::4] = cfg.im_patch_id
    return ids


def _hidden(tiny, token_ids, norm_key):
    _, cfg, tensors = tiny
    x = tensors["model.embed_tokens.weight"][token_ids]
    return _reference.rms_norm(x, tensors[norm_key], cfg.rms_norm_eps)


def test_attention_prefill(tiny, token_ids):
    """Replicated attention of layer 0 matches the interleaved 3D RoPE math.

    The slot mapping ends with padding slots (-1). They write the null block
    and leave the blocks of the sequence untouched.
    """
    path, cfg, tensors = tiny
    p = "model.layers.0"
    x = _hidden(tiny, token_ids, f"{p}.input_layernorm.weight")
    w = [tensors[f"{p}.self_attn.{n}_proj.weight"] for n in "qkvo"]
    args = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.rope_theta,
        20,  # freq_allocation of the remote config
    )
    baseline = _reference.hf_attention(x.float(), *[t.float() for t in w], *args)
    expected = _reference.hf_attention(x, *w, *args)

    with _reference.mocked_tp_group(_model, 0, 4):
        attn = _model.Ernie4_5_VLMoeAttention(cfg, layer_idx=0)
    mappings = {
        "qkv_proj_weight": [f"{p}.self_attn.{n}_proj.weight" for n in "qkv"],
        "o_proj_weight": f"{p}.self_attn.o_proj.weight",
    }
    state = SafetensorsCheckpoint(path, None).load_sharded(0, 4, attn, mappings, CPU)
    attn.load_state_dict(state.state_dict, strict=True, assign=True)

    pad = 4
    num_blocks = SEQ_LEN // BLOCK_SIZE + 2
    shape = (num_blocks, cfg.num_key_value_heads, BLOCK_SIZE, cfg.head_dim)
    attn.k_cache = torch.zeros(shape, dtype=cfg.torch_dtype)
    attn.v_cache = torch.zeros(shape, dtype=cfg.torch_dtype)
    # Block 0 is the null block. The sequence uses blocks 1 to 3, and the
    # last block stays free.
    slot_mapping = torch.cat(
        [torch.arange(SEQ_LEN) + BLOCK_SIZE, torch.full((pad,), -1)]
    )
    metadata = {
        "layers.0.self_attn": {
            "max_query_len": SEQ_LEN + pad,
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(1, num_blocks - 1).unsqueeze(0),
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }
    x_pad = torch.cat([x, x[:pad]])
    positions = torch.cat([torch.arange(SEQ_LEN), torch.zeros(pad, dtype=torch.long)])
    rope = _model.Ernie4_5_VLMoeRotaryEmbedding(cfg)(
        positions, device=CPU, dtype=cfg.torch_dtype
    )
    with torch.no_grad():
        actual = attn.forward_prefill(x_pad, positions, rope, metadata)[:SEQ_LEN]

    assert_close_three_way(
        baseline=baseline.float(),
        expected=expected.float(),
        actual=actual.float(),
        name="attn_prefill/layer0",
    )
    # The padding slots did not write the free last block.
    assert torch.count_nonzero(attn.k_cache[-1]) == 0
    assert torch.count_nonzero(attn.v_cache[-1]) == 0
    assert torch.count_nonzero(attn.k_cache[1 : SEQ_LEN // BLOCK_SIZE + 1]) > 0


def test_dense_mlp_tp4(tiny, token_ids):
    """The 4 partial sums of the dense MLP of layer 0 match the HF MLP."""
    path, cfg, tensors = tiny
    p = "model.layers.0"
    x = _hidden(tiny, token_ids, f"{p}.post_attention_layernorm.weight")
    w = [tensors[f"{p}.mlp.{n}_proj.weight"] for n in ("gate", "up", "down")]
    baseline = _reference.hf_mlp(x.float(), *[t.float() for t in w])
    expected = _reference.hf_mlp(x, *w)

    ckpt = SafetensorsCheckpoint(path, None)
    mappings = {
        f"{n}_proj_weight": f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up", "down")
    }
    actual = _reference.run_tp_sum(
        _model,
        build_fn=lambda: _model.Ernie4_5_VLMoeMLP(cfg, cfg.intermediate_size),
        load_fn=lambda m, r: ckpt.load_sharded(r, 4, m, mappings, CPU).state_dict,
        forward_fn=lambda m, r: m(x),
        world_size=4,
    )
    assert_close_three_way(
        baseline=baseline.float(),
        expected=expected.float(),
        actual=actual.to(cfg.torch_dtype).float(),
        name="dense_mlp/layer0/tp4",
    )


def _moe_mappings(moe, prefix: str) -> dict:
    mappings = {
        "text_router.weight": f"{prefix}.gate.weight",
        "vision_router.weight": f"{prefix}.gate.weight_1",
        "text_router.e_score_correction_bias": (
            f"{prefix}.moe_statics.e_score_correction_bias"
        ),
        "vision_router.e_score_correction_bias": (
            f"{prefix}.moe_statics.e_score_correction_bias"
        ),
    }
    for set_name in ("text_experts", "vision_experts"):
        experts = getattr(moe, set_name)
        for j, e in enumerate(experts.checkpoint_expert_ids()):
            for proj in ("gate", "up", "down"):
                mappings[f"{set_name}.{proj}_proj.{j}"] = (
                    f"{prefix}.experts.{e}.{proj}_proj.weight"
                )
    for proj in ("gate", "up", "down"):
        mappings[f"shared_experts.{proj}_proj_weight"] = (
            f"{prefix}.shared_experts.{proj}_proj.weight"
        )
    return mappings


@pytest.mark.parametrize("world_size", [1, 4, 16])
def test_moe(tiny, token_ids, world_size):
    """The partial sums of the MoE of layer 1 match the HF MoE."""
    path, cfg, tensors = tiny
    p = "model.layers.1.mlp"
    x = _hidden(tiny, token_ids, "model.layers.1.post_attention_layernorm.weight")
    is_vision = token_ids == cfg.im_patch_id
    n_text, n_vision = cfg.moe_num_experts

    def _ref(dtype):
        experts = [
            tuple(
                tensors[f"{p}.experts.{e}.{n}_proj.weight"].to(dtype)
                for n in ("gate", "up", "down")
            )
            for e in range(n_text + n_vision)
        ]
        shared = tuple(
            tensors[f"{p}.shared_experts.{n}_proj.weight"].to(dtype)
            for n in ("gate", "up", "down")
        )
        return _reference.hf_moe(
            x.to(dtype),
            is_vision,
            tensors[f"{p}.gate.weight"],
            tensors[f"{p}.gate.weight_1"],
            tensors[f"{p}.moe_statics.e_score_correction_bias"],
            experts,
            n_text,
            shared,
            cfg.moe_k,
        )

    baseline = _ref(torch.float32)
    expected = _ref(cfg.torch_dtype)

    ckpt = SafetensorsCheckpoint(path, None)
    actual = _reference.run_tp_sum(
        _model,
        build_fn=lambda: _model.Ernie4_5_VLMoeMoE(cfg),
        load_fn=lambda m, r: ckpt.load_sharded(
            r, world_size, m, _moe_mappings(m, p), CPU
        ).state_dict,
        forward_fn=lambda m, r: m(x, token_ids, torch.tensor([r], dtype=torch.int32)),
        world_size=world_size,
    )
    assert_close_three_way(
        baseline=baseline.float(),
        expected=expected.float(),
        actual=actual.to(cfg.torch_dtype).float(),
        name=f"moe/layer1/tp{world_size}",
    )


def test_checkpoint_mappings_cover_text_weights_tp4(tiny):
    """At TP 4 the four ranks map every text weight, and no vision weight.

    Each rank maps its 2 text and 2 vision experts of each MoE layer. The
    tiny vLLM test (``test_tiny_vllm_cpu.py``) loads these mappings on 4 real
    TP ranks.
    """
    _, cfg, tensors = tiny
    text_keys = {k for k in tensors if not k.startswith("vision_model.")}
    mapped = set()
    for rank in range(4):
        with _reference.mocked_tp_group(_model, rank, 4):
            model = _model.Ernie4_5_VLMoeForCausalLM(cfg)
        mappings = model.checkpoint_mappings()
        assert set(mappings) == {name for name, _ in model.named_parameters()}
        for value in mappings.values():
            mapped.update([value] if isinstance(value, str) else value)
        for layer in (1, 2):
            moe = model.model.layers[layer].mlp
            assert moe.text_experts.checkpoint_expert_ids() == [2 * rank, 2 * rank + 1]
            assert moe.vision_experts.checkpoint_expert_ids() == [
                8 + 2 * rank,
                9 + 2 * rank,
            ]
        assert model.model.layers[1].mlp.text_router.weight.dtype == torch.float32
    assert mapped == text_keys
