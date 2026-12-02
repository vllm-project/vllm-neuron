# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the LLaVA-OneVision contrib model against the pinned checkpoint. CPU only.

These tests check, against the tensor names and shapes of the pinned
checkpoint (its safetensors headers):

1. The text mappings read every language model tensor of the checkpoint
   exactly once (339 of the 765 tensors), and every mapped key exists.
2. The only tensors that no mapping reads are the vision tower, the projector
   and ``image_newline``, which this text-input model does not load.
3. The shapes of the mapped tensors are the shapes that the config gives.

The tests read the headers from ``LLAVA_ONEVISION_CHECKPOINT_PATH``, or from
the Hub metadata of the pinned revision (no download of the weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/llava_onevision/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_llava_onevision_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_utils = _local_src.helper("llava_onevision_test_utils")


@pytest.fixture(scope="module")
def shapes():
    return _utils.checkpoint_tensor_shapes()


@pytest.fixture(scope="module")
def text_config():
    return _local_src.load().LlavaOnevisionTextConfig.from_configs(
        _utils.read_config_json()
    )


def _flatten(values) -> list[str]:
    out: list[str] = []
    for value in values:
        out.extend(value if isinstance(value, list) else [value])
    return out


def test_text_mappings_cover_checkpoint(shapes, text_config):
    """Each language model tensor has exactly one mapping, and each mapping a tensor."""
    model = _local_src.load("model")
    mappings = model.LlavaOnevisionForCausalLM.build_text_weight_mappings(
        text_config.num_hidden_layers, text_config.tie_word_embeddings
    )
    sources = _flatten(mappings.values())
    assert len(sources) == len(set(sources)), "A tensor has two mappings"

    keys = set(shapes)
    assert keys == set(_utils.read_index_keys())
    assert len(keys) == 765
    text_keys = {k for k in keys if k.startswith("language_model.")}
    other_keys = {k for k in keys if k.startswith(_utils.NON_TEXT_PREFIXES)}
    assert keys == text_keys | other_keys, sorted(keys - text_keys - other_keys)
    # 12 tensors per layer, plus the embedding, the final norm and the LM head.
    assert len(text_keys) == 12 * text_config.num_hidden_layers + 3 == 339
    assert set(sources) == text_keys, (
        f"unmapped: {sorted(text_keys - set(sources))[:5]}, "
        f"absent: {sorted(set(sources) - text_keys)[:5]}"
    )


def test_mapped_tensor_shapes(shapes, text_config):
    """The checkpoint shapes of the mapped tensors match the config."""
    c = text_config
    q = c.num_attention_heads * c.head_dim
    kv = c.num_key_value_heads * c.head_dim
    h, i = c.hidden_size, c.intermediate_size
    p = _utils.HF_TEXT_PREFIX
    expected = {
        f"{p}.embed_tokens.weight": (c.vocab_size, h),
        f"{p}.norm.weight": (h,),
        _utils.HF_LM_HEAD_KEY: (c.vocab_size, h),
    }
    for layer in range(c.num_hidden_layers):
        hf = f"{p}.layers.{layer}"
        expected.update(
            {
                f"{hf}.self_attn.q_proj.weight": (q, h),
                f"{hf}.self_attn.k_proj.weight": (kv, h),
                f"{hf}.self_attn.v_proj.weight": (kv, h),
                f"{hf}.self_attn.q_proj.bias": (q,),
                f"{hf}.self_attn.k_proj.bias": (kv,),
                f"{hf}.self_attn.v_proj.bias": (kv,),
                f"{hf}.self_attn.o_proj.weight": (h, q),
                f"{hf}.mlp.gate_proj.weight": (i, h),
                f"{hf}.mlp.up_proj.weight": (i, h),
                f"{hf}.mlp.down_proj.weight": (h, i),
                f"{hf}.input_layernorm.weight": (h,),
                f"{hf}.post_attention_layernorm.weight": (h,),
            }
        )
    assert len(expected) == 339
    for name, shape in expected.items():
        assert shapes[name] == shape, f"{name}: {shapes[name]} != {shape}"
