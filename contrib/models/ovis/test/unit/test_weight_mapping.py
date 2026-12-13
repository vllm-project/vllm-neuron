# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the Ovis text decoder against the pinned checkpoint. CPU only.

The tests read the tensor names and shapes of the pinned checkpoint from its
safetensors header: from the local snapshot in ``OVIS2_CHECKPOINT_DIR`` when it
is set, and from the HuggingFace Hub otherwise (a header read, not a download
of the weights). They check that the mappings name every decoder tensor that
the model uses and nothing else, that the text load skips only the visual
tokenizer tensors and the stored copy of the tied head, and that the shapes
are the ones the model expects at Ovis2-1B.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ovis/test/unit -v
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
    name = "contrib_ovis_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ovis_reference")


@pytest.fixture(scope="module")
def shapes():
    return _reference.checkpoint_tensor_shapes()


@pytest.fixture(scope="module")
def text_config():
    return _local_src.load("config").OvisTextConfig.from_configs(
        _reference.read_config_json()
    )


def _mapped_keys(mappings: dict) -> set[str]:
    keys = set()
    for value in mappings.values():
        keys.update(value if isinstance(value, list) else [value])
    return keys


def test_mappings_cover_the_decoder(shapes, text_config):
    """Every mapped key is in the checkpoint, and every unmapped one is expected."""
    Model = _local_src.load("model").OvisTextForCausalLM
    mappings = Model.build_text_weight_mappings(
        text_config.num_hidden_layers, text_config.tie_word_embeddings
    )
    mapped = _mapped_keys(mappings)
    keys = set(shapes)

    assert not (mapped - keys), (
        f"Mapped keys not in checkpoint: {sorted(mapped - keys)[:5]}"
    )
    unmapped = keys - mapped
    text_unmapped = {k for k in unmapped if k.startswith("llm.")}
    # The head is tied to the embedding. The checkpoint also stores the head.
    assert text_unmapped == {_reference.HF_LM_HEAD_KEY}
    other = unmapped - text_unmapped
    assert other, "Expected the visual tokenizer tensors in the checkpoint."
    assert all(k.startswith(_reference.HF_VISUAL_PREFIXES) for k in other), sorted(
        k for k in other if not k.startswith(_reference.HF_VISUAL_PREFIXES)
    )[:5]
    # Every parameter of one decoder layer has a mapping.
    layer_params = {k.split(".", 3)[-1] for k in mappings if ".layers.0." in k}
    assert layer_params == {
        "self_attn.qkv_proj_weight",
        "self_attn.qkv_proj_bias",
        "self_attn.o_proj_weight",
        "self_attn.input_layernorm.weight",
        "mlp.post_attention_layernorm.weight",
        "mlp.gate_proj_weight",
        "mlp.up_proj_weight",
        "mlp.down_proj_weight",
    }


def test_untied_head_maps_the_stored_head():
    Model = _local_src.load("model").OvisTextForCausalLM
    tied = Model.build_text_weight_mappings(2, True)
    untied = Model.build_text_weight_mappings(2, False)
    assert tied["lm_head.weight"] == f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    assert untied["lm_head.weight"] == _reference.HF_LM_HEAD_KEY


def test_checkpoint_shapes(shapes, text_config):
    """The decoder tensors have the shapes of the config."""
    h, i, v = (
        text_config.hidden_size,
        text_config.intermediate_size,
        text_config.vocab_size,
    )
    q = text_config.num_attention_heads * text_config.head_dim
    kv = text_config.num_key_value_heads * text_config.head_dim
    prefix = _reference.HF_TEXT_PREFIX
    assert shapes[f"{prefix}.embed_tokens.weight"] == (v, h)
    assert shapes[_reference.HF_LM_HEAD_KEY] == (v, h)
    assert shapes[f"{prefix}.norm.weight"] == (h,)
    for layer in range(text_config.num_hidden_layers):
        hf = f"{prefix}.layers.{layer}"
        assert shapes[f"{hf}.self_attn.q_proj.weight"] == (q, h)
        assert shapes[f"{hf}.self_attn.k_proj.weight"] == (kv, h)
        assert shapes[f"{hf}.self_attn.v_proj.weight"] == (kv, h)
        assert shapes[f"{hf}.self_attn.q_proj.bias"] == (q,)
        assert shapes[f"{hf}.self_attn.k_proj.bias"] == (kv,)
        assert shapes[f"{hf}.self_attn.v_proj.bias"] == (kv,)
        assert shapes[f"{hf}.self_attn.o_proj.weight"] == (h, q)
        assert shapes[f"{hf}.mlp.gate_proj.weight"] == (i, h)
        assert shapes[f"{hf}.mlp.up_proj.weight"] == (i, h)
        assert shapes[f"{hf}.mlp.down_proj.weight"] == (h, i)
        assert shapes[f"{hf}.input_layernorm.weight"] == (h,)
        assert shapes[f"{hf}.post_attention_layernorm.weight"] == (h,)
    # No decoder layer beyond the config.
    extra = f"{prefix}.layers.{text_config.num_hidden_layers}.input_layernorm.weight"
    assert extra not in shapes
