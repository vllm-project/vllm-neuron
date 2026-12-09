# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""A CPU reference of the Aion Instruct decoder, built from transformers classes.

Load this module through ``_local_src.helper("aion_instruct_reference")``.

transformers 5.17.0 has no ``aion_instruct`` model. The checkpoint's
``modeling_aion_instruct.py`` is the Qwen3 decoder of transformers
(``modeling_qwen3``: the same RMSNorm, the same MLP, the same attention with a
per-head QK RMSNorm before RoPE and a window on the ``sliding_attention``
layers, the same masks and cache) with one change: the model keeps one RoPE
for each layer type and gives each layer the cos and sin of its type. This
module rebuilds that model from the transformers Qwen3 classes, so the CPU
tests compare with the HF math without running the checkpoint's code.
``test/unit/test_reference.py`` compares this reference with the checkpoint's
own classes when a local snapshot is given.

The reference takes the Aion Instruct ``config.json`` layout (a
``rope_parameters`` dict for each layer type) and loads the checkpoint tensor
names as they are.
"""

import json
import os

import torch
import torch.nn as nn


def qwen3_config(aion_config: dict, rope_parameters: dict | None = None):
    """Return the ``Qwen3Config`` of an Aion Instruct config dict.

    ``rope_parameters`` is the RoPE dict of the config; it defaults to the
    dict of the full-attention layers, or the only dict.
    """
    from transformers import Qwen3Config

    rope = aion_config["rope_parameters"]
    if rope_parameters is None:
        rope_parameters = rope.get("full_attention") or next(iter(rope.values()))
    keys = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "max_position_embeddings",
        "rms_norm_eps",
        "tie_word_embeddings",
        "attention_bias",
        "attention_dropout",
        "sliding_window",
        "layer_types",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    )
    kwargs = {k: aion_config[k] for k in keys if k in aion_config}
    config = Qwen3Config(
        **kwargs,
        use_sliding_window=True,
        rope_parameters=dict(rope_parameters),
    )
    config._attn_implementation = "eager"
    return config


def rotary_embeddings(aion_config: dict) -> nn.ModuleDict:
    """Return a ``Qwen3RotaryEmbedding`` for each layer type of the config."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    return nn.ModuleDict(
        {
            layer_type: Qwen3RotaryEmbedding(qwen3_config(aion_config, params))
            for layer_type, params in sorted(aion_config["rope_parameters"].items())
        }
    )


class RopeByLayerType(nn.Module):
    """Return ``{layer_type: (cos, sin)}`` for every layer type."""

    def __init__(self, aion_config: dict):
        super().__init__()
        self.by_type = rotary_embeddings(aion_config)

    def forward(self, x, position_ids):
        return {t: rope(x, position_ids) for t, rope in self.by_type.items()}


def decoder_layer_class():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    class DecoderLayer(Qwen3DecoderLayer):
        """A Qwen3 decoder layer that takes the cos and sin of its layer type."""

        def __init__(self, config, layer_idx: int):
            super().__init__(config, layer_idx)
            self.layer_type = config.layer_types[layer_idx]

        def forward(self, hidden_states, *args, position_embeddings=None, **kwargs):
            return super().forward(
                hidden_states,
                *args,
                position_embeddings=position_embeddings[self.layer_type],
                **kwargs,
            )

    return DecoderLayer


def build_reference(aion_config: dict) -> nn.Module:
    """Return the reference causal LM of ``aion_config``, with random weights."""
    from transformers import Qwen3ForCausalLM

    config = qwen3_config(aion_config)
    model = Qwen3ForCausalLM(config)
    layer_class = decoder_layer_class()
    model.model.layers = nn.ModuleList(
        [layer_class(config, i) for i in range(config.num_hidden_layers)]
    )
    model.model.rotary_emb = RopeByLayerType(aion_config)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.eval()


def load_reference(model_dir: str, dtype: torch.dtype) -> nn.Module:
    """Return the reference with the weights of a local checkpoint, in ``dtype``."""
    from safetensors.torch import load_file

    with open(os.path.join(model_dir, "config.json")) as f:
        aion_config = json.load(f)
    model = build_reference(aion_config)
    state = load_file(os.path.join(model_dir, "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = (
        {"lm_head.weight"} if aion_config["tie_word_embeddings"] else set()
    )
    assert set(missing) <= allowed_missing, f"missing tensors: {missing}"
    assert not unexpected, f"unexpected tensors: {unexpected}"
    return model.to(dtype).eval()
