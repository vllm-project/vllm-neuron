# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HuggingFace configuration class for Spark2.5.

The checkpoint has ``model_type: "spark2_5"``, which transformers does not
include. The checkpoint supplies ``configuration_spark.py`` through
``auto_map``. With transformers 5.17.0, that class does not load:
``PreTrainedConfig`` adds a top-level ``rope_theta`` to the per-layer-type
``rope_parameters`` dict of the checkpoint, and ``validate_rope`` then reads
that float as a layer-type dict::

    AttributeError: 'float' object has no attribute 'get'

This module gives a local configuration class with the same fields. It keeps
``rope_parameters`` as one dict for each layer type, as the transformers
Gemma 3 configuration does. ``register_hf_config`` registers the class with
``AutoConfig``. A registered class outside the ``transformers`` package wins
over the checkpoint's ``auto_map``, so vLLM parses ``config.json`` with this
class with or without ``--trust-remote-code``.
"""

from typing import Any

from transformers import AutoConfig, PretrainedConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"
LAYER_TYPES = (SLIDING_ATTENTION, FULL_ATTENTION)

# The defaults of the checkpoint's configuration code for a layer type
# without an entry.
DEFAULT_ROPE_THETA = 10000.0
DEFAULT_PARTIAL_ROTARY_FACTOR = 1.0


class Spark2_5HFConfig(PretrainedConfig):
    """Configuration of a Spark2.5 decoder.

    The fields and the defaults match ``configuration_spark.py`` of
    ``XHToken/Spark-X2.5-4B``. ``rope_parameters`` maps each layer type to a
    dict with ``rope_type``, ``rope_theta`` and ``partial_rotary_factor``.

    Example:
        >>> config = Spark2_5HFConfig(
        ...     layer_types=["sliding_attention", "full_attention"],
        ...     num_hidden_layers=2,
        ...     rope_parameters={"full_attention": {"rope_theta": 5e6}},
        ... )
        >>> config.get_rope_theta("full_attention")
        5000000.0
        >>> config.get_partial_rotary_factor("sliding_attention")
        1.0
    """

    model_type = "spark2_5"
    keys_to_ignore_at_inference = ["past_key_values"]  # noqa: RUF012

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        hidden_act: str = "gelu",
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        mlp_bias: bool = False,
        head_dim: int | None = None,
        headwise_attn_output_gate: bool = False,
        gate_attn_act_mode: str = "sigmoid",
        sliding_window: int | None = None,
        layer_types: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible "
                f"by num_key_value_heads ({num_key_value_heads})."
            )
        if layer_types is None:
            layer_types = [FULL_ATTENTION] * num_hidden_layers
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries, but "
                f"num_hidden_layers is {num_hidden_layers}."
            )

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.head_dim = (
            head_dim if head_dim is not None else hidden_size // num_attention_heads
        )
        self.headwise_attn_output_gate = headwise_attn_output_gate
        self.gate_attn_act_mode = gate_attn_act_mode
        self.sliding_window = sliding_window
        self.layer_types = list(layer_types)
        self.rope_parameters = rope_parameters

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def convert_rope_params_to_dict(self, **kwargs):
        """Keep one RoPE dict for each layer type.

        A flat dict, or a legacy top-level ``rope_theta``, applies to both
        layer types. A layer type without a value gets the defaults of the
        checkpoint's configuration code.
        """
        rope_scaling = kwargs.pop("rope_scaling", None)
        rope_theta = kwargs.pop("rope_theta", None)
        params = dict(rope_scaling or self.rope_parameters or {})
        if params and set(params).isdisjoint(LAYER_TYPES):
            params = {layer_type: dict(params) for layer_type in LAYER_TYPES}
        nested = {}
        for layer_type in LAYER_TYPES:
            entry = dict(params.get(layer_type) or {})
            entry.setdefault("rope_type", entry.pop("type", "default"))
            entry.setdefault(
                "rope_theta", DEFAULT_ROPE_THETA if rope_theta is None else rope_theta
            )
            entry.setdefault("partial_rotary_factor", DEFAULT_PARTIAL_ROTARY_FACTOR)
            nested[layer_type] = entry
        self.rope_parameters = nested
        self.standardize_rope_params()
        return kwargs

    def get_rope_theta(self, layer_type: str) -> float:
        """Return the RoPE base frequency of one layer type."""
        params = self.rope_parameters.get(layer_type) or {}
        return float(params.get("rope_theta", DEFAULT_ROPE_THETA))

    def get_partial_rotary_factor(self, layer_type: str) -> float:
        """Return the rotated fraction of each head of one layer type."""
        params = self.rope_parameters.get(layer_type) or {}
        return float(params.get("partial_rotary_factor", DEFAULT_PARTIAL_ROTARY_FACTOR))


def register_hf_config() -> None:
    """Register ``Spark2_5HFConfig`` with ``AutoConfig``. Safe to call more than once."""
    AutoConfig.register(Spark2_5HFConfig.model_type, Spark2_5HFConfig, exist_ok=True)
