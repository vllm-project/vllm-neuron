# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HuggingFace configuration class for Aion Instruct (``aion_instruct``).

transformers 5.17.0 has no ``aion_instruct`` model type. The checkpoint names
its own configuration class (``configuration_aion_instruct.py``) through
``auto_map``, which vLLM runs only with ``--trust-remote-code``. This module
gives a local configuration class with the same fields, the same defaults and
the same per-layer-type RoPE layout. ``register_hf_config`` registers it with
``AutoConfig``. ``AutoConfig`` prefers a registered class from outside the
``transformers`` package over the ``auto_map`` entry, so vLLM parses
``config.json`` with this class and does not run the checkpoint's code.
"""

from transformers import AutoConfig, PretrainedConfig

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"
ATTENTION_LAYER_TYPES = (FULL_ATTENTION, SLIDING_ATTENTION)

#: The RoPE base frequency of a layer type that does not give one.
DEFAULT_ROPE_THETA = 32000.0


def default_rope_parameters() -> dict:
    """Return the RoPE parameters of a config that gives none.

    YaRN (factor 16 over an original 2,048 positions) on the full-attention
    layers and the default RoPE on the sliding-window layers, as in the
    checkpoint's configuration code.
    """
    return {
        FULL_ATTENTION: {
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 2048,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        SLIDING_ATTENTION: {"rope_type": "default"},
    }


def nest_rope_parameters(
    rope_parameters: dict | None,
    layer_types: list[str],
    rope_theta: float = DEFAULT_ROPE_THETA,
) -> dict:
    """Return one RoPE dict for each layer type in ``layer_types``.

    ``None`` gives :func:`default_rope_parameters`. A flat dict (no layer-type
    key) applies to every layer type. A layer type without an entry gets the
    default RoPE. Each entry gets ``rope_theta`` when it has none.

    Example:
        >>> nest_rope_parameters({"rope_type": "default"}, ["full_attention"])
        {'full_attention': {'rope_type': 'default', 'rope_theta': 32000.0}}
    """
    if rope_parameters is None:
        rope_parameters = default_rope_parameters()
    elif set(rope_parameters).isdisjoint(ATTENTION_LAYER_TYPES):
        rope_parameters = dict.fromkeys(ATTENTION_LAYER_TYPES, rope_parameters)
    nested = {}
    for layer_type in sorted(set(layer_types)):
        entry = dict(rope_parameters.get(layer_type) or {"rope_type": "default"})
        entry.setdefault("rope_theta", rope_theta)
        nested[layer_type] = entry
    return nested


class AionInstructHFConfig(PretrainedConfig):
    """Configuration of an Aion Instruct decoder.

    The fields and the defaults match ``configuration_aion_instruct.py`` of
    ``microsoft/Aion-1.0-Instruct-2.3B``. ``layer_types`` gives the attention
    type of each layer, and ``rope_parameters`` maps each layer type in use to
    its RoPE dict.

    Example:
        >>> config = AionInstructHFConfig(
        ...     num_hidden_layers=2,
        ...     layer_types=["sliding_attention", "full_attention"],
        ... )
        >>> config.rope_parameters["full_attention"]["rope_type"]
        'yarn'
    """

    model_type = "aion_instruct"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = DEFAULT_ROPE_THETA

    vocab_size: int = 200029
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 28
    num_attention_heads: int = 24
    num_key_value_heads: int | None = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = True
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    sliding_window: int | None = 2048
    layer_types: list[str] | None = None
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [FULL_ATTENTION] * self.num_hidden_layers
        self.layer_types = list(self.layer_types)
        super().__post_init__(**kwargs)
        self._check_layout()

    def convert_rope_params_to_dict(self, **kwargs):
        """Keep one RoPE dict for each layer type in use.

        A legacy ``rope_scaling`` replaces ``rope_parameters``, and a legacy
        top-level ``rope_theta`` is the base of every entry without one.
        """
        rope_scaling = kwargs.pop("rope_scaling", None)
        rope_theta = kwargs.pop("rope_theta", self.default_theta)
        self.rope_parameters = nest_rope_parameters(
            rope_scaling or self.rope_parameters, self.layer_types, rope_theta
        )
        self.standardize_rope_params()
        return kwargs

    def _check_layout(self) -> None:
        """Refuse a layer layout that the checkpoint's configuration refuses."""
        unknown = sorted(set(self.layer_types) - set(ATTENTION_LAYER_TYPES))
        if unknown:
            raise ValueError(
                f"layer_types entries must be in {ATTENTION_LAYER_TYPES}, got "
                f"{unknown}."
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries, but "
                f"num_hidden_layers is {self.num_hidden_layers}."
            )
        if SLIDING_ATTENTION in self.layer_types and self.sliding_window is None:
            raise ValueError(
                "sliding_window must be set when layer_types contains "
                "sliding-attention layers."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )


def register_hf_config() -> None:
    """Register ``AionInstructHFConfig`` with ``AutoConfig``. Safe to call more than once."""
    AutoConfig.register(
        AionInstructHFConfig.model_type, AionInstructHFConfig, exist_ok=True
    )
