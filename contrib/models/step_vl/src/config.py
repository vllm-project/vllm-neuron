# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Step3-VL text decoder.

The HF checkpoint nests the text decoder config under ``text_config``. The
decoder is a dense Qwen3 decoder (``model_type`` ``qwen3``). This folder
implements the text decoder and the ``lm_head`` only. The vision encoder, the
two downsamplers and the projector are not implemented.

The top-level config is remote code (``configuration_step_vl.py``), so this
module reads every field from a dict, a ``PretrainedConfig`` or a checkpoint
path, and does not import the remote class.

The dataclass is adapted from ``Qwen3ASRTextConfig`` in
``vllm_neuron/model/qwen3_asr/config.py`` (vLLM Neuron 0.32.0.1.3.0), which
has the same fields.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        dtype = getattr(obj, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def select_text_config(hf_config):
    """Return the text decoder sub-config of a top-level or a text config."""
    text = _get(hf_config, "text_config")
    if text is not None:
        return text
    # A flat config already holds the text decoder fields.
    return hf_config


def rope_type_of(config_dict: dict) -> str | None:
    """Return the RoPE type of a text config dict, or None when it has none.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. Older
    configs use ``rope_scaling``, with the key ``rope_type`` or ``type``.
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
            if rope_type is not None:
                return rope_type
    return None


@dataclass
class StepVLTextConfig:
    """Text decoder config.

    Fields match the HuggingFace ``Qwen3Config``. Defaults are those of the
    Step3-VL-10B checkpoint.
    """

    attention_bias: bool = False
    head_dim: int | None = 128
    hidden_act: str = "silu"
    hidden_size: int = 4096
    intermediate_size: int = 12288
    max_position_embeddings: int = 65536
    model_type: str = "qwen3"
    num_attention_heads: int = 32
    num_hidden_layers: int = 36
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    use_sliding_window: bool = False
    layer_types: list[str] | None = None
    vocab_size: int = 151936
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.model_type != "qwen3":
            raise ValueError(
                f"The Step3-VL text model type is {self.model_type!r}. Only "
                "'qwen3' is supported."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the "
                "Step3-VL text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported for the Step3-VL text "
                "decoder. This model has no bias on Q, K, V and O."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=True is not supported for the Step3-VL text "
                "decoder. This model loads the separate lm_head.weight tensor."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for the Step3-VL text "
                "decoder. This model implements full attention only."
            )
        if self.layer_types is not None and any(
            t != "full_attention" for t in self.layer_types
        ):
            raise ValueError(
                f"layer_types {sorted(set(self.layer_types))} is not supported "
                "for the Step3-VL text decoder. This model implements "
                "full_attention layers only."
            )
        if self.rope_scaling not in (None, {}):
            raise ValueError(
                f"rope_scaling {self.rope_scaling} is not supported for the "
                "Step3-VL text decoder. Only unscaled RoPE is supported."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "StepVLTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The top-level Step3-VL config, its text config, a dict
                of one of them, or a checkpoint path.
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), a RoPE type other than
                ``default``, or no ``rope_theta``.

        Example:
            >>> cfg = StepVLTextConfig.from_configs("/path/to/Step3-VL-10B")  # doctest: +SKIP
            >>> cfg.num_hidden_layers  # doctest: +SKIP
            36
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        top_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        text_dict = _to_dict(select_text_config(hf_config))
        rope_type = rope_type_of(text_dict)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for the Step3-VL text "
                "decoder. Use a checkpoint with the default RoPE."
            )

        # transformers 5 writes rope_theta=None next to rope_parameters. Drop
        # the empty key, so that the theta of rope_parameters is used.
        if text_dict.get("rope_theta") is None:
            text_dict.pop("rope_theta", None)
        config_dict = hoist_rope_parameters(text_dict)
        if config_dict.get("rope_theta") is None:
            raise ValueError(
                "The Step3-VL text config has no rope_theta. Add rope_theta to "
                "text_config in config.json."
            )
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "dtype" or "torch_dtype". A null dtype falls back to
        # the dtype of the top-level config, then to the bfloat16 default.
        if filtered.get("torch_dtype") is None:
            filtered["torch_dtype"] = config_dict.get("dtype") or top_dtype
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(
                torch, filtered["torch_dtype"].replace("torch.", "")
            )
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in (
            "tie_word_embeddings",
            "use_sliding_window",
            "attention_bias",
            "head_dim",
            "layer_types",
        ):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        # The RoPE type is checked above. A default rope_scaling dict carries
        # no scaling.
        filtered["rope_scaling"] = None

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
