# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Fun-ASR-Nano text decoder.

The HF ``config.json`` of Fun-ASR-Nano is a flat Qwen3 decoder config
(``model_type`` ``qwen3``) with one extra entry, ``audio_encoder_conf``, for
the SenseVoice audio encoder. This folder implements the text decoder and the
``lm_head`` only, so the config reads the decoder fields and ignores the audio
encoder entry.

The dataclass and ``from_configs`` are adapted from ``Qwen3ASRTextConfig`` and
``_from_hf_sub_config`` in ``vllm_neuron/model/qwen3_asr/config.py`` (vLLM
Neuron 0.32.0.1.3.0). The Fun-ASR-Nano decoder has the same fields. This
module adds the checks of the features that the decoder does not implement.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


def _to_dict(obj) -> dict:
    """Return the config as a dict, with the dtype under ``torch_dtype``."""
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        dtype = getattr(obj, "dtype", None) or config_dict.get("torch_dtype")
        if dtype is not None:
            config_dict["torch_dtype"] = dtype
        return config_dict
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(
        f"hf_config type {type(obj)} is not supported. Give a PretrainedConfig, "
        "a dict, or a checkpoint path."
    )


def rope_type_of(config_dict: dict) -> str | None:
    """Return the RoPE type of a config dict, or None when it has none.

    transformers 5 keeps the RoPE settings in ``rope_parameters``. Older
    configs use ``rope_scaling``, with the key ``rope_type`` or ``type``.

    Example:
        >>> rope_type_of({"rope_scaling": None})
        >>> rope_type_of({"rope_parameters": {"rope_type": "default"}})
        'default'
    """
    for key in ("rope_parameters", "rope_scaling"):
        rope = config_dict.get(key)
        if isinstance(rope, dict):
            rope_type = rope.get("rope_type", rope.get("type"))
            if rope_type is not None:
                return rope_type
    return None


@dataclass
class FunASRTextConfig:
    """Text decoder config.

    Fields match the HuggingFace ``Qwen3Config``. Defaults are those of the
    Fun-ASR-Nano-2512 checkpoint, whose decoder has the Qwen3-0.6B geometry:
    28 layers, hidden size 1024, 16 Q heads, 8 KV heads, head_dim 128 and an
    lm_head tied to the embedding.
    """

    attention_bias: bool = False
    head_dim: int | None = 128
    hidden_act: str = "silu"
    hidden_size: int = 1024
    intermediate_size: int = 3072
    max_position_embeddings: int = 40960
    model_type: str = "qwen3"
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = True
    use_sliding_window: bool = False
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
                f"The Fun-ASR text model type is {self.model_type!r}. Only "
                "'qwen3' is supported."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported for the "
                "Fun-ASR text decoder. Use a checkpoint with hidden_act 'silu'."
            )
        if self.attention_bias:
            raise ValueError(
                "attention_bias=True is not supported for the Fun-ASR text "
                "decoder. This model has no bias on Q, K, V and O."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for the Fun-ASR text "
                "decoder. This model implements full attention only."
            )
        if self.rope_scaling not in (None, {}):
            raise ValueError(
                f"rope_scaling {self.rope_scaling} is not supported for the "
                "Fun-ASR text decoder. Only unscaled RoPE is supported."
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
    ) -> "FunASRTextConfig":
        """Build the text decoder config from an HF config.

        Args:
            hf_config: The Fun-ASR-Nano HF config, its dict, or a checkpoint
                path (a directory with ``config.json``, or the file itself).
            neuron_config: The NeuronConfig for the text decoder.

        Raises:
            ValueError: If the config has a feature that this model does not
                implement (see ``__post_init__``), or a RoPE type other than
                ``default``.

        Example:
            >>> cfg = FunASRTextConfig.from_configs({"num_hidden_layers": 2})
            >>> cfg.num_hidden_layers, cfg.hidden_size, cfg.tie_word_embeddings
            (2, 1024, True)
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)

        config_dict = _to_dict(hf_config)
        rope_type = rope_type_of(config_dict)
        if rope_type not in (None, "default"):
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for the Fun-ASR text "
                "decoder. Use a checkpoint with the default RoPE."
            )

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # config.json uses "dtype" or "torch_dtype". A null dtype keeps the
        # bfloat16 default.
        if filtered.get("torch_dtype") is None:
            filtered["torch_dtype"] = config_dict.get("dtype")
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        for key in (
            "tie_word_embeddings",
            "use_sliding_window",
            "attention_bias",
            "head_dim",
        ):
            if filtered.get(key) is None:
                filtered.pop(key, None)
        # The RoPE type is checked above. A default rope_scaling dict carries
        # no scaling.
        filtered["rope_scaling"] = None

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config
        return cls(**filtered)
