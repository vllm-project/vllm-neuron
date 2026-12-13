# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the Ovis2 text decoder.

An Ovis2 checkpoint's ``config.json`` holds the decoder config in
``llm_config`` (a Qwen2 config) and the visual tokenizer config in
``visual_tokenizer_config``. vLLM's own ``OvisConfig`` copies ``llm_config`` to
``text_config``. ``OvisTextConfig.from_configs`` accepts either form and reads
the decoder fields only: this folder implements the text path of the model,
not the visual tokenizer.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

# The NKI QKV, decode attention and MLP kernels need a hidden size that is a
# multiple of 128, and the decode MLP kernel at LNC 2 shards H // 128 over two
# cores. Ovis2-1B has a hidden size of 896, so the kernel inputs are padded to
# the next multiple of 256 (1024). The residual stream keeps the real size.
KERNEL_HIDDEN_ALIGN = 256

# The decoder types that this folder implements. Every Ovis2 checkpoint has a
# Qwen2 decoder. Older Ovis checkpoints use other decoders (for example Gemma2
# or Llama), which this folder does not implement.
SUPPORTED_TEXT_MODEL_TYPES = ("qwen2",)


def _get(obj, key, default=None):
    """Read a field from a config that is a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    """Return a plain dict for a dict or a PretrainedConfig."""
    if isinstance(obj, PretrainedConfig):
        config_dict = obj.to_dict()
        torch_dtype = getattr(obj, "torch_dtype", None)
        if torch_dtype is not None:
            config_dict["torch_dtype"] = torch_dtype
        return config_dict
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Unsupported config type: {type(obj)}")


def _read_config_json(path) -> dict:
    """Read ``config.json`` from a checkpoint directory or a file path."""
    path = os.fspath(path)
    if os.path.isdir(path):
        path = os.path.join(path, "config.json")
    with open(path) as f:
        return json.load(f)


def text_config_of(hf_config) -> dict:
    """Return the decoder config of an Ovis config as a plain dict.

    Args:
        hf_config: vLLM's ``OvisConfig`` (``text_config``), a PretrainedConfig
            or dict with ``llm_config`` (the layout of ``config.json``), a
            ``config.json`` path, or a checkpoint directory.

    Raises:
        ValueError: If the config has no decoder config.

    Example:
        >>> text_config_of({"llm_config": {"model_type": "qwen2"}})["model_type"]
        'qwen2'
    """
    if isinstance(hf_config, (str, bytes, os.PathLike)):
        hf_config = _read_config_json(hf_config)
    if not isinstance(hf_config, (dict, PretrainedConfig)):
        raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")
    text = _get(hf_config, "text_config") or _get(hf_config, "llm_config")
    if text is None:
        raise ValueError(
            "The Ovis config has no text_config or llm_config. Use an Ovis2 "
            "checkpoint config."
        )
    return _to_dict(text)


@dataclass
class OvisTextConfig:
    """Qwen2 decoder config of an Ovis2 checkpoint.

    The defaults are the values of Ovis2-1B. ``padded_hidden_size`` is the
    hidden size at the kernel inputs. The residual stream keeps
    ``hidden_size``.
    """

    hidden_act: str = "silu"
    hidden_size: int = 896
    intermediate_size: int = 4864
    max_position_embeddings: int = 32768
    model_type: str = "qwen2"
    num_attention_heads: int = 14
    num_hidden_layers: int = 24
    num_key_value_heads: int = 2
    head_dim: int | None = None
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = True
    vocab_size: int = 151936
    torch_dtype: torch.dtype = torch.bfloat16
    padded_hidden_size: int | None = None

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.model_type not in SUPPORTED_TEXT_MODEL_TYPES:
            raise ValueError(
                f"The Ovis decoder type {self.model_type!r} is not supported. "
                f"Use an Ovis2 checkpoint, whose decoder is "
                f"{SUPPORTED_TEXT_MODEL_TYPES}."
            )
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.padded_hidden_size is None:
            self.padded_hidden_size = (
                -(-self.hidden_size // KERNEL_HIDDEN_ALIGN) * KERNEL_HIDDEN_ALIGN
            )
        if self.padded_hidden_size < self.hidden_size:
            raise ValueError(
                f"padded_hidden_size ({self.padded_hidden_size}) is smaller than "
                f"hidden_size ({self.hidden_size}). Set a value that is equal to "
                f"or larger than hidden_size."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"Activation {self.hidden_act!r} is not supported for the Ovis "
                f"decoder. Use a checkpoint with hidden_act 'silu'."
            )
        # transformers >= 5 can give a "default" rope_scaling dict. That is
        # plain RoPE, so accept it.
        rope_type = None
        if isinstance(self.rope_scaling, dict):
            rope_type = self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type")
            )
        if self.rope_scaling and rope_type not in (None, "default"):
            raise ValueError(
                f"rope_scaling {self.rope_scaling!r} is not supported for the Ovis "
                f"decoder. Use a checkpoint without rope_scaling."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window is not supported for the Ovis decoder. Use "
                "a checkpoint with use_sliding_window set to false."
            )

    @classmethod
    def from_configs(
        cls, hf_config, neuron_config: NeuronConfig | None = None
    ) -> "OvisTextConfig":
        """Build the decoder config from an Ovis config and the neuron config.

        Args:
            hf_config: Any form that ``text_config_of`` accepts.
            neuron_config: The neuron config of the text decoder.

        Returns:
            The OvisTextConfig.

        Example:
            >>> cfg = OvisTextConfig.from_configs("/path/to/Ovis2-1B")  # doctest: +SKIP
            >>> cfg.padded_hidden_size  # doctest: +SKIP
            1024
        """
        config_dict = hoist_rope_parameters(text_config_of(hf_config))
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in config_dict.items() if k in field_names}

        # A null dtype must not replace the bfloat16 default.
        if filtered.get("torch_dtype") is None and config_dict.get("dtype"):
            filtered["torch_dtype"] = config_dict["dtype"]
        if filtered.get("torch_dtype") is None:
            filtered.pop("torch_dtype", None)
        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])
        if filtered.get("torch_dtype") not in (None, torch.bfloat16):
            # The model runs in bfloat16, the dtype of the Ovis2 checkpoints.
            filtered["torch_dtype"] = torch.bfloat16
        if filtered.get("use_sliding_window") is None:
            filtered.pop("use_sliding_window", None)

        filtered["neuron_config"] = neuron_config
        return cls(**filtered)


def check_tp_degree(config: OvisTextConfig, tp_size: int) -> None:
    """Reject a TP degree that does not divide the decoder.

    The Q heads, the MLP intermediate dimension and the vocabulary are split
    over the TP ranks. The KV heads are split when there are more of them than
    ranks, and replicated otherwise.

    Raises:
        ValueError: If ``tp_size`` does not divide one of them.

    Example:
        >>> check_tp_degree(OvisTextConfig(), 2)  # 7 Q heads, 1 KV head per rank
    """
    q, kv = config.num_attention_heads, config.num_key_value_heads
    checks = [
        (q % tp_size == 0, f"num_attention_heads ({q})"),
        (
            kv % tp_size == 0 or tp_size % kv == 0,
            f"num_key_value_heads ({kv}), or is not a multiple of it",
        ),
        (
            config.intermediate_size % tp_size == 0,
            f"intermediate_size ({config.intermediate_size})",
        ),
        (config.vocab_size % tp_size == 0, f"vocab_size ({config.vocab_size})"),
    ]
    for ok, what in checks:
        if not ok:
            raise ValueError(
                f"Tensor parallel size {tp_size} does not divide {what}. Use a "
                f"tensor parallel size that divides num_attention_heads ({q})."
            )
