# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Config of the LLaVA-OneVision language model (the Qwen2 text decoder).

A LLaVA-OneVision ``config.json`` nests the decoder settings under
``text_config`` and the SigLIP vision tower under ``vision_config``. This
folder serves the language model only, so it reads ``text_config`` and the
top-level ``tie_word_embeddings`` and ignores ``vision_config``.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig

from .hf_sub_config import from_hf_sub_config

#: The RoPE types that this implementation computes.
SUPPORTED_ROPE_TYPES = ("default",)


@dataclass
class LlavaOnevisionTextConfig:
    """Qwen2 text decoder config from ``text_config`` of the HF config.

    The defaults are the values of ``llava-hf/llava-onevision-qwen2-7b-ov-hf``.
    The model runs in BF16 whatever dtype the checkpoint stores (the 7B
    checkpoint stores FP16): ``from_configs`` sets ``torch_dtype`` to BF16.

    Raises:
        ValueError: For a configuration this implementation does not compute:
            a RoPE type other than ``default``, an activation other than SiLU,
            or a sliding window.
    """

    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151645
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 3584
    intermediate_size: int = 18944
    max_position_embeddings: int = 32768
    num_attention_heads: int = 28
    num_hidden_layers: int = 28
    num_key_value_heads: int | None = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    layer_types: list[str] | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 152128

    neuron_config: NeuronConfig | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"RoPE type {self.rope_type!r} is not supported for LLaVA-OneVision. "
                f"Use a checkpoint with a RoPE type in {SUPPORTED_ROPE_TYPES}."
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"Activation {self.hidden_act!r} is not supported for "
                "LLaVA-OneVision. The MLP computes SiLU only."
            )
        sliding = self.use_sliding_window or any(
            t != "full_attention" for t in (self.layer_types or [])
        )
        if sliding:
            raise ValueError(
                "A sliding window is not supported for LLaVA-OneVision. Every "
                "layer computes full causal attention. Use a checkpoint with "
                "use_sliding_window false and full attention in every layer."
            )

    @property
    def rope_type(self) -> str:
        """Return the RoPE type, ``"default"`` when the config sets none."""
        if self.rope_scaling:
            return self.rope_scaling.get(
                "rope_type", self.rope_scaling.get("type", "default")
            )
        return "default"

    @classmethod
    def from_hf_text_config(
        cls, hf_text_config, neuron_config: NeuronConfig | None = None
    ) -> "LlavaOnevisionTextConfig":
        """Build the config from the ``text_config`` sub-object of the HF config.

        transformers 5 keeps ``rope_theta`` and the RoPE type under
        ``rope_parameters``; ``hoist_rope_parameters`` moves them to the
        ``rope_theta`` and ``rope_scaling`` fields.
        """
        if isinstance(hf_text_config, PretrainedConfig):
            config_dict = hf_text_config.to_dict()
        elif isinstance(hf_text_config, dict):
            config_dict = dict(hf_text_config)
        else:
            raise TypeError(f"Unsupported text config type: {type(hf_text_config)}")
        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        return from_hf_sub_config(cls, config_dict, neuron_config)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        neuron_config: NeuronConfig | None = None,
    ) -> "LlavaOnevisionTextConfig":
        """Build the text config from the top-level LLaVA-OneVision HF config.

        Args:
            hf_config: The HF ``LlavaOnevisionConfig``, its dict, or a path to
                ``config.json``.
            neuron_config: The NeuronConfig of the text decoder.

        Returns:
            The text config, in BF16, with the top-level
            ``tie_word_embeddings``.

        Example:
            >>> cfg = LlavaOnevisionTextConfig.from_configs(
            ...     {"text_config": {"hidden_size": 3584}, "torch_dtype": "float16"}
            ... )
            >>> cfg.torch_dtype, cfg.head_dim
            (torch.bfloat16, 128)
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                top_level = json.load(f)
            hf_text = top_level["text_config"]
        elif isinstance(hf_config, PretrainedConfig):
            hf_text = hf_config.text_config
            top_level = hf_config.to_dict()
        elif isinstance(hf_config, dict):
            hf_text = hf_config["text_config"]
            top_level = hf_config
        else:
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        config = cls.from_hf_text_config(hf_text, neuron_config)
        # The checkpoint stores FP16 weights. The model computes in BF16, which
        # has the FP16 exponent range and more, so no weight overflows. The
        # loader casts each tensor.
        config.torch_dtype = torch.bfloat16
        # LLaVA-OneVision keeps the tie flag at the top level of config.json.
        config.tie_word_embeddings = bool(top_level.get("tie_word_embeddings", False))
        return config
