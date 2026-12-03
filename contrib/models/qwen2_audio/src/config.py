# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qwen2-Audio config.

Nested multimodal config. The top-level ``Qwen2AudioConfig`` holds a
``Qwen2AudioTextConfig`` (the Qwen2 decoder) and a ``Qwen2AudioAudioConfig``
(the Whisper-style encoder). Each sub-config holds its own neuron config.

The ``text_config`` of the checkpoint's ``config.json`` holds only the values
that differ from the Qwen2 defaults, so the dataclass defaults below are the
Qwen2-Audio-7B values.

One clip is one 30-second window: the processor pads it to 3000 mel frames,
the conv stem gives 1500 encoder tokens, and the average pool gives 750 audio
embeddings, of which the first ``pooled_output_len(valid_mel_frames)`` are
real.
"""

import json
import math
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# Mel frames in one 30-second window. The processor pads every clip to this.
NUM_MEL_FRAMES_PER_WINDOW = 3000
# The encoder attention kernel reads the bounds with this per-block stride.
_ATTN_SEQ_ALIGN = 512
# The text MLP kernel needs a per-rank intermediate size that is a multiple of
# 128.
_MLP_INTERMEDIATE_ALIGN = 128


def conv_output_len(num_mel_frames: int) -> int:
    """Return the token count after conv2 (kernel 3, stride 2, padding 1).

    Example:
        >>> conv_output_len(3000)
        1500
    """
    return (num_mel_frames - 1) // 2 + 1


def pooled_output_len(num_mel_frames: int) -> int:
    """Return the audio embedding count after the stride-2 average pool.

    This is ``_get_feat_extract_output_lengths`` of HF Qwen2-Audio.

    Example:
        >>> pooled_output_len(3000)
        750
        >>> pooled_output_len(400)
        100
    """
    return (conv_output_len(num_mel_frames) - 2) // 2 + 1


def encoder_block_buckets(encoder_neuron_config: EncoderNeuronConfig) -> list[int]:
    """Return the encoder buckets as block counts, smallest first.

    An encoder without ``vision_config`` counts its buckets in attention
    blocks. The platform turns ``"encoder_graph_shapes": [[1536, n]]`` into
    the block size 1536 and the bucket ``n``. A config that still holds the
    graph list gives its block counts.

    Example:
        >>> cfg = EncoderNeuronConfig(
        ...     num_encoder_input_buckets=[2, 1], encoder_attention_block_size=1536
        ... )
        >>> encoder_block_buckets(cfg)
        [1, 2]
    """
    if encoder_neuron_config.encoder_graph_shapes:
        return sorted(n for _, n in encoder_neuron_config.encoder_graph_shapes)
    return sorted(encoder_neuron_config.num_encoder_input_buckets or [])


def padded_intermediate_size(intermediate_size: int, world_size: int) -> int:
    """Return the per-rank text MLP intermediate size, rounded up to 128.

    Qwen2-Audio-7B at TP 4 has 2752 columns on each rank. The loader adds 64
    zero columns (2816). Zero gate and up columns give ``silu(0) * 0 = 0``,
    and the zero down rows add nothing, so the result does not change.

    Example:
        >>> padded_intermediate_size(11008, 4)
        2816
    """
    per_rank = intermediate_size // world_size
    return math.ceil(per_rank / _MLP_INTERMEDIATE_ALIGN) * _MLP_INTERMEDIATE_ALIGN


def _get(obj, key, default=None):
    """Read a field from an HF config that is a dict or a ``PretrainedConfig``."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf_sub_config(cls, hf_sub_config, neuron_config=None):
    """Build a sub-config dataclass from an HF config sub-object.

    Keep only the fields of the dataclass, move the ``rope_parameters`` of
    transformers 5 to the top level, convert a dtype string to a torch dtype,
    and attach the neuron config.
    """
    if hf_sub_config is None:
        config_dict = {}
    elif isinstance(hf_sub_config, PretrainedConfig):
        config_dict = hf_sub_config.to_dict()
        if getattr(hf_sub_config, "torch_dtype", None) is not None:
            config_dict["torch_dtype"] = hf_sub_config.torch_dtype
    elif isinstance(hf_sub_config, dict):
        config_dict = dict(hf_sub_config)
    else:
        raise TypeError(f"Unsupported config type: {type(hf_sub_config)}")

    config_dict = hoist_rope_parameters(config_dict)
    field_names = {f.name for f in fields(cls)}
    filtered = {
        k: v for k, v in config_dict.items() if k in field_names and v is not None
    }

    # config.json can name the dtype "dtype" in place of "torch_dtype".
    if "torch_dtype" not in filtered and config_dict.get("dtype") is not None:
        filtered["torch_dtype"] = config_dict["dtype"]
    if "torch_dtype" in filtered and isinstance(filtered["torch_dtype"], str):
        filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class Qwen2AudioTextConfig:
    """Text decoder config from ``text_config`` of the HF config.

    The fields match the HuggingFace ``Qwen2Config``. The defaults are the
    Qwen2-Audio-7B-Instruct values.
    """

    hidden_act: str = "silu"
    hidden_size: int = 4096
    intermediate_size: int = 11008
    max_position_embeddings: int = 8192
    num_attention_heads: int = 32
    num_hidden_layers: int = 32
    num_key_value_heads: int = 32
    head_dim: int | None = None
    rms_norm_eps: float = 1e-05
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = False
    vocab_size: int = 156032
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_act != "silu":
            raise ValueError(
                f"hidden_act {self.hidden_act!r} is not supported. The Qwen2-Audio "
                "text MLP supports 'silu' only."
            )
        if self.rope_scaling not in (None, {}) and self.rope_scaling.get(
            "rope_type", self.rope_scaling.get("type", "default")
        ) not in ("default", None):
            raise ValueError(
                f"rope_scaling {self.rope_scaling} is not supported. The Qwen2-Audio "
                "text model supports the default RoPE only."
            )
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported. The text decoder has "
                "full attention in every layer."
            )

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from ``text_config`` of the HF config."""
        return _from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class Qwen2AudioAudioConfig:
    """Audio encoder config from ``audio_config`` of the HF config.

    The fields match the HuggingFace ``Qwen2AudioEncoderConfig``. The defaults
    are the Qwen2-Audio-7B-Instruct values.
    """

    activation_function: str = "gelu"
    d_model: int = 1280
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    encoder_layers: int = 32
    num_mel_bins: int = 128
    max_source_positions: int = 1500
    scale_embedding: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    # Text hidden size. The projector maps d_model to this width.
    output_dim: int = 4096
    head_dim: int | None = None

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.d_model // self.encoder_attention_heads
        if self.head_dim * self.encoder_attention_heads != self.d_model:
            raise ValueError(
                f"head_dim ({self.head_dim}) * encoder_attention_heads "
                f"({self.encoder_attention_heads}) is not equal to d_model "
                f"({self.d_model}). Use a config with d_model = heads * head_dim."
            )
        if self.activation_function != "gelu":
            raise ValueError(
                f"activation_function {self.activation_function!r} is not "
                "supported. The Qwen2-Audio encoder supports 'gelu' only."
            )
        if self.scale_embedding:
            raise ValueError(
                "scale_embedding=True is not supported. The encoder adds the "
                "positions to the unscaled conv output."
            )
        if conv_output_len(NUM_MEL_FRAMES_PER_WINDOW) != self.max_source_positions:
            raise ValueError(
                f"max_source_positions ({self.max_source_positions}) is not the "
                "conv output length of one 30-second window "
                f"({conv_output_len(NUM_MEL_FRAMES_PER_WINDOW)})."
            )
        if self.neuron_config is not None:
            block_size = self.neuron_config.encoder_attention_block_size
            if block_size % _ATTN_SEQ_ALIGN != 0:
                raise ValueError(
                    f"The encoder attention block size ({block_size}) is not a "
                    f"multiple of {_ATTN_SEQ_ALIGN}. Use "
                    '"encoder_graph_shapes": [[1536, <num_blocks>]].'
                )
            # One attention block holds exactly one clip.
            if block_size < self.max_source_positions:
                raise ValueError(
                    f"The encoder attention block size ({block_size}) is smaller "
                    f"than one clip ({self.max_source_positions} encoder tokens). "
                    'Use "encoder_graph_shapes": [[1536, <num_blocks>]].'
                )
            # The buckets count blocks, and one block holds one clip.
            for bucket in encoder_block_buckets(self.neuron_config):
                if bucket < 1:
                    raise ValueError(
                        f"The encoder bucket {bucket} is not a block count of 1 or "
                        "more. One block holds one clip. Set "
                        '"encoder_graph_shapes": [[1536, <num_blocks>]].'
                    )

    @property
    def window_tokens(self) -> int:
        """Encoder tokens in one clip after the conv stem (1500)."""
        return self.max_source_positions

    @property
    def window_embeds(self) -> int:
        """Audio embeddings of one full clip after the average pool (750)."""
        return pooled_output_len(NUM_MEL_FRAMES_PER_WINDOW)

    @classmethod
    def from_hf_config(cls, hf_audio_config, neuron_config: EncoderNeuronConfig = None):
        """Build the audio config from ``audio_config`` of the HF config."""
        return _from_hf_sub_config(cls, hf_audio_config, neuron_config)


@dataclass
class Qwen2AudioConfig:
    """Top-level multimodal config with the text and audio sub-configs."""

    text_config: Qwen2AudioTextConfig | None = None
    audio_config: Qwen2AudioAudioConfig | None = None
    audio_token_index: int = 151646

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        audio_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the nested config from an HF config and the neuron configs.

        Both sub-configs are BF16, the dtype that this implementation serves.

        Args:
            hf_config: HuggingFace ``Qwen2AudioConfig``, a config dict, a
                ``config.json`` path, or a checkpoint directory.
            text_neuron_config: ``NeuronConfig`` for the text decoder.
            audio_neuron_config: ``EncoderNeuronConfig`` for the audio encoder.

        Raises:
            ValueError: The config has no ``audio_config``, or it has a feature
                that this implementation does not support.
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        hf_text = _get(hf_config, "text_config")
        hf_audio = _get(hf_config, "audio_config")
        if hf_audio is None:
            raise ValueError(
                "The Qwen2-Audio config has no audio_config. Use the config.json "
                "of a Qwen2AudioForConditionalGeneration checkpoint."
            )

        text_config = Qwen2AudioTextConfig.from_hf_config(hf_text, text_neuron_config)
        audio_config = Qwen2AudioAudioConfig.from_hf_config(
            hf_audio, audio_neuron_config
        )
        text_config.torch_dtype = torch.bfloat16
        audio_config.torch_dtype = torch.bfloat16
        audio_config.output_dim = text_config.hidden_size

        # The checkpoint has a separate lm_head weight. Read the flag from the
        # text config first and then from the top-level config.
        tie = _get(hf_text, "tie_word_embeddings") if hf_text is not None else None
        if tie is None:
            tie = _get(hf_config, "tie_word_embeddings", False)
        text_config.tie_word_embeddings = bool(tie)

        audio_token = _get(hf_config, "audio_token_index")
        if audio_token is None:
            audio_token = _get(hf_config, "audio_token_id", 151646)
        return cls(
            text_config=text_config,
            audio_config=audio_config,
            audio_token_index=audio_token,
        )
