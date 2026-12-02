# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Audio Flamingo 3 configuration.

``AudioFlamingo3Config`` holds an ``AudioFlamingo3TextConfig`` (the Qwen2 text
decoder) and an ``AudioFlamingo3AudioConfig`` (the Whisper-style audio
encoder). Each sub-config carries its own neuron config. Music Flamingo uses
the same architecture and the same configuration.
"""

import json
import math
import os
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .audio_helpers import from_hf_sub_config, get_field

# Mel frames in one 30-second Whisper window.
NUM_MEL_FRAMES_PER_WINDOW = 3000
# The 600-second limit of the HF processor (``max_audio_len``) in windows.
MAX_AUDIO_WINDOWS = 20
# The attention kernel reads the bounds with this per-block stride.
_ATTN_SEQ_ALIGN = 512
# Largest intermediate width of one CTE MLP kernel call: 8 PSUM banks of 512.
_MLP_CTE_MAX_INTERMEDIATE = 8 * 512


def conv_output_len(num_mel_frames: int) -> int:
    """Return the token count after conv2 (kernel 3, stride 2, padding 1).

    Example:
        >>> conv_output_len(3000)
        1500
    """
    return (num_mel_frames - 1) // 2 + 1


def pooled_output_len(num_mel_frames: int) -> int:
    """Return the audio embedding count after the stride-2 average pool.

    Example:
        >>> pooled_output_len(3000)
        750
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


def mlp_intermediate_slices(intermediate_per_rank: int) -> list[tuple[int, int]]:
    """Split the per-rank MLP intermediate width into kernel-sized slices.

    The function makes the smallest number of slices that are each at most
    4096 wide. All slices except the last are multiples of 128.

    Example:
        >>> mlp_intermediate_slices(9472)
        [(0, 3200), (3200, 6400), (6400, 9472)]
        >>> mlp_intermediate_slices(2560)
        [(0, 2560)]
    """
    num_slices = math.ceil(intermediate_per_rank / _MLP_CTE_MAX_INTERMEDIATE)
    width = math.ceil(intermediate_per_rank / num_slices / 128) * 128
    slices = []
    start = 0
    while start < intermediate_per_rank:
        end = min(start + width, intermediate_per_rank)
        slices.append((start, end))
        start = end
    return slices


@dataclass
class AudioFlamingo3TextConfig:
    """Text decoder config from ``text_config`` (a Qwen2 config).

    The defaults are the values of ``nvidia/music-flamingo-hf``.
    """

    attention_dropout: float = 0.0
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    head_dim: int | None = None
    hidden_act: str = "silu"
    hidden_size: int = 3584
    intermediate_size: int = 18944
    max_position_embeddings: int = 32768
    model_type: str = "qwen2"
    num_attention_heads: int = 28
    num_hidden_layers: int = 28
    num_key_value_heads: int = 4
    pad_token_id: int | None = None
    rms_norm_eps: float = 1e-06
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    sliding_window: int | None = None
    use_sliding_window: bool = False
    tie_word_embeddings: bool = False
    vocab_size: int = 151672
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    @classmethod
    def from_hf_config(cls, hf_text_config, neuron_config: NeuronConfig = None):
        """Build the text config from the HF ``text_config`` sub-config."""
        return from_hf_sub_config(cls, hf_text_config, neuron_config)


@dataclass
class AudioFlamingo3AudioConfig:
    """Audio encoder config from ``audio_config``.

    The defaults are the values of ``nvidia/music-flamingo-hf``. One encoder
    window holds 3000 mel frames, 1500 encoder tokens and 750 audio embeddings.
    """

    activation_function: str = "gelu"
    hidden_size: int = 1280
    intermediate_size: int = 5120
    max_source_positions: int = 1500
    model_type: str = "audioflamingo3_encoder"
    num_attention_heads: int = 20
    num_hidden_layers: int = 32
    num_mel_bins: int = 128
    scale_embedding: bool = False
    head_dim: int | None = None
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"head_dim ({self.head_dim}) * num_attention_heads "
                f"({self.num_attention_heads}) is not hidden_size "
                f"({self.hidden_size}). The audio encoder has no separate head_dim."
            )
        if conv_output_len(NUM_MEL_FRAMES_PER_WINDOW) != self.max_source_positions:
            raise ValueError(
                f"max_source_positions ({self.max_source_positions}) is not the "
                f"conv output length of one 30-second window "
                f"({conv_output_len(NUM_MEL_FRAMES_PER_WINDOW)})."
            )
        if self.scale_embedding:
            raise ValueError(
                "scale_embedding=True is not supported. The encoder adds the "
                "positions to the unscaled conv output."
            )
        if self.neuron_config is not None:
            block_size = self.neuron_config.encoder_attention_block_size
            if block_size % _ATTN_SEQ_ALIGN != 0:
                raise ValueError(
                    f"The encoder attention block size ({block_size}) is not a "
                    f"multiple of {_ATTN_SEQ_ALIGN}. Use "
                    '"encoder_graph_shapes": [[1536, <num_blocks>]].'
                )
            # One attention block holds exactly one 30-second window.
            if block_size < self.max_source_positions:
                raise ValueError(
                    f"The encoder attention block size ({block_size}) is smaller "
                    f"than one encoder window ({self.max_source_positions} "
                    'tokens). Use "encoder_graph_shapes": [[1536, <num_blocks>]].'
                )
            # The buckets count blocks, and one block holds one window.
            for bucket in encoder_block_buckets(self.neuron_config):
                if not 1 <= bucket <= MAX_AUDIO_WINDOWS:
                    raise ValueError(
                        f"The encoder bucket {bucket} is not a block count from 1 "
                        f"to {MAX_AUDIO_WINDOWS}. One block holds one 30-second "
                        "window, and a clip has at most 20 windows (600 s). Set "
                        '"encoder_graph_shapes": [[1536, <num_blocks>]].'
                    )

    @property
    def window_tokens(self) -> int:
        """Encoder tokens in one window (1500)."""
        return self.max_source_positions

    @property
    def window_embeds(self) -> int:
        """Audio embeddings in one window after the average pool (750)."""
        return pooled_output_len(NUM_MEL_FRAMES_PER_WINDOW)

    @classmethod
    def from_hf_config(cls, hf_audio_config, neuron_config: EncoderNeuronConfig = None):
        """Build the audio config from the HF ``audio_config`` sub-config."""
        return from_hf_sub_config(cls, hf_audio_config, neuron_config)


@dataclass
class AudioFlamingo3Config:
    """Top-level config that holds the text and the audio sub-configs."""

    text_config: AudioFlamingo3TextConfig | None = None
    audio_config: AudioFlamingo3AudioConfig | None = None

    audio_token_id: int = 151669
    projector_bias: bool = True
    projector_hidden_act: str = "gelu"

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        audio_neuron_config: EncoderNeuronConfig = None,
    ):
        """Read the HF config and build the nested config.

        Both sub-configs are BF16, the dtype that this implementation serves,
        whatever ``dtype`` the checkpoint's ``config.json`` names.

        Args:
            hf_config: HF config, config dict, ``config.json`` path or
                checkpoint directory. It must hold ``text_config`` and
                ``audio_config``.
            text_neuron_config: NeuronConfig of the text decoder.
            audio_neuron_config: EncoderNeuronConfig of the audio encoder.

        Raises:
            ValueError: The config has a feature that this implementation does
                not support.
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        hf_text = get_field(hf_config, "text_config")
        hf_audio = get_field(hf_config, "audio_config")
        if hf_text is None or hf_audio is None:
            raise ValueError(
                "The Audio Flamingo 3 config has no text_config or no "
                "audio_config. Use the config.json of the checkpoint."
            )

        text_config = AudioFlamingo3TextConfig.from_hf_config(
            hf_text, text_neuron_config
        )
        audio_config = AudioFlamingo3AudioConfig.from_hf_config(
            hf_audio, audio_neuron_config
        )
        text_config.torch_dtype = torch.bfloat16
        audio_config.torch_dtype = torch.bfloat16

        # The checkpoint has a separate lm_head weight. Read the flag from the
        # text config first and then from the top-level config.
        tie = get_field(hf_text, "tie_word_embeddings")
        if tie is None:
            tie = get_field(hf_config, "tie_word_embeddings", False)
        text_config.tie_word_embeddings = bool(tie)

        if text_config.rope_scaling not in (None, {}) and (
            text_config.rope_scaling.get("rope_type", "default") != "default"
        ):
            raise ValueError(
                f"rope_scaling {text_config.rope_scaling!r} is not supported. "
                "Only the default RoPE is supported."
            )
        if text_config.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported. The text decoder "
                "has full attention in every layer."
            )
        projector_act = get_field(hf_config, "projector_hidden_act", "gelu")
        if projector_act != "gelu":
            raise ValueError(
                f"projector_hidden_act {projector_act!r} is not supported. "
                "Only 'gelu' is supported."
            )
        projector_bias = get_field(hf_config, "projector_bias", True)
        if not projector_bias:
            raise ValueError(
                "projector_bias=False is not supported. The projector loads "
                "its two biases from the checkpoint."
            )
        if audio_config.activation_function != "gelu":
            raise ValueError(
                f"audio activation_function {audio_config.activation_function!r} "
                "is not supported. Only 'gelu' is supported."
            )
        if text_config.hidden_act != "silu":
            raise ValueError(
                f"text hidden_act {text_config.hidden_act!r} is not supported. "
                "Only 'silu' is supported."
            )

        return cls(
            text_config=text_config,
            audio_config=audio_config,
            audio_token_id=get_field(hf_config, "audio_token_id", 151669),
            projector_bias=projector_bias,
            projector_hidden_act=projector_act,
        )
