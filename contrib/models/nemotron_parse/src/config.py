# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Nemotron-Parse Config
=====================

Nested multimodal config. The top-level ``NemotronParseConfig`` holds a
``NemotronParseDecoderConfig`` (MBart decoder, no position embedding) and a
``NemotronParseEncoderConfig`` (RADIO ViT-H/16 with the Nemotron-Parse neck).
Each sub-config holds its own NeuronConfig.

The HF checkpoint is an encoder-decoder model. vLLM Neuron serves it as a
decoder with an image prefix: the prompt starts with one placeholder for each
encoder output row, and the decoder cross-attends to these rows. See
``model_bf16.py`` for the KV-cache layout.
"""

import json
import os
from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

# The RADIO model prepends 4 CLS tokens (one for each teacher) and 4 register
# tokens. The summary uses the CLS tokens of the teachers that have
# ``use_summary`` (clip, siglip, dino_v2).
RADIO_NUM_CLS_TOKENS = 4
RADIO_NUM_REGISTERS = 4
RADIO_SUMMARY_IDXS = (0, 1, 2)
# The Nemotron-Parse neck merges 4 patch columns into one output token.
NECK_COLUMN_MERGE = 4

# The ViT geometry of each RADIO backbone (``encoder.args.model`` of the HF
# config): hidden size, blocks, heads and MLP size.
RADIO_VIT_GEOMETRY = {
    "vit_huge_patch16_224": dict(
        hidden_size=1280,
        num_hidden_layers=32,
        num_attention_heads=16,
        intermediate_size=5120,
    ),
}


def _get(obj, key, default=None):
    """Read a field from an HF config that can be a dict or a PretrainedConfig."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj) -> dict:
    if isinstance(obj, PretrainedConfig):
        return obj.to_dict()
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Unsupported config type: {type(obj)}")


def _from_dict(cls, config_dict: dict, neuron_config=None):
    field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in config_dict.items() if k in field_names}
    if neuron_config is not None:
        filtered["neuron_config"] = neuron_config
    return cls(**filtered)


@dataclass
class NemotronParseDecoderConfig:
    """MBart decoder config from the ``decoder`` sub-config of the HF config.

    The defaults are the values of the NVIDIA-Nemotron-Parse-v1.1 checkpoint.
    The decoder has no position embedding (NoPE). The checkpoint holds an
    ``embed_positions`` table, but the HF forward does not use it.
    """

    d_model: int = 1024
    decoder_layers: int = 10
    decoder_attention_heads: int = 16
    decoder_ffn_dim: int = 4096
    activation_function: str = "gelu"
    scale_embedding: bool = True
    add_final_layer_norm: bool = True
    vocab_size: int = 52352
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    decoder_start_token_id: int = 2
    tie_word_embeddings: bool = False
    layer_norm_eps: float = 1e-5
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.d_model % self.decoder_attention_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) is not a multiple of "
                f"decoder_attention_heads ({self.decoder_attention_heads}). "
                "Use a checkpoint with a whole head dimension."
            )
        if self.activation_function != "gelu":
            raise ValueError(
                f"activation_function {self.activation_function!r} is not "
                "supported. The decoder supports the exact 'gelu' only."
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings is not supported. The decoder loads a "
                "separate lm_head.weight."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.decoder_attention_heads

    @property
    def embed_scale(self) -> float:
        return self.d_model**0.5 if self.scale_embedding else 1.0


@dataclass
class NemotronParseEncoderConfig:
    """RADIO encoder and neck config.

    The defaults are the values of the NVIDIA-Nemotron-Parse-v1.1 checkpoint
    (RADIO v2.5-H, patch 16, 32 blocks, width 1280, 16 heads).
    """

    image_height: int = 2048
    image_width: int = 1648
    patch_size: int = 16
    hidden_size: int = 1280
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    intermediate_size: int = 5120
    layer_norm_eps: float = 1e-6
    cpe_max_size: int = 2048
    num_cls_tokens: int = RADIO_NUM_CLS_TOKENS
    num_registers: int = RADIO_NUM_REGISTERS
    neck_hidden_size: int = 1024
    neck_layer_norm_eps: float = 1e-6
    torch_dtype: torch.dtype = torch.bfloat16

    neuron_config: EncoderNeuronConfig | None = None

    def __post_init__(self):
        if self.image_height % self.patch_size or self.image_width % self.patch_size:
            raise ValueError(
                f"image_size ({self.image_height}, {self.image_width}) is not a "
                f"multiple of patch_size ({self.patch_size}). Use a checkpoint "
                "with a patch-aligned image size."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) is not a multiple of "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        # RADIO resizes the CPE grid to the longer patch side, then crops it.
        # The loader only crops, so the longer side must equal the CPE grid.
        if max(self.grid_h, self.grid_w) != self.pos_embed_grid:
            raise ValueError(
                f"The patch grid ({self.grid_h}, {self.grid_w}) has a longer side "
                f"that is not equal to the CPE grid ({self.pos_embed_grid}). Use "
                "an image size whose longer side equals cpe_max_size."
            )
        if self.neuron_config is not None:
            block = self.neuron_config.encoder_attention_block_size
            if block < self.num_output_tokens:
                raise ValueError(
                    f"encoder_attention_block_size ({block}) is smaller than the "
                    f"encoder output length ({self.num_output_tokens}). Set "
                    "encoder_attention_block_size to a minimum of "
                    f"{self.num_output_tokens}."
                )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_h(self) -> int:
        return self.image_height // self.patch_size

    @property
    def grid_w(self) -> int:
        return self.image_width // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def num_prefix_tokens(self) -> int:
        return self.num_cls_tokens + self.num_registers

    @property
    def vit_seq_len(self) -> int:
        """Number of real ViT tokens (prefix tokens and patches)."""
        return self.num_prefix_tokens + self.num_patches

    @property
    def vit_seq_len_padded(self) -> int:
        """ViT sequence length, padded to a multiple of 512 for the attention kernel."""
        return -(-self.vit_seq_len // 512) * 512

    @property
    def neck_grid_w(self) -> int:
        return self.grid_w // NECK_COLUMN_MERGE

    @property
    def num_output_tokens(self) -> int:
        """Number of encoder output rows: neck patches and one summary row."""
        return self.grid_h * self.neck_grid_w + 1

    @property
    def pos_embed_grid(self) -> int:
        return self.cpe_max_size // self.patch_size


@dataclass
class NemotronParseConfig:
    """Top-level config that holds the decoder and the encoder sub-configs."""

    decoder_config: NemotronParseDecoderConfig | None = None
    encoder_config: NemotronParseEncoderConfig | None = None

    @property
    def num_image_tokens(self) -> int:
        return self.encoder_config.num_output_tokens

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig | dict | str,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ) -> "NemotronParseConfig":
        """Build the nested config from the HF config.

        Args:
            hf_config: The HF config, a config dict, a ``config.json`` path, or
                a checkpoint directory.
            text_neuron_config: The NeuronConfig of the decoder.
            encoder_neuron_config: The EncoderNeuronConfig of the RADIO encoder.

        Returns:
            The nested ``NemotronParseConfig``.

        Example:
            >>> cfg = NemotronParseConfig.from_configs("/path/to/checkpoint")  # doctest: +SKIP
            >>> cfg.num_image_tokens  # doctest: +SKIP
            3201
        """
        if isinstance(hf_config, (str, bytes, os.PathLike)):
            path = os.fspath(hf_config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                hf_config = json.load(f)
        if not isinstance(hf_config, (dict, PretrainedConfig)):
            raise TypeError(f"Unsupported hf_config type: {type(hf_config)}")

        hf_decoder = _get(hf_config, "decoder")
        hf_encoder = _get(hf_config, "encoder")
        if hf_decoder is None or hf_encoder is None:
            raise ValueError(
                "The Nemotron-Parse config has no 'decoder' or no 'encoder' "
                "sub-config. Use the original checkpoint config.json."
            )

        # Drop the None values and the generic PretrainedConfig fields. The
        # sub-config gets them as defaults. The top-level config owns the token
        # ids and the embedding tie, and the dataclass keeps its torch dtype.
        decoder_dict = {
            k: v
            for k, v in _to_dict(hf_decoder).items()
            if v is not None and k != "torch_dtype"
        }
        for key in (
            "decoder_start_token_id",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "tie_word_embeddings",
        ):
            value = _get(hf_config, key)
            if value is not None:
                decoder_dict[key] = value
        decoder_config = _from_dict(
            NemotronParseDecoderConfig, decoder_dict, text_neuron_config
        )

        image_size = _get(hf_config, "image_size", [2048, 1648])
        encoder_dict = _to_dict(hf_encoder)
        args = encoder_dict.get("args") or {}
        encoder_config = NemotronParseEncoderConfig(
            image_height=int(image_size[0]),
            image_width=int(image_size[1]),
            patch_size=int(encoder_dict.get("patch_size", 16)),
            cpe_max_size=int(args.get("cpe_max_size", 2048)),
            neck_hidden_size=decoder_config.d_model,
            neuron_config=encoder_neuron_config,
            **_vit_geometry(encoder_dict, args),
        )
        return cls(decoder_config=decoder_config, encoder_config=encoder_config)


def _vit_geometry(encoder_dict: dict, args: dict) -> dict:
    """Give the ViT geometry of the RADIO encoder sub-config.

    An encoder sub-config that sets ``hidden_size``, ``num_hidden_layers``,
    ``num_attention_heads`` and ``intermediate_size`` uses these values.
    Otherwise the backbone name ``args.model`` selects the geometry.

    Raises:
        ValueError: If the backbone is unknown, or if the token layout of the
            RADIO config is not 4 CLS tokens, 4 registers and the summary of
            the first 3 teachers.
    """
    keys = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
    )
    if all(encoder_dict.get(k) is not None for k in keys):
        geometry = {k: int(encoder_dict[k]) for k in keys}
    else:
        backbone = args.get("model", "vit_huge_patch16_224")
        if backbone not in RADIO_VIT_GEOMETRY:
            raise ValueError(
                f"The RADIO backbone {backbone!r} is not supported. Supported: "
                f"{sorted(RADIO_VIT_GEOMETRY)}."
            )
        geometry = dict(RADIO_VIT_GEOMETRY[backbone])

    teachers = args.get("teachers")
    if teachers is not None:
        summary = tuple(i for i, t in enumerate(teachers) if t.get("use_summary"))
        if (
            len(teachers) != RADIO_NUM_CLS_TOKENS
            or not args.get("cls_token_per_teacher", False)
            or summary != RADIO_SUMMARY_IDXS
        ):
            raise ValueError(
                f"The RADIO config has {len(teachers)} teachers with the summary "
                f"teachers {summary}. The encoder supports "
                f"{RADIO_NUM_CLS_TOKENS} teachers, one CLS token for each "
                f"teacher, and the summary teachers {RADIO_SUMMARY_IDXS}."
            )
    register_multiple = args.get("register_multiple")
    if register_multiple is not None and (
        RADIO_NUM_CLS_TOKENS + RADIO_NUM_REGISTERS != int(register_multiple)
    ):
        raise ValueError(
            f"register_multiple {register_multiple} is not supported. The "
            f"encoder supports {RADIO_NUM_CLS_TOKENS} CLS tokens and "
            f"{RADIO_NUM_REGISTERS} registers (register_multiple "
            f"{RADIO_NUM_CLS_TOKENS + RADIO_NUM_REGISTERS})."
        )
    return geometry
