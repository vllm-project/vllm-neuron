# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Nemotron-Parse unit tests: the checkpoint config and a tiny checkpoint.

``write_tiny_checkpoint`` writes a checkpoint with the real tensor names and
the real config layout, but small sizes: a 192 x 176 image (12 x 11 patches,
25 encoder rows), a 2-block RADIO encoder of width 128, and a 2-layer decoder
of width 256 with a 512-token vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

RADIO = "encoder.model_encoder.radio_model"

#: The fields of the checkpoint ``config.json`` at the pinned revision that the
#: config classes read, with the remote-code ``auto_map`` entries. The RADIO
#: training arguments are cut to the ones that describe the encoder.
REAL_CONFIG = {
    "architectures": ["NemotronParseForConditionalGeneration"],
    "auto_map": {
        "AutoConfig": "hf_nemotron_parse_config.NemotronParseConfig",
        "AutoModel": "hf_nemotron_parse_modeling.NemotronParseForConditionalGeneration",
        "AutoImageProcessor": "hf_nemotron_parse_processor.NemotronParseImageProcessor",
        "AutoProcessor": "hf_nemotron_parse_processor.NemotronParseProcessor",
    },
    "model_type": "nemotron_parse",
    "is_encoder_decoder": True,
    "image_size": [2048, 1648],
    "max_sequence_length": 9000,
    "vocab_size": 52327,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 2,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "encoder": {
        "_name_or_path": "nvidia/C-RADIOv2-H",
        "architectures": ["RADIOModel"],
        "auto_map": {
            "AutoConfig": "nvidia/C-RADIOv2-H--hf_model.RADIOConfig",
            "AutoModel": "nvidia/C-RADIOv2-H--hf_model.RADIOModel",
        },
        "patch_size": 16,
        "image_processor_normalizes": True,
        "torch_dtype": "bfloat16",
        "args": {
            "model": "vit_huge_patch16_224",
            "cpe_max_size": 2048,
            "cls_token_per_teacher": True,
            "register_multiple": 8,
            "teachers": [
                {"name": "clip", "use_summary": True},
                {"name": "siglip", "use_summary": True},
                {"name": "dino_v2", "use_summary": True},
                {"name": "sam", "use_summary": False},
            ],
        },
    },
    "decoder": {
        "model_type": "nemotron_parse_text",
        "d_model": 1024,
        "decoder_layers": 10,
        "decoder_attention_heads": 16,
        "decoder_ffn_dim": 4096,
        "encoder_layers": 12,
        "num_hidden_layers": 12,
        "activation_function": "gelu",
        "scale_embedding": True,
        "add_cross_attention": True,
        "add_final_layer_norm": True,
        "is_decoder": True,
        "vocab_size": 52352,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    },
}


TINY_IMAGE_SIZE = (192, 176)
TINY_PATCH = 16
TINY_ENCODER = dict(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=256,
)
TINY_DECODER = dict(
    vocab_size=512,
    d_model=256,
    decoder_layers=2,
    decoder_attention_heads=4,
    decoder_ffn_dim=512,
)
TINY_MAX_POSITIONS = 256
# 12 patch rows x (11 // 4) neck columns, and the summary row.
TINY_NUM_IMAGE_TOKENS = 12 * 2 + 1

_TEACHERS = [
    {"name": "clip", "use_summary": True},
    {"name": "siglip", "use_summary": True},
    {"name": "dino_v2", "use_summary": True},
    {"name": "sam", "use_summary": False},
]


def tiny_config() -> dict:
    """Give the ``config.json`` of the tiny checkpoint."""
    return {
        "architectures": ["NemotronParseForConditionalGeneration"],
        "model_type": "nemotron_parse",
        "is_encoder_decoder": True,
        "image_size": list(TINY_IMAGE_SIZE),
        "max_sequence_length": TINY_MAX_POSITIONS,
        "vocab_size": TINY_DECODER["vocab_size"] - 7,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "encoder": {
            "patch_size": TINY_PATCH,
            "image_processor_normalizes": True,
            "args": {
                "model": "vit_tiny_test",
                "cpe_max_size": TINY_IMAGE_SIZE[0],
                "cls_token_per_teacher": True,
                "register_multiple": 8,
                "teachers": _TEACHERS,
            },
            **TINY_ENCODER,
        },
        "decoder": {
            "model_type": "nemotron_parse_text",
            "activation_function": "gelu",
            "scale_embedding": True,
            "add_cross_attention": True,
            "is_decoder": True,
            "bos_token_id": 0,
            "pad_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": False,
            **TINY_DECODER,
        },
    }


def tiny_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    """Give random FP32 tensors with the checkpoint names and the tiny shapes."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05):
        return torch.randn(*shape, generator=g) * scale

    def norm(prefix, n):
        return {
            prefix + ".weight": 1.0 + rand(n, scale=0.1),
            prefix + ".bias": rand(n, scale=0.1),
        }

    e, d = TINY_ENCODER, TINY_DECODER
    h, inter = e["hidden_size"], e["intermediate_size"]
    m, ffn, vocab = d["d_model"], d["decoder_ffn_dim"], d["vocab_size"]
    grid = TINY_IMAGE_SIZE[0] // TINY_PATCH
    r = RADIO + ".model"
    sd = {
        f"{RADIO}.input_conditioner.norm_mean": torch.zeros(3, 1, 1),
        f"{RADIO}.input_conditioner.norm_std": torch.ones(3, 1, 1),
        f"{RADIO}.summary_idxs": torch.tensor([0, 1, 2]),
        f"{r}.patch_generator.embedder.weight": rand(h, 3 * TINY_PATCH**2),
        f"{r}.patch_generator.pos_embed": rand(1, grid * grid, h, scale=0.5),
        f"{r}.patch_generator.cls_token.token": rand(8, h, scale=0.5),
        "encoder.conv1.weight": rand(m, h, 1, scale=0.1),
        "encoder.conv1.bias": rand(m),
        "encoder.conv2.weight": rand(m, m, 1, 4),
        "encoder.sum_proj.weight": rand(m, 3 * h, scale=0.1),
        "encoder.sum_proj.bias": rand(m),
        "decoder.embed_tokens.weight": rand(vocab, m, scale=0.1),
        "decoder.embed_positions.weight": rand(TINY_MAX_POSITIONS + 2, m),
        "lm_head.weight": rand(vocab, m, scale=0.2),
    }
    for i in (1, 2, 3):
        sd.update(norm(f"encoder.layer_norm{i}", m))
    sd.update(norm("decoder.layernorm_embedding", m))
    sd.update(norm("decoder.layer_norm", m))
    for i in range(e["num_hidden_layers"]):
        b = f"{r}.blocks.{i}"
        sd.update(norm(f"{b}.norm1", h))
        sd.update(norm(f"{b}.norm2", h))
        sd[f"{b}.attn.qkv.weight"] = rand(3 * h, h, scale=0.1)
        sd[f"{b}.attn.qkv.bias"] = rand(3 * h)
        sd[f"{b}.attn.proj.weight"] = rand(h, h, scale=0.1)
        sd[f"{b}.attn.proj.bias"] = rand(h)
        sd[f"{b}.mlp.fc1.weight"] = rand(inter, h, scale=0.1)
        sd[f"{b}.mlp.fc1.bias"] = rand(inter)
        sd[f"{b}.mlp.fc2.weight"] = rand(h, inter, scale=0.1)
        sd[f"{b}.mlp.fc2.bias"] = rand(h)
    for i in range(d["decoder_layers"]):
        b = f"decoder.layers.{i}"
        for attn in ("self_attn", "encoder_attn"):
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                sd[f"{b}.{attn}.{proj}.weight"] = rand(m, m, scale=0.1)
                sd[f"{b}.{attn}.{proj}.bias"] = rand(m)
            sd.update(norm(f"{b}.{attn}_layer_norm", m))
        sd.update(norm(f"{b}.final_layer_norm", m))
        sd[f"{b}.fc1.weight"] = rand(ffn, m, scale=0.1)
        sd[f"{b}.fc1.bias"] = rand(ffn)
        sd[f"{b}.fc2.weight"] = rand(m, ffn, scale=0.1)
        sd[f"{b}.fc2.bias"] = rand(m)
    return sd


def write_config_dir(path: str | Path, config: dict, image_size=(2048, 1648)) -> str:
    """Write ``config.json``, ``preprocessor_config.json`` and a tokenizer to ``path``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=1))
    (path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "do_normalize": True,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "final_size": list(image_size),
            },
            indent=1,
        )
    )
    _write_tiny_tokenizer(path)
    return str(path)


def write_tiny_checkpoint(path: str | Path, seed: int = 0) -> str:
    """Write the tiny checkpoint (config, processor config, safetensors) to ``path``."""
    from safetensors.torch import save_file

    write_config_dir(path, tiny_config(), TINY_IMAGE_SIZE)
    save_file(
        {k: v.contiguous() for k, v in tiny_state_dict(seed).items()},
        str(Path(path) / "model.safetensors"),
    )
    return str(path)


def _write_tiny_tokenizer(path: Path) -> None:
    """Write a word-level tokenizer with one token for each of the 512 ids."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["<s>", "<pad>", "</s>", "<unk>"]
    vocab = {tok: i for i, tok in enumerate(special)}
    vocab.update({f"w{i}": i for i in range(len(special), TINY_DECODER["vocab_size"])})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(str(path))


def tiny_image():
    """Give a deterministic 120 x 100 RGB test image (smaller than the processor size)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (100, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([5, 5, 95, 30], fill=(40, 40, 40))
    for y in range(40, 115, 9):
        draw.line([(10, y), (90, y)], fill=(120, 60, 60), width=2)
    return img
