# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Qwen3.6-35B-A3B-FP8 contrib tests.

* The text config and the quantization config of the pinned checkpoint,
  copied from its ``config.json``, so that the config tests run offline.
* A random-weight tiny ``Qwen3_5MoeForConditionalGeneration`` checkpoint in
  the layout of the published checkpoint: the HF ``save_pretrained`` tensor
  names (one tensor for each expert and projection), and, for the FP8 variant,
  FP8 e4m3 weights with one fp32 ``weight_scale_inv`` for each 128 x 128 block
  on the same projections that the published checkpoint quantizes.
* ``load_hf_reference``, the transformers reference of the tests and the
  ``model_loader`` of the golden reference of the integration test.
"""

import json
import os
import re

import torch

ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
MODEL_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
REVISION = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
PREFIX = "model.language_model"

#: ``text_config`` of the pinned checkpoint, without ``layer_types``: the
#: checkpoint lists 40 entries, full attention at every fourth layer.
PINNED_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "model_type": "qwen3_5_moe_text",
    "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_router_logits": False,
    "pad_token_id": None,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 248320,
}
PINNED_TEXT_CONFIG["layer_types"] = [
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
]

#: ``quantization_config`` of the pinned checkpoint, without the 648 entries
#: of ``modules_to_not_convert``.
PINNED_QUANTIZATION_CONFIG = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}


def pinned_config_dict() -> dict:
    """Return the top-level config of the pinned checkpoint (text part)."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "qwen3_5_moe",
        "tie_word_embeddings": False,
        "text_config": dict(PINNED_TEXT_CONFIG),
        "quantization_config": dict(PINNED_QUANTIZATION_CONFIG),
    }


# -- Tiny checkpoint -----------------------------------------------------------

#: The tiny text model. TP 2 gives each rank 2 query heads, 1 KV head, 2 key
#: heads and 4 value heads of the linear attention, and 4 of the 8 experts.
#: Every FP8 weight has dims that are multiples of 128, as in the published
#: checkpoint: the HF FP8 dequantization reads the block size from the scale
#: grid.
TINY_TEXT_CONFIG = {
    "vocab_size": 512,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "layer_types": [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "max_position_embeddings": 4096,
    "dtype": "bfloat16",
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [3, 3, 2],
        "mrope_interleaved": True,
    },
}
TINY_VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 256,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 64,
}

FP8_BLOCK = 128
FP8_MAX = 448.0

#: The projections that the published checkpoint stores in FP8.
_FP8_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".shared_expert.gate_proj.weight",
    ".shared_expert.up_proj.weight",
    ".shared_expert.down_proj.weight",
    "_proj.weight",  # experts.{e}.{gate,up,down}_proj, checked below
)


def is_fp8_weight(name: str) -> bool:
    """Return True for a tensor that the published checkpoint stores in FP8."""
    if not name.startswith(PREFIX + ".layers."):
        return False
    if ".mlp.experts." in name:
        return name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
    return name.endswith(_FP8_SUFFIXES[:-1])


def quantize_block_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [R, C] to FP8 e4m3 with one fp32 scale for each 128 x 128 block.

    ``weight ~= fp8.float() * scale`` blockwise. R and C are multiples of 128.
    """
    rows, cols = weight.shape
    assert rows % FP8_BLOCK == 0 and cols % FP8_BLOCK == 0, weight.shape
    rb, cb = rows // FP8_BLOCK, cols // FP8_BLOCK
    blocks = weight.float().reshape(rb, FP8_BLOCK, cb, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = amax / FP8_MAX
    q = (blocks / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    q = q.reshape(rows, cols).to(torch.float8_e4m3fn)
    return q, scale.float()


def tiny_hf_config(**text_overrides):
    """Return the tiny HF ``Qwen3_5MoeConfig``."""
    from transformers import Qwen3_5MoeConfig

    text = dict(TINY_TEXT_CONFIG)
    text.update(text_overrides)
    return Qwen3_5MoeConfig(
        text_config=text,
        vision_config=dict(TINY_VISION_CONFIG),
        tie_word_embeddings=False,
    )


def _randomize(model, seed: int) -> None:
    """Give the norms and the router visible random values.

    The HF init leaves the ``(1 + w)`` norms at 0 and the router close to
    uniform. Random norms check the offset form, and a router weight with a
    larger scale gives each token clear top-k margins, so that the routing of
    the BF16 model and of the FP32 reference is the same.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith(PREFIX):
                continue
            if name.endswith("layernorm.weight") or name.endswith(
                ("q_norm.weight", "k_norm.weight", "language_model.norm.weight")
            ):
                p.copy_(0.2 * torch.randn(p.shape, generator=gen))
            elif name.endswith("linear_attn.norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=gen))
            elif name.endswith("mlp.gate.weight"):
                p.copy_(0.5 * torch.randn(p.shape, generator=gen))
            elif name.endswith("embed_tokens.weight"):
                p.copy_(torch.randn(p.shape, generator=gen))


def make_tiny_checkpoint(directory: str, fp8: bool, seed: int = 0) -> str:
    """Write the random-weight tiny checkpoint to ``directory`` and return it.

    The model is the HF ``Qwen3_5MoeForConditionalGeneration`` with
    ``tiny_hf_config()``, saved in BF16 by ``save_pretrained``. With ``fp8``,
    each projection of ``is_fp8_weight`` is replaced by its FP8 e4m3 value and
    a ``weight_scale_inv`` tensor, and ``config.json`` gets the quantization
    config of the published checkpoint.
    """
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3_5MoeForConditionalGeneration

    torch.manual_seed(seed)
    model = Qwen3_5MoeForConditionalGeneration(tiny_hf_config()).eval()
    _randomize(model, seed)
    model.to(torch.bfloat16).save_pretrained(directory)
    if not fp8:
        return directory

    path = os.path.join(directory, "model.safetensors")
    tensors = load_file(path)
    out = {}
    for name, tensor in tensors.items():
        if is_fp8_weight(name):
            q, scale = quantize_block_fp8(tensor)
            out[name] = q
            out[name[: -len(".weight")] + ".weight_scale_inv"] = scale
        else:
            out[name] = tensor
    save_file(out, path, metadata={"format": "pt"})

    config_path = os.path.join(directory, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    not_converted = sorted(
        {
            name[: -len(".weight")] if name.endswith(".weight") else name
            for name in tensors
            if not is_fp8_weight(name)
        }
    )
    config["quantization_config"] = dict(
        PINNED_QUANTIZATION_CONFIG, modules_to_not_convert=not_converted
    )
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    return directory


def read_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Return every tensor of the tiny checkpoint."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint, "model.safetensors"))


def _scale_keys(checkpoint: str) -> dict[str, list[str]]:
    """Return the text-model ``weight_scale_inv`` keys of each safetensors file."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {}
        for name in sorted(os.listdir(checkpoint)):
            if name.endswith(".safetensors"):
                with safe_open(os.path.join(checkpoint, name), "pt") as f:
                    weight_map.update({key: name for key in f.keys()})
    by_file: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        if key.startswith(PREFIX + ".") and key.endswith(".weight_scale_inv"):
            by_file.setdefault(filename, []).append(key)
    return by_file


_EXPERT_KEY = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$")


def _weight_region(params: dict, weight_key: str) -> torch.Tensor:
    """Return the view of the HF parameter that holds checkpoint ``weight_key``.

    transformers stacks the experts of a layer into ``experts.gate_up_proj``
    [E, 2I, H] (the gate rows first) and ``experts.down_proj`` [E, H, I].
    """
    match = _EXPERT_KEY.match(weight_key)
    if match is None:
        return params[weight_key]
    prefix, expert, proj = match.group(1), int(match.group(2)), match.group(3)
    if proj == "down":
        return params[f"{prefix}.down_proj"][expert]
    gate_up = params[f"{prefix}.gate_up_proj"][expert]
    half = gate_up.shape[0] // 2
    return gate_up[:half] if proj == "gate" else gate_up[half:]


def load_hf_reference(checkpoint: str, dtype: torch.dtype, config=None):
    """Load the transformers ``Qwen3_5MoeForConditionalGeneration`` on CPU.

    The ``model_loader`` of the golden reference. The FP8 loader of
    transformers needs ``accelerate``, which the vLLM Neuron image does not
    install. This loader dequantizes the FP8 checkpoint without it, in two
    steps:

    1. It loads the checkpoint with ``quantization_config`` removed from a copy
       of the config. transformers builds the plain modules, stacks the
       experts as usual and casts each FP8 weight to ``dtype`` without its
       scale. The cast is exact: every e4m3 value is also a BF16 and an FP32
       value.
    2. It reads each ``weight_scale_inv`` of the text model and replaces the
       matching weight with the FP8 dequantization of transformers
       (``Fp8Dequantize``) of that weight and scale, in ``dtype``.

    A BF16 checkpoint has no scales and loads in step 1 alone.

    Args:
        checkpoint: Local checkpoint directory.
        dtype: The dtype of the model.
        config: The transformers config of the checkpoint, or None to read
            it. The loader changes only a copy.

    Returns:
        The model in eval mode.
    """
    import copy

    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5MoeForConditionalGeneration
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    plain = copy.deepcopy(config or AutoConfig.from_pretrained(checkpoint))
    if getattr(plain, "quantization_config", None) is not None:
        del plain.quantization_config
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        checkpoint, config=plain, dtype=dtype, attn_implementation="sdpa"
    ).eval()

    params = dict(model.named_parameters())
    dequant = Fp8Dequantize(None)
    scaled = 0
    with torch.no_grad():
        for filename, keys in sorted(_scale_keys(checkpoint).items()):
            with safe_open(os.path.join(checkpoint, filename), "pt") as f:
                for key in keys:
                    weight_key = key[: -len("_scale_inv")]
                    region = _weight_region(params, weight_key)
                    region.copy_(
                        dequant._dequantize_one(region, f.get_tensor(key), dtype)
                    )
                    scaled += 1
    text = plain.get_text_config()
    if scaled:
        full = text.layer_types.count("full_attention")
        linear = text.layer_types.count("linear_attention")
        expected = (
            4 * full + 3 * linear + 3 * text.num_hidden_layers * (1 + text.num_experts)
        )
        if scaled != expected:
            raise RuntimeError(
                f"The checkpoint has {scaled} FP8 scales for the text model. "
                f"Expected {expected}. Check the checkpoint layout."
            )
    print(f"[Goldens] Loaded {checkpoint} in {dtype} ({scaled} FP8 weights)")
    return model
