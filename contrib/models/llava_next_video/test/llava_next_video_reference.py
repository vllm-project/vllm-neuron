# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the LLaVA-NeXT-Video tests: checkpoint, video, reference.

- The pinned checkpoint: its Hub id, revision and local snapshot.
- The test video: four 336 x 336 frames drawn in code, and the video prompt.
- The reference logits of the integration test: the ``transformers``
  ``LlavaNextVideoForConditionalGeneration`` of the checkpoint on the host CPU,
  an FP32 greedy pass and a BF16 pass teacher-forced along the FP32 tokens.
- A tiny random checkpoint for the CPU unit tests, saved with the key layout of
  the pinned checkpoint (``language_model.model.*``, ``vision_tower.*``,
  ``multi_modal_projector.*``, ``language_model.lm_head.weight``).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pathlib

import numpy as np
import torch

ARCHITECTURE = "LlavaNextVideoForConditionalGeneration"
MODEL_ID = "llava-hf/LLaVA-NeXT-Video-7B-hf"
# The HF revision that the tests and the READMEs pin.
REVISION = "f417d9edeb69a9eaa88283780332d00ce3c66593"
# A local snapshot of REVISION. Without it, the tests download REVISION.
CHECKPOINT_ENV = "LLAVA_NEXT_VIDEO_CHECKPOINT_DIR"

#: The files of the pinned revision that the CPU unit tests read (no weights).
CONFIG_FILES = [
    "config.json",
    "added_tokens.json",
    "chat_template.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
]

#: The frames of the test video and their size (the processor's crop size).
VIDEO_NUM_FRAMES = 4
VIDEO_SIZE = 336
#: The question of the video prompt.
VIDEO_QUESTION = "Describe what happens in the video."


# =============================================================================
# Checkpoint
# =============================================================================


def config_dir() -> str:
    """Return a local directory with the config and tokenizer files of REVISION.

    The directory is ``$LLAVA_NEXT_VIDEO_CHECKPOINT_DIR`` when it is set, or a
    Hub download of ``CONFIG_FILES`` (no weights) otherwise.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=CONFIG_FILES)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with every file of REVISION (about 14 GB)."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local} has no config.json. Point it at a "
                f"snapshot of {MODEL_ID}@{REVISION}."
            )
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def read_config(path: str | None = None) -> dict:
    """Return the ``config.json`` dict of a checkpoint directory (default: REVISION)."""
    path = path or config_dir()
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f)


# =============================================================================
# Test video and prompt
# =============================================================================


def make_video(
    num_frames: int = VIDEO_NUM_FRAMES, size: int = VIDEO_SIZE
) -> np.ndarray:
    """Draw the test video: a red square moves right over a two-tone background.

    Returns:
        ``[num_frames, size, size, 3]`` uint8 RGB frames.
    """
    frames = np.zeros((num_frames, size, size, 3), dtype=np.uint8)
    frames[:, : size // 2] = (40, 90, 200)  # blue sky
    frames[:, size // 2 :] = (60, 160, 70)  # green ground
    side = size // 6
    for t in range(num_frames):
        x0 = side // 2 + t * (size - 2 * side) // max(num_frames - 1, 1)
        y0 = size // 2 - side // 2
        frames[t, y0 : y0 + side, x0 : x0 + side] = (220, 30, 30)
    return frames


def video_digest(video: np.ndarray) -> str:
    """Return the SHA-256 of the video pixels, for the golden cache key."""
    return hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest()


def video_prompt_text(question: str = VIDEO_QUESTION) -> str:
    """Return the chat-template text of one user turn with one video.

    The checkpoint's ``chat_template.json`` renders a user turn with a video
    and a text as ``"USER: <video>\\n<text> "`` and the generation prompt as
    ``"ASSISTANT:"``.
    """
    return f"USER: <video>\n{question} ASSISTANT:"


def video_prompt_ids(tokenizer, video_token_id: int, num_video_tokens: int):
    """Return the prompt ids with one video token and with the expanded tokens.

    vLLM's processor replaces the one ``<video>`` id of the collapsed ids with
    ``num_video_tokens`` ids, which gives the expanded ids.

    Returns:
        ``(collapsed_ids, expanded_ids)``, two lists of token ids.
    """
    collapsed = tokenizer(video_prompt_text())["input_ids"]
    assert collapsed.count(video_token_id) == 1, collapsed
    i = collapsed.index(video_token_id)
    expanded = collapsed[:i] + [video_token_id] * num_video_tokens + collapsed[i + 1 :]
    return collapsed, expanded


def processor_pixels(processor, video: np.ndarray) -> torch.Tensor:
    """Return the ``pixel_values_videos`` of the checkpoint's video processor."""
    out = processor(text=video_prompt_text(), videos=video, return_tensors="pt")
    return out["pixel_values_videos"], out["input_ids"][0].tolist()


# =============================================================================
# Reference logits
# =============================================================================


def load_hf_model(checkpoint_dir: str, dtype: torch.dtype):
    """Load the ``transformers`` model of the checkpoint on the CPU."""
    from transformers import LlavaNextVideoForConditionalGeneration

    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=dtype, attn_implementation="sdpa"
    )
    return model.eval()


@torch.inference_mode()
def greedy_logits(
    model,
    input_ids: list[int],
    output_length: int,
    pixel_values_videos: torch.Tensor | None = None,
    teacher: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``[output_length, 1, vocab]`` FP32 next-token logits.

    The prefill takes the video pixels. Each decode step feeds the argmax of
    the previous step, or ``teacher[step]`` when ``teacher`` is given.
    """
    ids = torch.tensor([input_ids])
    kwargs = {}
    if pixel_values_videos is not None:
        kwargs["pixel_values_videos"] = pixel_values_videos.to(model.dtype)
    out = model(input_ids=ids, use_cache=True, **kwargs)
    past = out.past_key_values
    logits = [out.logits[:, -1, :].float()]
    for step in range(output_length - 1):
        token = logits[-1].argmax(-1) if teacher is None else teacher[step : step + 1]
        out = model(
            input_ids=token.view(1, 1),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        logits.append(out.logits[:, -1, :].float())
    return torch.stack(logits, dim=0)


def compute_goldens(
    checkpoint_dir: str, items: list[dict], output_length: int, dtype: torch.dtype
) -> dict:
    """Compute the FP32 and teacher-forced ``dtype`` reference logits of ``items``.

    Args:
        checkpoint_dir: The checkpoint directory.
        items: One dict per prompt: ``ids`` (the expanded prompt ids) and, for a
            video prompt, ``pixel_values_videos``.
        output_length: Tokens to generate for each prompt.
        dtype: The serving dtype of the second pass.

    Returns:
        ``{"input_ids", "fp32_logits", "dtype_logits"}``, one entry per prompt,
        in the format of ``get_cached_reference_goldens``.
    """
    fp32_model = load_hf_model(checkpoint_dir, torch.float32)
    fp32_logits = [
        greedy_logits(
            fp32_model, item["ids"], output_length, item.get("pixel_values_videos")
        )
        for item in items
    ]
    del fp32_model
    gc.collect()

    dtype_model = load_hf_model(checkpoint_dir, dtype)
    dtype_logits = [
        greedy_logits(
            dtype_model,
            item["ids"],
            output_length,
            item.get("pixel_values_videos"),
            teacher=logits.argmax(-1).view(-1),
        )
        for item, logits in zip(items, fp32_logits)
    ]
    del dtype_model
    gc.collect()
    return {
        "input_ids": [[list(item["ids"])] for item in items],
        "fp32_logits": fp32_logits,
        "dtype_logits": dtype_logits,
    }


# =============================================================================
# Tiny checkpoint for the CPU unit tests
# =============================================================================

#: The tiny text decoder: 4 Q and 4 KV heads (2 of each on a rank at TP 2,
#: like the 7B model at TP 16), linear RoPE scaling as in the checkpoint, and
#: the vocabulary size of the checkpoint, so that each logits row holds 32064
#: values for the error statistics.
TINY_TEXT_CONFIG = {
    "model_type": "llama",
    "vocab_size": 32064,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-5,
    "rope_scaling": {"type": "linear", "factor": 2.5},
    "tie_word_embeddings": False,
}
#: The tiny CLIP tower: 112 x 112 frames of 14 x 14 patches (64 patches, 16
#: video tokens per frame after the 2 x 2 pool), 3 layers (feature layer -2
#: uses 2).
TINY_VISION_CONFIG = {
    "model_type": "clip_vision_model",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "image_size": 112,
    "patch_size": 14,
    "projection_dim": 64,
}
TINY_TOKEN_IDS = {"video_token_index": 32000, "image_token_index": 32001}

#: The key prefixes of the pinned checkpoint, for the keys that
#: ``transformers`` 5 writes.
_LEGACY_PREFIXES = (
    ("model.language_model.", "language_model.model."),
    ("model.vision_tower.", "vision_tower.vision_model."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
    ("model.image_newline", "image_newline"),
    ("lm_head.", "language_model.lm_head."),
)


def tiny_hf_config():
    """Return the tiny ``LlavaNextVideoConfig``."""
    from transformers import LlavaNextVideoConfig

    return LlavaNextVideoConfig(
        text_config=dict(TINY_TEXT_CONFIG),
        vision_config=dict(TINY_VISION_CONFIG),
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
        spatial_pool_mode="average",
        spatial_pool_stride=2,
        projector_hidden_act="gelu",
        tie_word_embeddings=False,
        **TINY_TOKEN_IDS,
    )


def tiny_hf_model(seed: int = 0):
    """Return the tiny HF model with random weights, in FP32."""
    from transformers import LlavaNextVideoForConditionalGeneration

    torch.manual_seed(seed)
    model = LlavaNextVideoForConditionalGeneration(tiny_hf_config()).eval()
    with torch.no_grad():
        # A wider spread than the default init keeps the logits apart.
        for name, p in model.named_parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.08)
            elif "norm" in name and name.endswith("weight"):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.05)
            # The checkpoint holds BF16 tensors. The FP32 reference uses the
            # same rounded values.
            p.copy_(p.to(torch.bfloat16).float())
    return model


def legacy_key(name: str) -> str:
    """Return the key of the pinned checkpoint for a ``transformers`` 5 key."""
    for new, old in _LEGACY_PREFIXES:
        if name.startswith(new):
            return old + name[len(new) :]
    raise KeyError(name)


def save_tiny_checkpoint(path: str, seed: int = 0) -> str:
    """Save the tiny checkpoint (BF16 tensors, pinned key layout) and its config.

    Returns:
        ``path``.
    """
    from safetensors.torch import save_file

    model = tiny_hf_model(seed)
    state = {
        legacy_key(k): v.detach().to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
    }
    out = pathlib.Path(path)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = tiny_hf_config()
    config.architectures = [ARCHITECTURE]
    config.torch_dtype = torch.bfloat16
    config.save_pretrained(str(out))
    return path
