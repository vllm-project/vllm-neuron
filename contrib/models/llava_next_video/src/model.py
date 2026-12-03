# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""LLaVA-NeXT-Video (BF16) for vLLM on Neuron.

The model has three parts:

1. The CLIP ViT-L/14-336 vision tower, the 2x2 average pool and the two-layer
   projector (``vision_encoder.py``). One frame gives 144 embed tokens.
2. The Llama (vicuna-7b) text decoder (``text_model.py``), with linear RoPE
   scaling (factor 2.5 in the 7B checkpoint).
3. This file: the LM head, the on-device sampler, the encoder cache write
   (``embed_multimodal``), the encoder warmup inputs, the KV cache spec and the
   weight loading.

``embed_multimodal`` writes the 144 rows of each frame into the on-device
encoder cache. The prefill graph merges the cache rows into the embeddings of
the video tokens (``text_model.LlavaNextVideoTextModel``).

Parallelism: TP for the text decoder and the vision tower, and SP in prefill.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import (
    EncoderNeuronConfig,
    NeuronConfig,
    compiled_block_count,
)
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import LlavaNextVideoConfig, LlavaNextVideoVisionConfig
from .text_model import LlavaNextVideoTextModel, is_prefill_step
from .vision_encoder import LlavaNextVideoVisionModel, patchify_frames

logger = logging.getLogger(__name__)

# HF checkpoint keys of the text decoder (the pre-transformers-4.52 layout of
# the pinned checkpoint).
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"


def select_frame_bucket(
    num_frames: int,
    buckets: list[int],
    frame_block_size: int,
    dp_size: int = 1,
) -> tuple[int, int]:
    """Return the smallest bucket that holds ``num_frames`` frames, and its blocks.

    One frame is one encoder attention block of ``frame_block_size`` patches.
    A bucket counts patches, so it holds ``compiled_block_count(bucket,
    frame_block_size, dp_size)`` frames. Adapted from ``select_vision_bucket``
    of ``vllm_neuron/model/qwen3_vl/utils/vision_block_packing.py``.

    Raises:
        ValueError: If no bucket holds the frames.

    Example:
        >>> select_frame_bucket(3, [1152, 2304], 576)
        (2304, 4)
    """
    for bucket in sorted(buckets):
        num_blocks = compiled_block_count(bucket, frame_block_size, dp_size)
        if num_blocks >= num_frames:
            return bucket, num_blocks
    raise ValueError(
        f"{num_frames} frames do not fit the largest encoder bucket "
        f"({max(buckets)} patches, {frame_block_size} patches per frame)."
    )


def chunk_write_indices(
    block_ids: list[int],
    row_start: int,
    num_rows: int,
    num_pad_rows: int,
    cache_block_size: int,
    scratch_block_id: int,
) -> torch.Tensor:
    """Map each encoder output row of one run to its flat encoder cache row.

    A video owns the cache blocks ``block_ids``, which hold its rows densely in
    frame order: row ``k`` of the video is slot ``k % cache_block_size`` of
    block ``block_ids[k // cache_block_size]``. One run writes the rows
    ``[row_start, row_start + num_rows)`` of the video, then ``num_pad_rows``
    rows of padding blocks, which go to the scratch block.

    Returns:
        ``[num_rows + num_pad_rows]`` int64 flat rows
        (``cache_block * cache_block_size + slot``).

    Example:
        >>> chunk_write_indices([3], 0, 4, 2, 4, 9).tolist()
        [12, 13, 14, 15, 36, 37]
    """
    bs = cache_block_size
    rows = [
        block_ids[k // bs] * bs + k % bs for k in range(row_start, row_start + num_rows)
    ]
    rows.extend(scratch_block_id * bs + (j % bs) for j in range(num_pad_rows))
    return torch.tensor(rows, dtype=torch.int64)


class LlavaNextVideoForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """LLaVA-NeXT-Video with an on-device encoder cache.

    ``SupportsEncoderWarmup`` lets the shared encoder warmup compile the vision
    encoder for each bucket before the first request.
    """

    def __init__(self, config: LlavaNextVideoConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config

        enc_nc = config.vision_config.neuron_config
        if enc_nc is not None and (
            enc_nc.mm_encoder_only or enc_nc.mm_language_model_only
        ):
            raise ValueError(
                "LLaVA-NeXT-Video runs the vision encoder and the text decoder in "
                "one engine. Remove --mm-encoder-only and mm_language_model_only."
            )
        nc = config.text_config.neuron_config
        if nc is not None:
            dp_sizes = {
                "attention_dp_size": nc.attention_dp_size,
                "mlp_dp_size": nc.mlp_dp_size,
                "embedding_dp_size": nc.embedding_dp_size,
                "lm_head_dp_size": nc.lm_head_dp_size,
            }
            bad = {k: v for k, v in dp_sizes.items() if v != 1}
            if bad:
                raise ValueError(
                    f"The dependent DP sizes {bad} are not supported for "
                    "LLaVA-NeXT-Video. Set each size to 1."
                )

        self.visual = LlavaNextVideoVisionModel(
            config.vision_config, dtype=torch.bfloat16
        )
        self.language_model = LlavaNextVideoTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        tc = self.text_config
        # >>> PARALLELISM: column-parallel LM head, sharded on the vocab dim <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            tc.hidden_size,
            tc.vocab_size,
            bias=False,
            dtype=tc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
                is_storage_transposed=False,
            ),
        )
        self.sampler = (
            Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )
            if self.on_device_sampling_config is not None
            else None
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "LlavaNextVideoForConditionalGeneration":
        """Build the model from the HF config and the neuron configs.

        Example:
            >>> model = LlavaNextVideoForConditionalGeneration.from_configs(
            ...     hf_config, text_neuron_config, encoder_neuron_config
            ... )
        """
        config = LlavaNextVideoConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── Forward ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill or decode step."""
        if kwargs.get("spec_decode_metadata") is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported for LLaVA-NeXT-Video."
            )
        positions = positions.to(torch.int32)
        is_prefill = is_prefill_step(attn_metadata)

        # >>> PARALLELISM: the SP split needs a length that divides by TP <<<
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"The prefill length ({T}) is not valid for SP. Use a length that "
                f"is larger than the TP degree ({self.world_size}) and divides by it."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

        # >>> PARALLELISM: gather the vocab-sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            if self.lm_head.gather_output:
                gathered_logits = logits
            else:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── Vision encoder ──────────────────────────────────────────────────

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision encoder that the encoder warmup compiles."""
        return self.visual

    @staticmethod
    def split_videos(pixel_values_videos) -> list[torch.Tensor]:
        """Return one ``[F, C, H, W]`` tensor for each video item."""
        if isinstance(pixel_values_videos, torch.Tensor):
            if pixel_values_videos.dim() == 4:
                return [pixel_values_videos]
            if pixel_values_videos.dim() == 5:
                return list(pixel_values_videos.unbind(0))
            raise ValueError(
                f"pixel_values_videos has the shape {tuple(pixel_values_videos.shape)}. "
                "Use [num_videos, frames, channels, height, width]."
            )
        videos = []
        for video in pixel_values_videos:
            videos.extend(LlavaNextVideoForConditionalGeneration.split_videos(video))
        return videos

    def _check_encoder_config(self) -> EncoderNeuronConfig:
        vc: LlavaNextVideoVisionConfig = self.config.vision_config
        enc_nc = vc.neuron_config
        if enc_nc is None or not enc_nc.num_encoder_input_buckets:
            raise ValueError(
                "The encoder neuron config has no buckets. Set "
                "encoder_neuron_config with num_encoder_input_buckets in "
                "additional_config to send a video."
            )
        if enc_nc.encoder_attention_block_size != vc.num_patches:
            raise ValueError(
                f"encoder_attention_block_size {enc_nc.encoder_attention_block_size} "
                f"is not the patch count of one frame ({vc.num_patches}). Set it "
                f"to {vc.num_patches}."
            )
        return enc_nc

    def embed_multimodal(
        self,
        pixel_values_videos: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        pixel_values: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Encode the video frames and write the embeddings into the encoder cache.

        Each frame runs in one encoder attention block of ``num_patches`` (576)
        patches and gives ``tokens_per_frame`` (144) rows. The rows of one video
        fill its cache blocks densely, in frame order. A run holds up to the
        frames of the largest bucket. A larger set of frames runs in more than
        one encoder call.

        Args:
            pixel_values_videos: ``[num_videos, F, 3, 336, 336]``, or a list of
                ``[F, 3, 336, 336]`` tensors.
            encoder_cache: The ``EncoderCacheBlocks`` of the worker.
            mm_hashes: One identifier for each video, in item order.
            pixel_values: An image input. vLLM's processor of this model makes
                video inputs only, so this must be None.

        Example:
            >>> model.embed_multimodal(
            ...     pixel_values_videos=videos, encoder_cache=cache, mm_hashes=["h0"]
            ... )
        """
        if pixel_values is not None:
            raise ValueError(
                "Image input is not supported for LLaVA-NeXT-Video. Send the input "
                "as a video."
            )
        if pixel_values_videos is None:
            raise ValueError("embed_multimodal needs pixel_values_videos.")
        enc_nc = self._check_encoder_config()
        vc = self.config.vision_config
        cache = encoder_cache

        videos = self.split_videos(pixel_values_videos)
        if mm_hashes is None or len(mm_hashes) != len(videos):
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {len(videos)} videos. Give one for each video."
            )
        frame_shape = (vc.num_channels, vc.image_size, vc.image_size)
        for video in videos:
            if video.dim() != 4 or tuple(video.shape[1:]) != frame_shape:
                raise ValueError(
                    f"A video item has the shape {tuple(video.shape)}. Use "
                    f"[frames, {frame_shape[0]}, {frame_shape[1]}, {frame_shape[2]}]."
                )

        block_size = enc_nc.encoder_attention_block_size
        buckets = enc_nc.num_encoder_input_buckets
        max_frames = compiled_block_count(max(buckets), block_size, enc_nc.dp_size)
        bs = cache.block_size
        tpf = vc.tokens_per_frame
        device = next(self.visual.parameters()).device

        # One encoder run per video. A video with more frames than the largest
        # bucket runs in more than one call, in chunks of whole frames.
        for video, mm_hash in zip(videos, mm_hashes):
            block_ids = cache.allocate(
                mm_hash, cache.dense_tokens_per_block(video.shape[0] * tpf, bs)
            )
            # Patchify and cast to BF16 on the CPU. A host-to-device copy keeps
            # the dtype of its source: the Neuron device rejects a ``.to()``
            # that changes the dtype and the device in one call.
            patches = patchify_frames(video.to(torch.float32), vc.patch_size).to(
                torch.bfloat16
            )
            for start in range(0, video.shape[0], max_frames):
                chunk = patches[start : start + max_frames]
                n = chunk.shape[0]
                _, num_blocks = select_frame_bucket(
                    n, buckets, block_size, enc_nc.dp_size
                )
                packed = torch.zeros(
                    num_blocks, block_size, vc.patch_dim, dtype=torch.bfloat16
                )
                packed[:n] = chunk
                write_indices = chunk_write_indices(
                    block_ids,
                    row_start=start * tpf,
                    num_rows=n * tpf,
                    num_pad_rows=(num_blocks - n) * tpf,
                    cache_block_size=bs,
                    scratch_block_id=cache.scratch_block_id,
                )
                self.visual(
                    pixel_values=packed.to(device),
                    encoder_cache_buffer=cache.buffer,
                    write_indices=write_indices.to(device),
                )
        logger.debug("[embed_multimodal] %d videos", len(videos))

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only encoder inputs for one bucket.

        The shapes are those of ``embed_multimodal``. The warmup adds
        ``encoder_cache_buffer``.

        Example:
            >>> model.build_encoder_synthetic_inputs(2304, enc_cfg, "cpu")["pixel_values"].shape
            torch.Size([4, 576, 588])
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        return {
            "pixel_values": torch.zeros(
                num_blocks,
                block_size,
                vc.patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_blocks * vc.tokens_per_frame, dtype=torch.int64, device=device
            ),
        }

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank KV head count <<<

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layers.append(
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"The KV cache of {layer_name} is not allocated. Allocate the "
                    "cache from get_kv_spec()."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dtype != layer.self_attn.dtype or k_cache.dim() != 4:
                raise ValueError(
                    f"The KV cache of {layer_name} has the dtype {k_cache.dtype} and "
                    f"{k_cache.dim()} dims. LLaVA-NeXT-Video supports only a "
                    f"{layer.self_attn.dtype} 4D cache. Remove the FP8 KV cache "
                    "settings."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ── Weight loading ───────────────────────────────────────────────────

    def build_text_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the text parameter name to checkpoint key mappings.

        Example:
            >>> model.build_text_weight_mappings()["lm_head.weight"]
            'language_model.lm_head.weight'
        """
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(len(self.language_model.layers)):
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            ours = f"language_model.layers.{layer_id}"
            # <-- MODEL-SPECIFIC: separate Q, K and V into one fused QKV weight.
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.input_layernorm.weight"] = f"{hf}.input_layernorm.weight"
            mappings[f"{ours}.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )
            mappings[f"{ours}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{ours}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{ours}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"
        mappings["language_model.embed_tokens.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        )
        mappings["language_model.norm.weight"] = f"{HF_TEXT_PREFIX}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if self.text_config.tie_word_embeddings
            else HF_LM_HEAD_KEY
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the text and vision weights of this rank from the HF checkpoint.

        Every text parameter must load: a missing text key raises an error. The
        checkpoint also holds ``image_newline``, which only the image path of
        LLaVA-NeXT uses, so it is not loaded.

        Example:
            >>> model.load_weights("/path/to/checkpoint", "cpu", None)
        """
        mappings = self.build_text_weight_mappings()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        # strict=False: the visual parameters load below on the encoder TP
        # group. The coverage check below replaces the strict mode.
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=False
        ).state_dict

        text_names = [
            name
            for name, _ in self.named_parameters()
            if not name.startswith("visual.")
        ]
        missing = [name for name in text_names if name not in rank_sharded]
        if missing:
            raise RuntimeError(
                f"{len(missing)} text parameters did not load, for example "
                f"{missing[:5]}. Check the checkpoint keys against "
                "build_text_weight_mappings()."
            )
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision weights use the encoder TP group. That load is strict.
        self.visual.load_weights(checkpoint_path, device="cpu")
