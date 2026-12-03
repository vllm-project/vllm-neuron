# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mage-VL (BF16) for vLLM on Neuron.

An image-text model: the vision tower (``vision_encoder.py``) writes the image
tokens into the on-device encoder cache, and the prefill graph of the text
decoder (``text_model.py``) puts them in place of the ``<|image_pad|>``
embeddings. The text decoder uses the 1D token positions for every token,
image tokens included, as the checkpoint's model code does.

The generation wiring (LM head, on-device sampler, encoder cache input, KV
cache spec) and the per-graph compiler arguments are adapted from
``vllm_neuron/model/qwen3_vl/model_common.py`` of vLLM Neuron 0.32.0.1.3.0.
The differences:

- No M-RoPE: the model does not implement ``SupportsMRoPE``, so the runner
  passes the 1D positions.
- No deepstack levels.
- The encoder cache blocks of an image can end with unused rows, because the
  plugin gives a contrib model cache blocks of ``encoder_attention_block_size``
  rows (see ``embed_multimodal``).
- The model takes images only. A video input raises a ``ValueError``.

Parallelism: TP for the text decoder (SP in prefill), TP and DP for the vision
tower (``encoder_neuron_config``).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Mage-VL-specific.
"""

from __future__ import annotations

import itertools
import logging
import time

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.utils import record_function_or_nullcontext

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, compiled_block_count
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import MageVLConfig
from .text_model import MageVLTextModel, is_decode_step
from .vision_encoder import MageVLVisionModel
from .vision_packing import (
    BlockAssignment,
    BlockPackBuffer,
    compute_block_bounds,
    compute_cache_scatter_indices,
    pack_into_blocks,
    pack_vision_run,
    split_items_for_bucket,
)
from .vision_rope import build_patch_positions, vision_rope_cos_sin

logger = logging.getLogger(__name__)

#: Checkpoint prefix of the text decoder.
HF_TEXT_PREFIX = "model.language_model"

VIDEO_UNSUPPORTED = (
    "Mage-VL on Neuron takes image inputs only, not video. Set "
    '--limit-mm-per-prompt \'{"image": 1, "video": 0}\'.'
)


def _vision_pack_buffers(
    encoder_neuron_config: EncoderNeuronConfig | None,
) -> dict[int, dict[str, BlockPackBuffer]]:
    """Return the reused CPU pack buffers, one set for each attention block size.

    Each buffer reserves the block count of the largest graph at its size.
    """
    reserve: dict[int, int] = {}
    if encoder_neuron_config and encoder_neuron_config.num_encoder_input_buckets:
        for shape in encoder_neuron_config.get_encoder_graph_shapes():
            reserve[shape.block_size] = max(
                reserve.get(shape.block_size, 0), shape.num_blocks
            )
    return {
        block_size: {
            name: BlockPackBuffer(reserve_blocks=blocks)
            for name in ("pixels", "cos", "sin")
        }
        for block_size, blocks in reserve.items()
    }


def _pack(
    buffer: BlockPackBuffer, sources: list[torch.Tensor], assignment: BlockAssignment
) -> torch.Tensor:
    """Pack ``[tokens, ...]`` sources into a view of the reused block buffer."""
    view = buffer.get(
        assignment.num_blocks,
        assignment.block_size,
        tuple(sources[0].shape[1:]),
        sources[0].dtype,
    )
    return pack_into_blocks(sources, assignment, view)


class MageVLForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """Mage-VL: vision tower, text decoder, LM head and on-device sampler."""

    def __init__(self, config: MageVLConfig):
        super().__init__()
        encoder_neuron_config = config.vision_config.neuron_config
        # The construction roles of a disaggregated encoder setup. Both are
        # False for one engine that runs the vision tower and the decoder.
        self.mm_encoder_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_language_model_only
        )
        self.config = config
        self.text_config = config.text_config
        self._vision_pack_buffers = _vision_pack_buffers(encoder_neuron_config)

        self.visual = (
            None
            if self.mm_language_model_only
            else MageVLVisionModel(config.vision_config, dtype=torch.bfloat16)
        )
        self.language_model = (
            None if self.mm_encoder_only else MageVLTextModel(config.text_config)
        )

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        self.lm_head = None
        self.sampler = None
        if not self.mm_encoder_only:
            tc = config.text_config
            # >>> PARALLELISM: Column-parallel LM head, sharded on the vocab <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                tc.hidden_size,
                tc.vocab_size,
                bias=False,
                dtype=tc.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1,
                    shard_size=tc.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                    pad_dim=0,
                    padded_size=tc.hidden_size,
                    unpadded_size=tc.hidden_size,
                ),
            )
            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config=None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> MageVLForConditionalGeneration:
        """Build the model from the HF config and the NeuronConfigs."""
        return cls(
            MageVLConfig.from_configs(
                hf_config,
                text_neuron_config=text_neuron_config,
                encoder_neuron_config=encoder_neuron_config,
            )
        )

    # ── Compiler arguments ──────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Return the neuronx-cc arguments of one graph.

        The decode graph and the encoder graph compile at ``-O3``. The prefill
        graph keeps the base arguments. An explicit ``--optimization-level``
        of the caller wins, because the runner then does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the arguments of one graph for an in-process compile."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Forward ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one step and return the logits, or the sampled tokens.

        ``rotary_position_ids`` is unused: the model does not implement
        ``SupportsMRoPE``, and the RoPE takes ``positions``.
        """
        positions = positions.to(torch.int32)
        num_tokens = input_ids.shape[0]
        if not is_decode_step(attn_metadata) and (
            num_tokens <= self.world_size or num_tokens % self.world_size != 0
        ):
            raise ValueError(
                f"The prefill length {num_tokens} must be larger than and a "
                f"multiple of the TP degree {self.world_size} for sequence "
                "parallelism. Use prefill buckets that are multiples of it."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states)

        # >>> PARALLELISM: Gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            return rejection_sampler(spec_decode_metadata, sampled_tokens)
        return sampled_tokens, gathered_logits

    # ── Vision tower ────────────────────────────────────────────────────

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Encode images and write their tokens into the on-device cache.

        Args:
            pixel_values: ``[total_patches, 768]`` patches of all images, in the
                merge-window order of the Qwen2-VL image processor.
            image_grid_thw: ``[num_images, 3]`` (t, h, w) patch grid of each
                image.
            encoder_cache: The ``EncoderCacheBlocks`` of the model runner.
            mm_hashes: One mm_hash for each image, in order.

        Raises:
            ValueError: For video inputs, image embeddings, an image grid with
                ``t != 1``, pixels that do not match the grid, or images that
                no encoder bucket holds. Every check runs before the first
                cache block is allocated.
        """
        if pixel_values_videos is not None or video_grid_thw is not None:
            raise ValueError(VIDEO_UNSUPPORTED)
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for Mage-VL on Neuron. "
                "Supply the image pixels."
            )
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("embed_multimodal needs pixel_values and image_grid_thw.")
        grid_rows = [[int(v) for v in row] for row in image_grid_thw.tolist()]
        if len(mm_hashes) != len(grid_rows):
            raise ValueError(
                f"mm_hashes has {len(mm_hashes)} entries for {len(grid_rows)} "
                "images. Supply one hash for each image."
            )
        for t, _h, _w in grid_rows:
            if t != 1:
                raise ValueError(
                    f"An image grid has t={t}. Mage-VL images have t=1. Use the "
                    "checkpoint's image processor."
                )

        vc = self.config.vision_config
        enc = vc.neuron_config
        block_sizes = enc.get_attention_block_sizes()
        buckets_by_size = enc.get_buckets_by_block_size()

        # The images of one step can need more attention blocks than one
        # bucket holds. Encode each run of images in its own call, before any
        # cache block is allocated.
        tokens_per_image = [t * h * w for t, h, w in grid_rows]
        runs = split_items_for_bucket(
            [[n] for n in tokens_per_image],
            block_sizes,
            enc.num_encoder_input_buckets,
            dp_size=enc.dp_size,
            buckets_by_size=buckets_by_size,
        )
        if len(runs) > 1:
            row_ends = list(itertools.accumulate(tokens_per_image))
            logger.info(
                "[embed_multimodal] %d images do not fit one bucket together. "
                "Encode them in %d runs.",
                len(grid_rows),
                len(runs),
            )
            for run in runs:
                first, last = run[0], run[-1]
                start = row_ends[first - 1] if first > 0 else 0
                self.embed_multimodal(
                    pixel_values=pixel_values[start : row_ends[last]],
                    image_grid_thw=image_grid_thw[first : last + 1],
                    encoder_cache=encoder_cache,
                    mm_hashes=mm_hashes[first : last + 1],
                )
            return

        t_start = time.perf_counter()
        # FFD packing and the bucket. This raises before any allocation when
        # no bucket holds the images.
        _bucket, assignment = pack_vision_run(
            tokens_per_image,
            block_sizes,
            enc.num_encoder_input_buckets,
            dp_size=enc.dp_size,
            buckets_by_size=buckets_by_size,
        )
        flat = pixel_values.reshape(pixel_values.shape[0], -1).to(torch.bfloat16)
        if flat.shape[0] != sum(tokens_per_image) or flat.shape[1] != vc.patch_dim:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)}, but the grid "
                f"gives {sum(tokens_per_image)} patches of {vc.patch_dim} values. "
                "Supply the pixels of the checkpoint's image processor."
            )

        # Allocate the cache blocks of each image. An image fills its blocks
        # densely. The plugin finds the encoder-cache layout hooks of a model
        # through its own registry, which does not hold contrib models, so a
        # cache block has encoder_attention_block_size rows (merge factor 1).
        # Those blocks can hold more rows than an image has, and the tail of
        # the last block of an image stays unused. EncoderCacheBlocks records
        # the real rows of each block, and the readers skip the tail.
        merge = vc.spatial_merge_size
        cache_block_size = encoder_cache.block_size
        per_image_blocks = [
            encoder_cache.allocate(
                mm_hash,
                encoder_cache.dense_tokens_per_block(n // merge**2, cache_block_size),
            )
            for mm_hash, n in zip(mm_hashes, tokens_per_image)
        ]

        # <-- MODEL-SPECIFIC: the 3D RoPE tables of the patch positions.
        positions = torch.cat(
            [build_patch_positions(t, h, w, merge) for t, h, w in grid_rows], dim=0
        )
        cos, sin = vision_rope_cos_sin(positions, vc.head_dim, vc.rope_theta)
        grid = torch.tensor(grid_rows, dtype=torch.int64)
        bound_min, bound_max = compute_block_bounds(tokens_per_image, assignment, grid)

        buffers = self._vision_pack_buffers[assignment.block_size]
        packed_pixels = _pack(
            buffers["pixels"], list(flat.split(tokens_per_image)), assignment
        )
        packed_cos = _pack(
            buffers["cos"], list(cos.split(tokens_per_image)), assignment
        )
        packed_sin = _pack(
            buffers["sin"], list(sin.split(tokens_per_image)), assignment
        )
        write_indices = compute_cache_scatter_indices(
            tokens_per_image,
            assignment,
            per_image_blocks,
            merge,
            cache_block_size,
            encoder_cache.scratch_block_id,
        )
        t_preprocess = time.perf_counter()

        # Keep the copies blocking: the next call reuses the CPU buffers. Scope
        # the "encoder" compiler arguments, so the graph hashes to the same
        # arguments as the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    packed_pixels.to(device),
                    packed_cos.to(device),
                    packed_sin.to(device),
                    bound_min.to(device),
                    bound_max.to(device),
                    encoder_cache.buffer,
                    write_indices.to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images, %d patches, block_size=%d, "
            "num_blocks=%d: cpu_preprocess=%.1fms, device_exec=%.1fms",
            len(grid_rows),
            sum(tokens_per_image),
            assignment.block_size,
            assignment.num_blocks,
            (t_preprocess - t_start) * 1000,
            (time.perf_counter() - t_preprocess) * 1000,
        )

    def get_encoder(self) -> nn.Module | None:
        """Return the vision tower. None on a language-only pool."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only inputs of the vision tower for one bucket.

        The runner adds ``encoder_cache_buffer``. The dtypes are those of
        ``embed_multimodal``: BF16 pixels, FP32 RoPE tables.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        merged_bs = block_size // vc.spatial_merge_size**2

        def zeros(*shape, dtype):
            return torch.zeros(*shape, dtype=dtype, device=device)

        return {
            "pixel_values": zeros(
                num_blocks, block_size, vc.patch_dim, dtype=torch.bfloat16
            ),
            "cos": zeros(num_blocks, block_size, vc.head_dim, dtype=torch.float32),
            "sin": zeros(num_blocks, block_size, vc.head_dim, dtype=torch.float32),
            "bound_min": zeros(num_blocks, block_size, 1, dtype=torch.int32),
            "bound_max": zeros(num_blocks, block_size, 1, dtype=torch.int32),
            "write_indices": zeros(num_blocks * merged_bs, dtype=torch.int64),
        }

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank KV head count <<<

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.language_model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            name = f"layers.{i}.self_attn"
            if name not in kv_caches:
                raise KeyError(f"The KV cache of layer {name} is not initialized.")
            layer.self_attn.k_cache = kv_caches[name][0]
            layer.self_attn.v_cache = kv_caches[name][1]

    # ── Weight loading ──────────────────────────────────────────────────

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Return the text parameter name to checkpoint key mappings.

        Example:
            >>> m = MageVLForConditionalGeneration.build_text_weight_mappings(36, False)
            >>> m["lm_head.weight"]
            'lm_head.weight'
        """
        p = HF_TEXT_PREFIX
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{p}.layers.{i}"
            ours = f"language_model.layers.{i}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.{x}_proj.weight" for x in "qkv"
            ]
            mappings[f"{ours}.self_attn.o_proj_weight"] = (
                f"{hf}.self_attn.o_proj.weight"
            )
            mappings[f"{ours}.self_attn.q_layernorm.weight"] = (
                f"{hf}.self_attn.q_norm.weight"
            )
            mappings[f"{ours}.self_attn.k_layernorm.weight"] = (
                f"{hf}.self_attn.k_norm.weight"
            )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                mappings[f"{ours}.{norm}.weight"] = f"{hf}.{norm}.weight"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mappings[f"{ours}.mlp.{proj}_weight"] = f"{hf}.mlp.{proj}.weight"
        mappings["language_model.embed_tokens.weight"] = f"{p}.embed_tokens.weight"
        mappings["language_model.norm.weight"] = f"{p}.norm.weight"
        mappings["lm_head.weight"] = (
            f"{p}.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text and vision weights of this rank.

        >>> PARALLELISM: the weight loaders shard each tensor for its rank <<<
        The vision weights follow the vision TP group.

        Raises:
            RuntimeError: If the checkpoint has no tensor for a text parameter.
        """
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers), self.text_config.tie_word_embeddings
            )
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            result = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device, strict=False
            )
            # The vision parameters load below, from the vision TP group.
            missing = [k for k in result.missing_keys if not k.startswith("visual.")]
            if missing:
                raise RuntimeError(
                    f"The checkpoint has no tensors for {missing[:4]}. Supply the "
                    "Mage-VL checkpoint."
                )
            state_dict = result.state_dict
            target_dtype = self.text_config.torch_dtype
            for name, tensor in state_dict.items():
                if tensor.dtype != target_dtype:
                    state_dict[name] = tensor.to(target_dtype)
            self.load_state_dict(state_dict, strict=False, assign=True)

        if not self.mm_language_model_only:
            self.visual.load_weights(checkpoint_path, device="cpu", cache_dir=cache_dir)
