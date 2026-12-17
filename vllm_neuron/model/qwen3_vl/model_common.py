# SPDX-License-Identifier: Apache-2.0
"""Shared, quantization-agnostic Qwen3-VL orchestration.

The BF16 (``model_bf16``) and native-MXFP8 (``model_mxfp8``) Qwen3-VL models
differ only in their per-projection compute graph (attention / MLP / decoder
layer) and in ``load_weights``. Everything else — the top-level multimodal
orchestration (LM-head + sampler wiring, vision encoding into the on-device
cache, KV-spec/bind, M-RoPE position computation, synthetic vision warmup
inputs), the text-backbone ``forward``, and the shared ``__init__`` wiring —
is identical and lives here as two mixins:

  - ``Qwen3VLGenerationMixin`` -> the top-level ``Qwen3VLForConditionalGeneration``
  - ``Qwen3VLTextBackboneForwardMixin`` -> the text backbone ``Qwen3VLTextModel``

Each mixin provides the shared ``forward`` plus an ``_init_*_common`` helper that
builds the shared attributes (``self.language_model``, ``self.lm_head``,
``self.visual``, ``self.tp_group``, ...); each model's ``__init__`` is a thin seam
that calls the helper with its own precision-specific class. The one field that
differs per quantization (the text-model / decoder-layer class) is passed in, so
the attribute contract has a single source of truth. Neither mixin defines
``__init__`` itself, so ``super().__init__()`` in the concrete class still
resolves to ``nn.Module.__init__``; each mixin must precede ``nn.Module`` in the
MRO so its ``forward`` overrides ``nn.Module``'s stub. A ``_check_*_attrs`` hook
run at the end of each ``_init_*_common`` fails loudly at construction if a
required attribute is missing, rather than an opaque ``AttributeError`` later in
``forward``.
"""

from __future__ import annotations

import itertools
import logging
import time as _time

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.utils import record_function_or_nullcontext
from transformers import PretrainedConfig

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import (
    compiled_block_count,
    NeuronConfig,
    EncoderNeuronConfig,
)
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from .config import Qwen3VLConfig, Qwen3VLTextConfig
from .vision_encoder_bf16 import Qwen3VLVisionModel
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from .utils.mrope import compute_mrope_positions
from .utils.vision_block_packing import (
    BlockAssignment,
    BlockPackBuffer,
    compute_block_bounds,
    compute_cache_scatter_indices,
    pack_into_blocks,
    pack_vision_run,
    split_items_for_bucket,
)
from .utils.vision_preprocessing import (
    compute_position_indices_and_weights,
    compute_rotary_pos_emb,
)

logger = logging.getLogger(__name__)


def _vision_pack_reserve_blocks(encoder_neuron_config) -> dict[int, int]:
    """Return the largest block count of each attention block size.

    Empty without buckets.
    """
    reserve: dict[int, int] = {}
    if encoder_neuron_config and encoder_neuron_config.num_encoder_input_buckets:
        for shape in encoder_neuron_config.get_encoder_graph_shapes():
            reserve[shape.block_size] = max(
                reserve.get(shape.block_size, 0), shape.num_blocks
            )
    return reserve


def _vision_pack_buffers(
    encoder_neuron_config,
) -> dict[int, dict[str, BlockPackBuffer]]:
    """Return the reused CPU pack buffers, one set for each attention block size.

    Each buffer reserves the largest block count of its size.
    """
    return {
        block_size: {
            name: BlockPackBuffer(reserve_blocks=reserve_blocks)
            for name in ("pixels", "cos", "sin", "idx", "weight")
        }
        for block_size, reserve_blocks in _vision_pack_reserve_blocks(
            encoder_neuron_config
        ).items()
    }


def _pixel_views_for_packing(
    pixel_values: torch.Tensor,
    tokens_per_source: list[int],
) -> list[torch.Tensor]:
    """Split flat pixels into one view per packing source (an image or a video frame).

    Raises:
        ValueError: If the pixel rows do not agree with the token counts.
    """
    if pixel_values.shape[0] != sum(tokens_per_source):
        raise ValueError(
            f"pixel_values has {pixel_values.shape[0]} rows, but the grid gives "
            f"{sum(tokens_per_source)} tokens. Supply pixels that agree with the "
            "grid."
        )
    return list(pixel_values.split(tokens_per_source))


def _pack_into_buffer(
    buffer: BlockPackBuffer,
    sources: list[torch.Tensor],
    assignment: BlockAssignment,
) -> torch.Tensor:
    """Pack ``[tokens, ...]`` sources into a view of the reused block buffer."""
    view = buffer.get(
        assignment.num_blocks,
        assignment.block_size,
        tuple(sources[0].shape[1:]),
        sources[0].dtype,
    )
    return pack_into_blocks(sources, assignment, view)


class Qwen3VLTextBackboneForwardMixin:
    """Quantization-agnostic ``forward`` + shared init for the Qwen3-VL text backbone.

    ``forward`` reads ``self.embed_tokens``, ``self.rotary_emb``, ``self.layers``,
    ``self.norm``, ``self.tp_group`` and ``self.rank``. Rather than trust each
    concrete ``__init__`` to build all of these consistently, the concrete
    ``Qwen3VLTextModel.__init__`` in both models is a thin seam that calls
    ``_init_backbone_common`` (below), passing its own decoder-layer class. This
    keeps the attribute contract in one place — a rename here changes both models
    at once — while leaving room to move a field back out if a future quantized
    backbone needs different sharding. Must precede ``nn.Module`` in the MRO so
    this ``forward`` overrides the stub.
    """

    # Attributes this mixin's forward() reads; verified by _check_backbone_attrs.
    _REQUIRED_BACKBONE_ATTRS = (
        "embed_tokens",
        "rotary_emb",
        "layers",
        "norm",
        "tp_group",
        "rank",
    )

    def _init_backbone_common(
        self, config: Qwen3VLTextConfig, decoder_layer_cls: type
    ) -> None:
        """Build the shared backbone attributes (embedding, decoder-layer stack,
        final norm, RoPE, TP group). ``decoder_layer_cls`` is the concrete
        (BF16 or MX) ``Qwen3VLTextDecoderLayer`` — the one field that differs per
        quantization — so the surrounding wiring stays identical across models."""
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                decoder_layer_cls(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # RMSNorm / RoPE are shared leaves (both models import them from model_bf16).
        from .model_bf16 import Qwen3VLTextRMSNorm, Qwen3VLTextRotaryEmbedding

        self.norm = Qwen3VLTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.embed_tokens.tp_size,
                is_storage_transposed=False,
            ),
        )
        self._check_backbone_attrs()

    def _check_backbone_attrs(self) -> None:
        """Fail loudly at construction if a required forward() attribute is
        missing, instead of an opaque AttributeError deep in forward()."""
        missing = [a for a in self._REQUIRED_BACKBONE_ATTRS if not hasattr(self, a)]
        if missing:
            raise AttributeError(
                f"{type(self).__name__} is missing attributes required by "
                f"Qwen3VLTextBackboneForwardMixin.forward: {missing}. "
                "Its __init__ must call _init_backbone_common (or set these)."
            )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        # <-- On-device encoder cache inputs (prefill-only)
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with optional vision inputs.

        Args:
            input_ids: Token IDs.
            positions: Sequential position IDs for attention mask and KV cache.
            attn_metadata: Attention metadata dict.
            rank: TP rank tensor.
            rotary_position_ids: 3D M-RoPE positions [3, T] for RoPE computation.
            encoder_embedding_buffer: On-device encoder cache buffer, shape
                ``[num_blocks, block_size, fat_dim]`` where
                fat_dim = out_hidden_size * (1 + num_deepstack_levels). The graph
                gathers the needed rows via ``index_select`` for scatter.
            encoder_slot_mapping: ``[num_tokens]`` int32 flat cache slot
                (``block_id * block_size + offset``) per batch position, or a
                value >= ``num_blocks * block_size`` for a text position.
        """
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Vision embedding merge (prefill only, decode has no vision inputs).
        deepstack_vision_embeds = None
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, deepstack_vision_embeds = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        position_embeddings = self.rotary_emb(
            rotary_position_ids, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

            if (
                deepstack_vision_embeds is not None
                and layer_idx < deepstack_vision_embeds.shape[0]
            ):
                hidden_states = hidden_states + deepstack_vision_embeds[layer_idx]

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to reconstruct full sequence <<<
        if is_prefill:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        return hidden_states


class Qwen3VLGenerationMixin:
    """Quantization-agnostic orchestration for ``Qwen3VLForConditionalGeneration``.

    Provides the top-level ``forward`` (LM head + sampler), vision encoding
    (``embed_multimodal`` / ``build_encoder_synthetic_inputs``), M-RoPE position
    computation, KV-cache spec/bind, and the ``from_configs`` builder. The concrete
    ``Qwen3VLForConditionalGeneration.__init__`` in both models is a thin seam that
    calls ``_init_generation_common`` (below), passing its own text-model class, so
    the attribute contract lives in one place. ``load_weights`` is intentionally NOT
    here — it is the one orchestration method that differs per quantization. Must
    precede ``nn.Module`` in the MRO so this ``forward`` overrides the stub.
    """

    # Attributes this mixin's methods read; verified by _check_generation_attrs.
    _REQUIRED_GENERATION_ATTRS = (
        "config",
        "text_config",
        "language_model",
        "lm_head",
        "sampler",
        "visual",
        "tp_group",
        "world_size",
        "rank",
        "on_device_sampling_config",
        "_gather_logits",
        "mm_encoder_only",
        "mm_language_model_only",
    )

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        This is the model's per-graph policy. The runner resolves it eagerly,
        one time per graph, before the cache hash: it passes the graph type, the
        example inputs, and the base argument list, and carries the returned
        list to the compiler (on the trace job for the parallel path, through a
        libtorch scope for the in-process path). Return the full argument list
        for that graph.

        ``base`` holds the arguments at the caller level. Derive the per-graph
        arguments from it. These arguments are a default, not an override: an
        explicit ``--optimization-level`` from the caller wins, so the runner
        does not call this policy and every graph keeps the caller level.

        Qwen3-VL compiles the plain decode graph and the encoder graph at
        ``-O3``. ``-O3`` disables neuronx-cc modular flow. The ``-O1`` default
        enables it, which adds a ``PSEUDO_FUNCTION_RETURN`` /
        ``EVENT_SEMAPHORE`` wrapper on each collective. ``-O3`` improves the
        latency of these graphs. Prefill keeps the base level.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        # TODO(compiler-args): to tune the jump-forward graph, resolve its
        # warmup and execute sites with graph_type "jf" in neuron_model_runner,
        # then add an `elif graph_type == "jf":` branch here.
        # TODO(compiler-args): to tune the spec-verify (draft-length target)
        # graph, resolve its sites with graph_type "spec_verify", then add an
        # `elif graph_type == "spec_verify":` branch here.
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope this graph's resolved compiler arguments for an in-process compile.

        Read the base arguments the runner stamped on the model, delegate to
        :meth:`compiler_args_for`, and open a libtorch scope with the result.
        Open a null scope (no override) when the runner did not enable per-graph
        tuning, so the base arguments apply.
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    def _init_generation_common(
        self, config: Qwen3VLConfig, text_model_cls: type
    ) -> None:
        """Build the shared top-level attributes (vision tower, text backbone, LM
        head, sampler, TP group, EPD role flags). ``text_model_cls`` is the concrete
        (BF16 or MX) ``Qwen3VLTextModel`` — the one field that differs per
        quantization — so the surrounding wiring stays identical across models."""
        # EPD construction-role flags, read off the vision NeuronConfig (both
        # False -> monolith: build both towers). The runner sets them and
        # validates mutual exclusion.
        encoder_neuron_config = (
            config.vision_config.neuron_config if config.vision_config else None
        )
        self.mm_encoder_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            encoder_neuron_config and encoder_neuron_config.mm_language_model_only
        )
        self.config = config
        self.text_config = config.text_config
        # Reused CPU buffers for the packed encoder inputs, one set for each
        # attention block size. Each reserves the largest bucket at its size.
        self._vision_pack_buffers = _vision_pack_buffers(encoder_neuron_config)

        # Vision encoder (skipped on a language-only PD pool)
        if not self.mm_language_model_only:
            pixel_norm = None
            if encoder_neuron_config is not None and (
                encoder_neuron_config.pixel_norm_scale is not None
            ):
                pixel_norm = (
                    encoder_neuron_config.pixel_norm_scale,
                    encoder_neuron_config.pixel_norm_shift,
                )
            self.visual = Qwen3VLVisionModel(
                config.vision_config, dtype=torch.bfloat16, pixel_norm=pixel_norm
            )
        else:
            self.visual = None

        if not self.mm_encoder_only:
            self.language_model = text_model_cls(config.text_config)
        else:
            self.language_model = None

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
            # >>> PARALLELISM: Column-parallel LM head <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                config.text_config.hidden_size,
                config.text_config.vocab_size,
                bias=False,
                dtype=config.text_config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )

            # >>> PARALLELISM: Shard lm_head on the vocab (output) dim <<<
            transposed = self.lm_head.weight_layout == "in_out"
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1 if transposed else 0,
                    shard_size=self.text_config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=transposed,
                    pad_dim=0 if transposed else 1,
                    padded_size=self.text_config.hidden_size,
                    unpadded_size=self.text_config.hidden_size,
                ),
            )

            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )
            else:
                self.sampler = None
        else:
            self.lm_head = None
            self.sampler = None

        self._check_generation_attrs()

    def _check_generation_attrs(self) -> None:
        """Fail loudly at construction if a required attribute is missing, instead
        of an opaque AttributeError deep in forward()/embed_multimodal()."""
        missing = [a for a in self._REQUIRED_GENERATION_ATTRS if not hasattr(self, a)]
        if missing:
            raise AttributeError(
                f"{type(self).__name__} is missing attributes required by "
                f"Qwen3VLGenerationMixin: {missing}. Its __init__ must call "
                "_init_generation_common (or set these)."
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        rotary_position_ids: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            rotary_position_ids=rotary_position_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # >>> PARALLELISM: Gather sharded logits for logprobs computation <<<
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

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Compute 3D M-RoPE positions for the given prompt.

        Called by the model runner during request initialization.

        Returns:
            (positions, delta) where positions is [3, seq_len] int64 tensor
            and delta is the offset for computing decode-phase positions.
        """
        return compute_mrope_positions(input_tokens, mm_features, self.config)

    # ── Vision Encoder ──────────────────────────────────────────────────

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
        """Encode images or videos and allocate+write into the on-device cache.

        Allocates cache blocks for each item based on its merged token count,
        then has the VE NEFF scatter-write directly into the cache buffer.
        No unpack step, no device→host transfer, no per-item split.

        Video reuses the image vision pipeline unchanged; only the kwarg names
        differ (pixel_values_videos / video_grid_thw). The runner supplies one
        modality pair per call, so the video pair is folded onto the image path.

        Args:
            pixel_values: [total_tokens, patch_dim] — flat across all images.
            image_grid_thw: [num_images, 3] — (T, H, W) per image.
            encoder_cache: EncoderCacheBlocks instance (provides buffer,
                allocate, scratch_block_id).
            mm_hashes: Per-item mm_hash identifiers, same order as items in the
                grid. Used for cache allocation.
            pixel_values_videos / video_grid_thw: video equivalents (one grid
                row per video, T frames).
        """
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        # The runner groups multimodal kwargs by modality, so exactly one pair
        # is supplied per call. Enforce it: silently dropping one modality would
        # only surface as wrong output far downstream.
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError(
                "embed_multimodal: cannot supply both pixel_values and "
                "pixel_values_videos in a single call; caller must group by "
                "modality."
            )
        # Video reuses the image path; fold it onto the image kwargs.
        is_video = pixel_values is None and pixel_values_videos is not None
        if is_video:
            pixel_values = pixel_values_videos
            image_grid_thw = video_grid_thw
        if pixel_values is None or image_grid_thw is None:
            raise ValueError(
                "embed_multimodal requires (pixel_values, image_grid_thw) or "
                "(pixel_values_videos, video_grid_thw)."
            )

        cache: EncoderCacheBlocks = encoder_cache
        vc = self.config.vision_config
        encoder_neuron_config = vc.neuron_config

        t_start = _time.perf_counter()

        head_dim = vc.hidden_size // vc.num_heads
        num_grid_per_side = int(vc.num_position_embeddings**0.5)
        merge_factor = vc.spatial_merge_size**2
        block_sizes = encoder_neuron_config.get_attention_block_sizes()
        # Encoder cache storage granularity (post-merger tokens), decoupled from
        # the attention block size. See EncoderCacheBlocks / _init_encoder_cache.
        encoder_cache_block_size = cache.block_size
        grid_rows = image_grid_thw.tolist()

        # A video is packed per FRAME, not as one T*H*W item: each [T,H,W] grid
        # row expands to T rows of [1,H,W]. Each frame is an independent item for
        # attention packing (FFD) and owns its own encoder cache block run. Rules:
        #   - A frame must fit within one attention block (per_frame H*W <=
        #     block_size) so its block-local attention stays complete: a frame is
        #     never split across attention blocks. (block_size % 128 == 0 is
        #     handled separately inside the vision encoder, which pads the
        #     attention sequence.)
        #   - Attention blocks may pack MULTIPLE frames/images together;
        #     compute_block_bounds isolates each via block-local attention bounds.
        #   - Encoder cache storage is separate: each frame occupies whole
        #     encoder cache blocks (divisibility enforced below), never shared
        #     with another frame.
        if is_video:
            frames_per_item = image_grid_thw[:, 0]
            grid_for_ve = image_grid_thw.repeat_interleave(frames_per_item, dim=0)
            grid_for_ve[:, 0] = 1
        else:
            grid_for_ve = image_grid_thw

        # The frames of one step can need more attention blocks than one
        # bucket holds (see split_items_for_bucket). Encode each run of items
        # in its own call. Do this before step 1 allocates any cache block.
        frame_tokens_per_item = [
            [h * w] * t if is_video else [t * h * w] for t, h, w in grid_rows
        ]
        runs = split_items_for_bucket(
            frame_tokens_per_item,
            block_sizes,
            encoder_neuron_config.num_encoder_input_buckets,
            dp_size=encoder_neuron_config.dp_size,
            buckets_by_size=encoder_neuron_config.get_buckets_by_block_size(),
        )
        if len(runs) > 1:
            pixel_key = "pixel_values_videos" if is_video else "pixel_values"
            grid_key = "video_grid_thw" if is_video else "image_grid_thw"
            row_ends = list(itertools.accumulate(sum(f) for f in frame_tokens_per_item))
            logger.info(
                "[embed_multimodal] %d items do not fit one bucket together. "
                "Encode them in %d runs.",
                len(grid_rows),
                len(runs),
            )
            for run in runs:
                first, last = run[0], run[-1]
                row_start = row_ends[first - 1] if first > 0 else 0
                self.embed_multimodal(
                    encoder_cache=encoder_cache,
                    mm_hashes=mm_hashes[first : last + 1],
                    **{
                        pixel_key: pixel_values[row_start : row_ends[last]],
                        grid_key: image_grid_thw[first : last + 1],
                    },
                )
            return

        tokens_per_image = grid_for_ve.prod(dim=1).tolist()
        total_tokens = sum(tokens_per_image)
        # 2-3. FFD packing and bucket selection (CPU), before step 1 allocates
        #    cache blocks. Then a run that no compiled graph holds leaves no
        #    orphan blocks. Multiple items/frames may share one attention block.
        #    compute_block_bounds isolates each via block-local bounds. FFD keeps
        #    each frame whole, so the packing can need more blocks than
        #    ceil(total_tokens / block_size). pack_vision_run uses the smallest
        #    block size that holds the largest frame, or a larger size if no
        #    bucket holds that packing. NeuronPlatform.validate_request rejects a
        #    request that no bucket can hold.
        _bucket, assignment = pack_vision_run(
            tokens_per_image,
            block_sizes,
            encoder_neuron_config.num_encoder_input_buckets,
            dp_size=encoder_neuron_config.dp_size,
            buckets_by_size=encoder_neuron_config.get_buckets_by_block_size(),
        )
        # Check the pixel rows before step 1 allocates cache blocks.
        pixel_sources = _pixel_views_for_packing(pixel_values, tokens_per_image)

        # Per-frame merged token counts. Each image/frame fills whole encoder
        # cache blocks with zero padding (the cache stores one image/frame per
        # block run). NeuronPlatform.validate_request rejects a user request
        # whose frame does not divide encoder_cache_block_size. Check again here,
        # before any cache block is allocated, for inputs that do not go through
        # validate_request (warmup, direct calls).
        frame_merged = [t // merge_factor for t in tokens_per_image]
        for f, fm in enumerate(frame_merged):
            if fm % encoder_cache_block_size != 0:
                raise ValueError(
                    f"Vision frame {f} has {fm} merged tokens, which is not a "
                    f"multiple of encoder_cache_block_size "
                    f"({encoder_cache_block_size}). Set encoder_cache_block_size "
                    f"to a value that divides the merged-token count of every "
                    f"image and frame. The value 1 always works."
                )

        # 1. Allocate encoder cache blocks per mm_hash. Each image/frame owns a
        #    contiguous run of frame_merged/encoder_cache_block_size fully-packed
        #    blocks (no frame shares a block); a video's mm_hash run is the
        #    concatenation of its frames' runs. Track, per VE frame, the encoder
        #    cache block ids it owns for the scatter-index build (step 6).
        per_item_encoder_cache_blocks: list[list[int]] = [[] for _ in tokens_per_image]
        frame_cursor = 0
        for i, (t, h, w) in enumerate(grid_rows):
            num_frames = t if is_video else 1
            item_frames = range(frame_cursor, frame_cursor + num_frames)
            tokens_per_block: list[int] = []
            for f in item_frames:
                n_blocks = frame_merged[f] // encoder_cache_block_size
                tokens_per_block.extend([encoder_cache_block_size] * n_blocks)
            block_ids = cache.allocate(mm_hashes[i], tokens_per_block)
            bcur = 0
            for f in item_frames:
                n_blocks = frame_merged[f] // encoder_cache_block_size
                per_item_encoder_cache_blocks[f] = block_ids[bcur : bcur + n_blocks]
                bcur += n_blocks
            frame_cursor += num_frames

        # 4. CPU preprocessing
        cos, sin = compute_rotary_pos_emb(grid_for_ve, head_dim, vc.spatial_merge_size)
        pos_emb_idx, pos_emb_weight = compute_position_indices_and_weights(
            grid_for_ve, num_grid_per_side, vc.spatial_merge_size
        )
        bound_min, bound_max = compute_block_bounds(
            tokens_per_image, assignment, grid_for_ve
        )

        # 5. Scatter into block layout (CPU), into the reused buffers.
        buffers = self._vision_pack_buffers[assignment.block_size]
        packed_pixels = _pack_into_buffer(buffers["pixels"], pixel_sources, assignment)
        packed_cos = _pack_into_buffer(
            buffers["cos"], list(cos.split(tokens_per_image)), assignment
        )
        packed_sin = _pack_into_buffer(
            buffers["sin"], list(sin.split(tokens_per_image)), assignment
        )
        # The encoder takes idx and weight channels first: [4, num_blocks, block_size].
        packed_idx = (
            _pack_into_buffer(
                buffers["idx"], list(pos_emb_idx.T.split(tokens_per_image)), assignment
            )
            .permute(2, 0, 1)
            .contiguous()
        )
        packed_weight = (
            _pack_into_buffer(
                buffers["weight"],
                list(pos_emb_weight.T.split(tokens_per_image)),
                assignment,
            )
            .permute(2, 0, 1)
            .contiguous()
        )

        t_preprocess = _time.perf_counter()

        # 6. Build the encoder-cache scatter index: map each merged VE output row
        #    to its slot in the encoder cache buffer. Real rows -> their frame's
        #    encoder cache blocks; padding/unused rows -> the scratch block.
        write_indices = compute_cache_scatter_indices(
            tokens_per_image,
            assignment,
            per_item_encoder_cache_blocks,
            vc.spatial_merge_size,
            encoder_cache_block_size,
            cache.scratch_block_id,
        )

        # 7. Move to device, dispatch VE in cache-write mode. Keep the copies
        # blocking: the next call reuses the CPU buffers. Scope the "encoder"
        # graph's resolved arguments, so the compiled encoder graph hashes to the
        # same arguments (-O3) as the capture and the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                visual_output = self.visual(
                    packed_pixels.to(device),
                    packed_idx.to(device),
                    packed_weight.to(device),
                    packed_cos.to(device),
                    packed_sin.to(device),
                    bound_min.to(device),
                    bound_max.to(device),
                    cache.buffer,
                    write_indices.to(device),
                )
        t_device = _time.perf_counter()
        fat_tensor = visual_output

        logger.debug(
            "[embed_multimodal] %d images, %d tokens, block_size=%d, "
            "num_blocks=%d: cpu_preprocess=%.1fms, device_exec=%.1fms",
            len(tokens_per_image),
            total_tokens,
            assignment.block_size,
            assignment.num_blocks,
            (t_preprocess - t_start) * 1000,
            (t_device - t_preprocess) * 1000,
        )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower. None on a language-only PD pool."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Construct shape-only tensors matching the vision encoder forward signature.

        Returns a kwargs dict that can be passed directly to model.visual(**kwargs).
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        patch_dim = (
            vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size
        )
        head_dim = vc.hidden_size // vc.num_heads
        spatial_merge_size = vc.spatial_merge_size

        # Pad num_encoder_attention_blocks to be divisible by dp_size for the
        # encoder's DP scatter.
        num_encoder_attention_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )

        # write_indices has one entry per merged VE output row (the graph flattens
        # [num_encoder_attention_blocks, merged_bs, fat_dim] before the scatter
        # into the encoder cache buffer). Shape-only zeros suffice for
        # tracing/warmup.
        merge_factor = spatial_merge_size**2
        merged_bs = block_size // merge_factor

        # With on-device normalization, the encoder takes raw uint8 pixels. The
        # warmup input must have the dtype of the real input, or the warmup
        # compiles a graph that no request uses.
        pixel_dtype = (
            torch.uint8
            if encoder_neuron_config.pixel_norm_scale is not None
            else torch.bfloat16
        )

        return {
            "pixel_values": torch.zeros(
                num_encoder_attention_blocks,
                block_size,
                patch_dim,
                dtype=pixel_dtype,
                device=device,
            ),
            "pos_emb_idx": torch.zeros(
                4,
                num_encoder_attention_blocks,
                block_size,
                dtype=torch.int32,
                device=device,
            ),
            "pos_emb_weight": torch.zeros(
                4,
                num_encoder_attention_blocks,
                block_size,
                dtype=torch.bfloat16,
                device=device,
            ),
            "cos": torch.zeros(
                num_encoder_attention_blocks,
                block_size,
                head_dim,
                dtype=torch.float32,
                device=device,
            ),
            "sin": torch.zeros(
                num_encoder_attention_blocks,
                block_size,
                head_dim,
                dtype=torch.float32,
                device=device,
            ),
            "bound_min": torch.zeros(
                num_encoder_attention_blocks,
                block_size,
                1,
                dtype=torch.int32,
                device=device,
            ),
            "bound_max": torch.zeros(
                num_encoder_attention_blocks,
                block_size,
                1,
                dtype=torch.int32,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_encoder_attention_blocks * merged_bs,
                dtype=torch.int64,
                device=device,
            ),
        }

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ):
        """Build model from HF config and NeuronConfig.

        For now, uses the same NeuronConfig for text. Vision NeuronConfig
        will be added when the vision encoder is implemented.
        """
        config = Qwen3VLConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV Cache Management ──────────────────────────────────────────────
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

    def get_kv_spec(self):
        if self.language_model is None:
            return KVSpec(layers=[])
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise Exception(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]
