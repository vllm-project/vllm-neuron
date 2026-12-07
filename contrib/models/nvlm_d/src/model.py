# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NVLM-D: InternViT-6B, the ``mlp1`` projector and a Qwen2 text decoder.

The vision tower writes the image rows into the on-device encoder cache
(``embed_multimodal``). The text prefill then merges the cache rows into the
token embeddings at the ``<|vision_pad|>`` positions
(``merge_multimodal_embeddings`` in ``text_model.py``).

The computation follows the checkpoint's own code (``modeling_nvlm_d.py`` and
``modeling_intern_vit.py`` of nvidia/NVLM-D-72B) and the transformers
``Qwen2ForCausalLM`` that it builds from ``llm_config``.

>>> PARALLELISM <<<
- The text decoder uses the vLLM TP group (TP and SP).
- The vision tower uses the encoder TP group and the encoder DP group.

Encoder cache layout
--------------------
The plugin reads the encoder-cache hooks of a model (``SupportsSpatialMerge``,
``SupportsEncoderCacheLayout``, ``SupportsEncoderBudget``) through its own
model registry, which does not hold contrib models. For this model it uses its
defaults: a merge factor of 1, so one cache block holds
``encoder_attention_block_size`` rows (1152), and no per-step encoder budget.
``embed_multimodal`` follows that layout: an image fills its cache blocks
densely and leaves the tail of its last block unused (the model runner reads
only the real rows of each block), and the images of one call run as several
encoder runs when they do not fit the largest bucket together.
"""

from __future__ import annotations

import logging
import time as _time

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.utils import record_function_or_nullcontext

from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .config import NVLMDConfig
from .packing import (
    blocks_for_bucket,
    build_tile_bounds,
    build_write_indices,
    dense_tokens_per_block,
    encoder_runs,
    image_cache_rows,
    max_tiles_per_run,
    select_num_blocks,
    split_tiles_per_item,
)
from .text_model import NVLMDTextForCausalLM
from .vision_encoder import NVLMDVisionModel, padded_block_size, patchify

logger = logging.getLogger(__name__)


class NVLMDModel(nn.Module, SupportsEncoderWarmup):
    """NVLM-D vision-language model for the native Neuron runner.

    ``language_model`` is the Qwen2 decoder with the LM head and the sampler.
    ``visual`` is the vision tower with ``mlp1``.
    """

    def __init__(self, config: NVLMDConfig) -> None:
        super().__init__()
        self.config = config
        self.text_config = config.text_config

        self.visual = NVLMDVisionModel(config.vision_config, dtype=torch.bfloat16)
        self.language_model = NVLMDTextForCausalLM(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

    # ------------------------------------------------------------------
    # Text forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the text decoder. A prefill with an image merges the cache rows."""
        # <-- MODEL-SPECIFIC: NVLM-D uses 1D RoPE. The runner gives
        # rotary_position_ids only to an M-RoPE model, so it is not used.
        del rotary_position_ids
        return self.language_model(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
            sampling_params=sampling_params,
            spec_decode_metadata=spec_decode_metadata,
            logit_mask=logit_mask,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

    # ------------------------------------------------------------------
    # Per-graph compiler arguments
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Return the neuronx-cc arguments of one graph.

        The decode graph and the encoder graph compile at ``-O3``, as in
        Qwen3-VL. The prefill graph keeps the base level. An explicit
        ``--optimization-level`` from the caller wins, because the runner then
        does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope the resolved compiler arguments of one graph."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Vision encoder
    # ------------------------------------------------------------------

    def get_encoder(self) -> nn.Module | None:
        """Return the vision tower that the encoder warmup compiles."""
        return self.visual

    def _encoder_layout(self) -> tuple[EncoderNeuronConfig, int]:
        vc = self.config.vision_config
        enc = vc.neuron_config
        if enc is None:
            raise ValueError(
                "NVLM-D has no encoder NeuronConfig. Set encoder_neuron_config "
                "in additional_config."
            )
        block_size = enc.encoder_attention_block_size
        need = padded_block_size(vc.num_patches + 1)
        if block_size is None or block_size < need:
            raise ValueError(
                f"encoder_attention_block_size is {block_size}. NVLM-D puts one "
                f"tile of {vc.num_patches + 1} rows in each block. Set "
                f"encoder_attention_block_size to {need}."
            )
        return enc, block_size

    def embed_multimodal(
        self,
        pixel_values_flat: torch.Tensor | None = None,
        image_num_patches: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the image tiles and write the image rows into the encoder cache.

        Args:
            pixel_values_flat: ``[total_tiles, 3, 448, 448]``. The tiles of all
                images, in order.
            image_num_patches: ``[num_images]``. The tile count of each image.
            encoder_cache: The ``EncoderCacheBlocks`` of the runner.
            mm_hashes: The mm_hash of each image, in order.
            **kwargs: Other processor fields. Precomputed ``image_embeds``
                raise an error.
        """
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for NVLM-D on Neuron. "
                "Supply the image pixels."
            )
        if pixel_values_flat is None or image_num_patches is None:
            raise ValueError(
                "embed_multimodal got no pixel_values_flat or no "
                "image_num_patches. NVLM-D supports image inputs only."
            )
        enc, block_size = self._encoder_layout()

        tiles_per_image = split_tiles_per_item(image_num_patches)
        num_tiles = sum(tiles_per_image)
        if pixel_values_flat.shape[0] != num_tiles:
            raise ValueError(
                f"pixel_values_flat has {pixel_values_flat.shape[0]} tiles, but "
                f"image_num_patches gives {num_tiles}. Check the processor output."
            )
        if mm_hashes is None or len(mm_hashes) != len(tiles_per_image):
            raise ValueError(
                f"embed_multimodal got {0 if mm_hashes is None else len(mm_hashes)} "
                f"mm_hashes for {len(tiles_per_image)} images. Give one mm_hash "
                "for each image."
            )

        # Check every image before the first allocation, so a rejected image
        # leaves no allocated blocks behind.
        buckets = enc.num_encoder_input_buckets or []
        runs = encoder_runs(
            tiles_per_image, max_tiles_per_run(buckets, block_size, enc.dp_size)
        )
        starts = [0]
        for tiles in tiles_per_image:
            starts.append(starts[-1] + tiles)
        for run in runs:
            first, last = run[0], run[-1]
            self._encode_run(
                pixel_values_flat[starts[first] : starts[last + 1]],
                [tiles_per_image[i] for i in run],
                [mm_hashes[i] for i in run],
                encoder_cache,
            )

    def _encode_run(
        self,
        pixel_values_flat: torch.Tensor,
        tiles_per_image: list[int],
        mm_hashes: list[str],
        cache,
    ) -> None:
        """Run the encoder graph once for images that fit one bucket together."""
        vc = self.config.vision_config
        enc, block_size = self._encoder_layout()
        t_start = _time.perf_counter()
        num_tiles = sum(tiles_per_image)
        num_blocks = select_num_blocks(
            num_tiles, enc.num_encoder_input_buckets, block_size, enc.dp_size
        )

        # 1. Allocate the cache blocks of each image and map its rows. An image
        #    fills ceil(rows / cache block size) blocks densely.
        cbs = cache.block_size
        tpt = vc.tokens_per_tile
        image_rows = []
        for mm_hash, tiles in zip(mm_hashes, tiles_per_image):
            num_tokens = tiles * tpt
            block_ids = cache.allocate(mm_hash, dense_tokens_per_block(num_tokens, cbs))
            image_rows.append(image_cache_rows(block_ids, num_tokens, cbs))
        write_indices = build_write_indices(
            image_rows, num_tiles, num_blocks, tpt, cbs, cache.scratch_block_id
        )

        # 2. CPU layout: flat patches (pad blocks hold zeros) and the bounds.
        patches = patchify(pixel_values_flat.to(torch.bfloat16).cpu(), vc.patch_size)
        packed = torch.zeros(
            num_blocks, vc.num_patches, vc.patch_dim, dtype=torch.bfloat16
        )
        packed[:num_tiles] = patches
        bound_min, bound_max = build_tile_bounds(
            num_tiles, num_blocks, block_size, vc.num_patches + 1
        )
        t_preprocess = _time.perf_counter()

        # 3. Run the encoder graph. It writes into cache.buffer in place. Scope
        #    the "encoder" graph arguments, so the graph hashes to the same
        #    arguments as the warmup.
        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    packed.to(device),
                    bound_min.to(device),
                    bound_max.to(device),
                    cache.buffer,
                    write_indices.to(device),
                )
        t_device = _time.perf_counter()
        logger.debug(
            "[embed_multimodal] %d images, %d tiles, %d blocks: "
            "cpu_preprocess=%.1fms, device_exec=%.1fms",
            len(tiles_per_image),
            num_tiles,
            num_blocks,
            (t_preprocess - t_start) * 1000,
            (t_device - t_preprocess) * 1000,
        )

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only kwargs for ``self.visual`` at one bucket.

        The runner adds ``encoder_cache_buffer``.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        nb = blocks_for_bucket(bucket, block_size, encoder_neuron_config.dp_size)
        return {
            "pixel_patches": torch.zeros(
                nb, vc.num_patches, vc.patch_dim, dtype=torch.bfloat16, device=device
            ),
            "bound_min": torch.zeros(
                nb, block_size, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.zeros(
                nb, block_size, 1, dtype=torch.int32, device=device
            ),
            "write_indices": torch.zeros(
                nb * vc.tokens_per_tile, dtype=torch.int64, device=device
            ),
        }

    # ------------------------------------------------------------------
    # Builders, KV cache and weights
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> NVLMDModel:
        """Build the model from the HF config and the Neuron configs."""
        config = NVLMDConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    def get_kv_spec(self) -> KVSpec:
        return self.language_model.get_kv_spec()

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        self.language_model.bind_kv_cache(kv_caches)

    def load_weights(
        self,
        checkpoint_path: str,
        device: torch.device,
        cache_dir: str | None,
    ) -> None:
        """Load the text weights (text TP) and the vision weights (encoder TP).

        <-- MODEL-SPECIFIC: The text keys have the ``language_model.`` prefix.
        The vision keys start with ``vision_model.`` and ``mlp1.``.
        """
        self.language_model.load_weights(checkpoint_path, device, cache_dir)
        self.visual.load_weights(checkpoint_path, "cpu", cache_dir)
