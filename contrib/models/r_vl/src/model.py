# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
R-4B (RForConditionalGeneration) for the native vLLM Neuron route
=================================================================

R-4B is a LLaVA-OneVision style model: a SigLIP vision tower, a two-layer
projector, and a Qwen3-4B text decoder. Images use anyres crops (384 x 384)
with an unpad step and one ``image_newline`` token at the end of each feature
row.

- ``RTextModel`` (``text_model.py``) is the text decoder with the default 1D
  RoPE. The model runner gives the token positions; R-4B has no M-RoPE.
- ``RVisionModel`` (``vision_encoder.py``) is the SigLIP tower, the projector
  and the packing. It writes the packed image tokens into the on-device
  encoder cache.
- ``embed_multimodal`` computes the anyres layout on the host and runs the
  vision tower in cache-write mode. The prefill merges the cached image tokens
  into the token embeddings through ``encoder_slot_mapping``.

Limits:

- One image for each prompt. HF R-4B uses the anyres grid only when a batch
  item has exactly one image. With more images it uses only the base crop, and
  vLLM's processor does not model that case.
- No video input.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.utils import record_function_or_nullcontext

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
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader_with_padding,
)

from .anyres import compute_anyres_layout, crops_to_patches, packed_source_rows
from .config import RConfig
from .text_model import RTextModel
from .vision_encoder import RVisionModel

logger = logging.getLogger(__name__)

HF_TEXT_PREFIX = "model.language_model"

VIDEO_UNSUPPORTED = "R-4B on Neuron does not support video input. Send images only."


def validate_encoder_block_size(block_size: int, num_patches: int) -> None:
    """Check that one encoder block can hold one crop and its packed tokens.

    A block holds the 729 patch tokens of one crop. The packed output of an
    image must also fit in the blocks of its crops. This is true when the
    block size is a multiple of 128 and is at least the next multiple of 128
    above the patch count (768 for R-4B).

    Args:
        block_size: The encoder_attention_block_size.
        num_patches: The patch tokens of one crop (729).

    Raises:
        ValueError: If the block size is not valid.

    Example:
        >>> validate_encoder_block_size(768, 729)
    """
    min_size = math.ceil((num_patches + 1) / 128) * 128
    if block_size % 128 != 0 or block_size < min_size:
        raise ValueError(
            f"encoder_attention_block_size {block_size} is not valid for R-4B. "
            f"Use a multiple of 128 that is at least {min_size}."
        )


def select_vision_blocks(
    total_crops: int, buckets: list[int], block_size: int, dp_size: int
) -> int:
    """Return the block count of the smallest encoder graph that holds the crops.

    One crop takes one attention block. A bucket of ``b`` rows compiles
    ``compiled_block_count(b, block_size, dp_size)`` blocks.

    Raises:
        ValueError: If no bucket holds the crops.

    Example:
        >>> select_vision_blocks(3, [3840], 768, 16)
        16
    """
    for bucket in sorted(buckets):
        num_blocks = compiled_block_count(bucket, block_size, dp_size)
        if num_blocks >= total_crops and bucket >= total_crops * block_size:
            return num_blocks
    raise ValueError(
        f"{total_crops} crops need {total_crops} encoder blocks of {block_size} "
        f"rows, more than the largest encoder bucket ({max(buckets)}) holds. "
        "Increase num_encoder_input_buckets."
    )


def build_vision_group_inputs(
    vision_config,
    layouts: list,
    crops: list[torch.Tensor],
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Build the vision tower inputs for one group of images (host side).

    The crops of image k sit in consecutive encoder blocks that start at
    ``first_blocks[k]``. The packed tokens of image k are in the output rows
    ``[first_blocks[k] * block_size, first_blocks[k] * block_size + num_tokens)``.

    Args:
        vision_config: The RVisionConfig. Its neuron_config gives the encoder
            buckets and the encoder DP degree.
        layouts: The AnyresLayout of each image.
        crops: The real crops of each image, ``[num_crops, 3, 384, 384]``.
        block_size: The encoder attention block size.

    Returns:
        (pixel_patches, bound_min, bound_max, gather_index, first_blocks).

    Example:
        >>> inputs = build_vision_group_inputs(vc, [lay], [crops], 768)
        >>> inputs[0].shape[1:]
        torch.Size([768, 588])
    """
    vc = vision_config
    enc_nc = vc.neuron_config
    side = vc.patches_per_side
    num_patches = vc.num_patches

    total_crops = sum(lay.num_crops for lay in layouts)
    num_blocks = select_vision_blocks(
        total_crops, enc_nc.num_encoder_input_buckets, block_size, enc_nc.dp_size
    )
    newline_row = num_blocks * block_size

    pixel_patches = torch.zeros(
        num_blocks, block_size, vc.patch_dim, dtype=torch.bfloat16
    )
    bound_min = torch.zeros(num_blocks, block_size, 1, dtype=torch.int32)
    bound_max = torch.full((num_blocks, block_size, 1), num_patches, dtype=torch.int32)
    gather_index = torch.full(
        (num_blocks * block_size,), newline_row, dtype=torch.int64
    )

    first_blocks = []
    first_block = 0
    for lay, item in zip(layouts, crops):
        patches = crops_to_patches(item.to(torch.float32), vc.patch_size)
        pixel_patches[first_block : first_block + lay.num_crops, :num_patches] = (
            patches.to(torch.bfloat16)
        )
        src = packed_source_rows(lay, first_block, block_size, side, newline_row)
        out0 = first_block * block_size
        gather_index[out0 : out0 + lay.num_tokens] = src
        first_blocks.append(first_block)
        first_block += lay.num_crops
    return pixel_patches, bound_min, bound_max, gather_index, first_blocks


class RForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """R-4B multimodal model: SigLIP vision tower and Qwen3 text decoder."""

    def __init__(self, config: RConfig):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        encoder_neuron_config = config.vision_config.neuron_config
        if encoder_neuron_config is not None:
            validate_encoder_block_size(
                encoder_neuron_config.encoder_attention_block_size,
                config.vision_config.num_patches,
            )
        self.visual = RVisionModel(
            config.vision_config,
            text_hidden_size=config.text_config.hidden_size,
            dtype=torch.bfloat16,
        )
        self.language_model = RTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        tc = config.text_config
        # >>> PARALLELISM: column-parallel LM head, sharded on the vocab <<<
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
    ) -> "RForConditionalGeneration":
        """Build the model from the HF config and the NeuronConfigs."""
        return cls(
            RConfig.from_configs(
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
        """Run one prefill or decode step.

        ``rotary_position_ids`` is ignored: R-4B uses 1D RoPE over
        ``positions``, and the model runner gives no M-RoPE positions for it.
        """
        positions = positions.to(torch.int32)
        meta = attn_metadata["layers.0.self_attn"]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        num_tokens = input_ids.shape[0]
        if is_prefill and (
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

        # >>> PARALLELISM: gather the sharded logits for the logprobs <<<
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

    # ── Vision encoder ──────────────────────────────────────────────────

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_sizes: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode images and write the packed embeddings into the encoder cache.

        Args:
            pixel_values: The crops of each image. A tensor
                ``[num_images, max_crops, 3, 384, 384]`` or a list of
                ``[num_crops_i, 3, 384, 384]`` tensors. The crops past the
                real crop count of an image are batch padding.
            image_sizes: ``[num_images, 2]`` original (height, width).
            encoder_cache: The ``EncoderCacheBlocks`` of the model runner.
            mm_hashes: One mm_hash for each image, in the same order.

        Raises:
            ValueError: If an input is missing, the counts do not agree, or one
                image needs more blocks than the largest encoder bucket. Every
                check runs before the first cache block is allocated.
        """
        if kwargs.get("pixel_values_videos") is not None:
            raise ValueError(VIDEO_UNSUPPORTED)
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for R-4B on Neuron. "
                "Send the image pixels."
            )
        if pixel_values is None or image_sizes is None or encoder_cache is None:
            raise ValueError(
                "embed_multimodal needs pixel_values, image_sizes and "
                "encoder_cache. Check the multimodal processor output."
            )
        sizes = [
            tuple(int(v) for v in s) for s in torch.as_tensor(image_sizes).tolist()
        ]
        if mm_hashes is None or len(mm_hashes) != len(sizes):
            raise ValueError(
                f"embed_multimodal got {len(sizes)} images and "
                f"{None if mm_hashes is None else len(mm_hashes)} mm_hashes. "
                "Give one mm_hash for each image."
            )

        cache = encoder_cache
        vc = self.config.vision_config
        enc_nc = vc.neuron_config
        block_size = enc_nc.encoder_attention_block_size
        if cache.block_size != block_size:
            raise ValueError(
                f"Encoder cache block size {cache.block_size} is not equal to "
                f"encoder_attention_block_size {block_size}. R-4B has no token "
                "merge, so the two values must be equal."
            )
        max_crops = max(enc_nc.num_encoder_input_buckets) // block_size
        side = vc.patches_per_side

        layouts = [
            compute_anyres_layout(
                s, self.config.image_grid_pinpoints, vc.image_size, side
            )
            for s in sizes
        ]
        crops = []
        for i, lay in enumerate(layouts):
            item = pixel_values[i]
            if item.shape[0] < lay.num_crops:
                raise ValueError(
                    f"Image {i} has {item.shape[0]} crops, but its anyres grid "
                    f"needs {lay.num_crops}. Check the image processor config."
                )
            if lay.num_crops > max_crops:
                raise ValueError(
                    f"Image {i} needs {lay.num_crops} encoder blocks, but the "
                    f"largest encoder bucket holds {max_crops}. Increase "
                    "num_encoder_input_buckets."
                )
            crops.append(item[: lay.num_crops])

        # Put the images in groups. Each group fits in the largest bucket.
        groups: list[list[int]] = []
        used = 0
        for i, lay in enumerate(layouts):
            if not groups or used + lay.num_crops > max_crops:
                groups.append([])
                used = 0
            groups[-1].append(i)
            used += lay.num_crops

        for group in groups:
            self._encode_group(group, layouts, crops, mm_hashes, cache, block_size)

    def _encode_group(self, group, layouts, crops, mm_hashes, cache, block_size):
        vc = self.config.vision_config
        group_layouts = [layouts[i] for i in group]
        (
            pixel_patches,
            bound_min,
            bound_max,
            gather_index,
            first_blocks,
        ) = build_vision_group_inputs(
            vc, group_layouts, [crops[i] for i in group], block_size
        )
        num_blocks = pixel_patches.shape[0]
        write_block_ids = torch.full(
            (num_blocks,), cache.scratch_block_id, dtype=torch.int64
        )

        for i, lay, first_block in zip(group, group_layouts, first_blocks):
            block_ids = cache.allocate(
                mm_hashes[i], cache.dense_tokens_per_block(lay.num_tokens, block_size)
            )
            # The packed tokens use at most as many blocks as the crops (see
            # validate_encoder_block_size), so they stay in the crop blocks.
            assert len(block_ids) <= lay.num_crops
            write_block_ids[first_block : first_block + len(block_ids)] = torch.tensor(
                block_ids, dtype=torch.int64
            )

        with record_function_or_nullcontext("embed_multimodal: device_execution"):
            device = next(self.visual.parameters()).device
            with self._scoped_compiler_args("encoder"):
                # The same keyword arguments as the encoder warmup.
                self.visual(
                    pixel_patches=pixel_patches.to(device),
                    bound_min=bound_min.to(device),
                    bound_max=bound_max.to(device),
                    gather_index=gather_index.to(device),
                    encoder_cache_buffer=cache.buffer,
                    write_block_ids=write_block_ids.to(device),
                )
        logger.debug(
            "[embed_multimodal] %d images, %d crops, %d blocks",
            len(group),
            sum(lay.num_crops for lay in group_layouts),
            num_blocks,
        )

    def get_encoder(self) -> nn.Module:
        """Return the vision tower that the encoder warmup compiles and calls."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only inputs for the vision tower warmup.

        The worker adds ``encoder_cache_buffer``. The write targets are block
        0, which no image owns while the warmup runs.
        """
        vc = self.config.vision_config
        block_size = encoder_neuron_config.encoder_attention_block_size
        num_blocks = compiled_block_count(
            bucket, block_size, encoder_neuron_config.dp_size
        )
        return {
            "pixel_patches": torch.zeros(
                num_blocks,
                block_size,
                vc.patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "bound_min": torch.zeros(
                num_blocks, block_size, 1, dtype=torch.int32, device=device
            ),
            "bound_max": torch.full(
                (num_blocks, block_size, 1),
                vc.num_patches,
                dtype=torch.int32,
                device=device,
            ),
            "gather_index": torch.zeros(
                num_blocks * block_size, dtype=torch.int64, device=device
            ),
            "write_block_ids": torch.zeros(
                num_blocks, dtype=torch.int64, device=device
            ),
        }

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the per-rank KV head count <<<

    def get_kv_spec(self) -> KVSpec:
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
        """Return the text parameter name -> checkpoint key mappings."""
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"
            ours = f"language_model.layers.{layer_id}"
            mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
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
        # The HF model ties lm_head to embed_tokens when tie_word_embeddings is
        # set, so the embedding is the LM head weight of the reference.
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if tie_word_embeddings
            else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text and vision weights from the checkpoint.

        Raises:
            RuntimeError: If a mapped text weight is missing.
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.text_config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        )
        missing = [
            n
            for n in result.missing_keys
            if n.startswith(("language_model.", "lm_head."))
        ]
        if missing:
            raise RuntimeError(
                f"Text weights are missing from the checkpoint: {missing[:8]}. "
                "Check the checkpoint path and revision."
            )
        rank_sharded = result.state_dict
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision tower uses the encoder TP group, not the text TP group.
        self.visual.load_weights(
            checkpoint_path, device="cpu", cpu_mode=True, cache_dir=cache_dir
        )
