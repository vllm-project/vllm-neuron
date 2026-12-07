# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Bee-8B multimodal model (BF16): SigLIP, projector and the Qwen3-8B text decoder.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Bee specific.

Structure:
  - ``BeeTextModel`` (``text_model.py``): the Qwen3 backbone with the image merge
    from the encoder cache in prefill.
  - ``BeeVisionModel`` (``vision_encoder.py``): the SigLIP tower, the projector
    and the anyres pack, which write the image rows into the on-device encoder
    cache.
  - ``BeeForConditionalGeneration``: the LM head, the on-device sampler, the
    host side of the image encode (``embed_multimodal``), the KV-cache spec and
    the weight loading.

The text decoder uses standard 1D RoPE. Bee does not use M-RoPE, so the runner
does not pass ``rotary_position_ids``.
"""

from __future__ import annotations

import logging
import math
import time as _time

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.utils import record_function_or_nullcontext

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader_with_padding,
)

from .anyres import (
    NUM_TAPS,
    build_image_gather,
    get_num_tiles,
    get_packed_grid,
    resolve_gather_sentinels,
    unfold_tiles,
)
from .config import BeeConfig, BeeTextConfig
from .text_model import BeeTextModel
from .vision_encoder import BeeVisionModel

logger = logging.getLogger(__name__)

HF_TEXT_PREFIX = "model.language_model"


def gather_rows_for_blocks(
    num_blocks: int, tokens_per_tile: int, grid_length: int
) -> int:
    """Return the packed-row capacity of an encoder call with ``num_blocks`` tiles.

    <-- MODEL-SPECIFIC: the packed grid adds at most one newline row for each
    patch row, so an image with T tiles gives fewer than T * (729 + 27) rows.
    """
    return num_blocks * (tokens_per_tile + grid_length)


def build_encoder_chunk_inputs(
    items: list[tuple[torch.Tensor, object, int]],
    item_block_ids: list[list[int]],
    num_blocks: int,
    vision_config,
    cache_block_size: int,
    scratch_base: int,
) -> dict[str, torch.Tensor]:
    """Make the host inputs of one encoder call.

    <-- MODEL-SPECIFIC: Bee anyres tiles and the packed-grid gather.

    Args:
        items: One ``(pixel_values [T, 3, S, S], PackedGrid, num_rows)`` for each
            image in the call.
        item_block_ids: The encoder cache block IDs of each image.
        num_blocks: The tile count of the bucket.
        vision_config: BeeVisionConfig.
        cache_block_size: The row count of one encoder cache block.
        scratch_base: The first row of the scratch block. Unused gather rows
            write to the scratch block.

    Returns:
        The keyword inputs of ``BeeVisionModel.forward`` without
        ``encoder_cache_buffer``. ``gather_idx`` is int32 with resolved
        sentinels.
    """
    tpt = vision_config.tokens_per_tile
    g = vision_config.grid_length
    m = gather_rows_for_blocks(num_blocks, tpt, g)
    patch_dim = vision_config.num_channels * vision_config.patch_size**2

    pixels = torch.zeros(num_blocks, tpt, patch_dim, dtype=torch.bfloat16)
    bound_min = torch.zeros(num_blocks, tpt, 1, dtype=torch.int32)
    # Unused blocks also attend to [0, 729), so that they give no NaN.
    bound_max = torch.full((num_blocks, tpt, 1), tpt, dtype=torch.int32)
    gather_idx = torch.full((NUM_TAPS, m), -2, dtype=torch.int64)
    gather_weight = torch.zeros(NUM_TAPS, m, dtype=torch.float32)
    write_indices = scratch_base + torch.arange(m, dtype=torch.int64) % cache_block_size

    tile_cursor = 0
    row_cursor = 0
    for (pv, grid, n), block_ids in zip(items, item_block_ids):
        t = pv.shape[0]
        pixels[tile_cursor : tile_cursor + t] = unfold_tiles(
            pv.to(torch.bfloat16), vision_config.patch_size, g
        )
        idx_i, w_i = build_image_gather(grid, tile_cursor * tpt, g)
        gather_idx[:, row_cursor : row_cursor + n] = idx_i
        gather_weight[:, row_cursor : row_cursor + n] = w_i
        block_ids = torch.as_tensor(block_ids, dtype=torch.int64)
        k = torch.arange(n, dtype=torch.int64)
        write_indices[row_cursor : row_cursor + n] = (
            block_ids[k // cache_block_size] * cache_block_size + k % cache_block_size
        )
        tile_cursor += t
        row_cursor += n

    gather_idx = resolve_gather_sentinels(gather_idx, num_blocks * tpt).to(torch.int32)
    return {
        "pixel_values": pixels,
        "gather_idx": gather_idx,
        "gather_weight": gather_weight,
        "bound_min": bound_min,
        "bound_max": bound_max,
        "write_indices": write_indices,
    }


class BeeForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """Bee multimodal model with the language modeling head."""

    def __init__(self, config: BeeConfig) -> None:
        super().__init__()
        self.config = config
        self.text_config: BeeTextConfig = config.text_config

        self.visual = BeeVisionModel(config, dtype=torch.bfloat16)
        self.language_model = BeeTextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: column-parallel LM head, sharded on the vocab <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            self.text_config.hidden_size,
            self.text_config.vocab_size,
            bias=False,
            dtype=self.text_config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
            weight_layout="in_out",
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=1,
                shard_size=self.text_config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
                pad_dim=0,
                padded_size=self.text_config.hidden_size,
                unpadded_size=self.text_config.hidden_size,
            ),
        )
        self.sampler = None
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    # ── Per-graph compiler arguments ────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        Compile the decode graph and the encoder graph at ``-O3``, the same
        policy as Qwen3-VL. Prefill keeps the base level. An explicit
        ``--optimization-level`` from the caller wins, because the runner then
        does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Open a libtorch scope with the resolved arguments of one graph."""
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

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
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]
        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is not a multiple of the TP degree "
                f"{self.world_size}, or is not larger than it. Use a prefill bucket "
                "that divides by the TP degree."
            )

        hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states_for_logits)

        # Without on-device sampling, the LM head gathers the full vocabulary.
        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        # >>> PARALLELISM: gather the vocab shards for the returned logits <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    # ── Vision encoder ──────────────────────────────────────────────────

    def _bucket_blocks(self, encoder_neuron_config: EncoderNeuronConfig) -> list[int]:
        block = encoder_neuron_config.encoder_attention_block_size
        return sorted(
            math.ceil(b / block)
            for b in encoder_neuron_config.num_encoder_input_buckets
        )

    def _check_encoder_block_size(
        self, encoder_neuron_config: EncoderNeuronConfig
    ) -> None:
        tpt = self.config.vision_config.tokens_per_tile
        if encoder_neuron_config.encoder_attention_block_size != tpt:
            raise ValueError(
                f"encoder_attention_block_size is "
                f"{encoder_neuron_config.encoder_attention_block_size}. Bee needs one "
                f"tile in each attention block. Set encoder_attention_block_size to "
                f"{tpt}."
            )

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        image_sizes: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode images and write the packed embeddings to the encoder cache.

        Args:
            pixel_values: ``[B, P, 3, 384, 384]`` or a list of ``[P_i, 3, 384, 384]``.
                ``P`` can be larger than the tile count of an image (batch pad).
            image_sizes: ``[B, 2]`` original ``(height, width)`` of each image.
            encoder_cache: EncoderCacheBlocks instance.
            mm_hashes: One mm_hash for each image, in order.
        """
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Bee on Neuron does not accept image_embeds. Send pixel_values."
            )
        if pixel_values is None or image_sizes is None:
            raise ValueError(
                "embed_multimodal needs pixel_values and image_sizes. Send an image "
                "through the Bee processor."
            )

        cfg = self.config
        vc = cfg.vision_config
        enc_cfg = vc.neuron_config
        self._check_encoder_block_size(enc_cfg)
        tpt = vc.tokens_per_tile
        g = vc.grid_length
        cache = encoder_cache
        cache_bs = cache.block_size
        t_start = _time.perf_counter()

        sizes = [
            (int(h), int(w))
            for h, w in torch.as_tensor(image_sizes).reshape(-1, 2).tolist()
        ]
        if isinstance(pixel_values, torch.Tensor) and pixel_values.dim() == 4:
            pixel_values = [pixel_values]
        pixel_list = list(pixel_values)
        if len(pixel_list) != len(sizes) or len(sizes) != len(mm_hashes):
            raise ValueError(
                f"embed_multimodal got {len(pixel_list)} pixel items, {len(sizes)} "
                f"image sizes and {len(mm_hashes)} mm_hashes. Supply one of each "
                "for each image."
            )

        bucket_blocks = self._bucket_blocks(enc_cfg)
        max_blocks = bucket_blocks[-1]

        # 1. Compute the geometry and check each image before any allocation.
        items = []
        for pv, size in zip(pixel_list, sizes):
            if pv.dim() == 5:
                pv = pv.squeeze(0)
            tiles = get_num_tiles(size, cfg.image_grid_pinpoints, vc.image_size)
            if pv.shape[0] < tiles:
                raise ValueError(
                    f"An image of size {size} needs {tiles} tiles, but pixel_values "
                    f"has {pv.shape[0]}. Use the Bee processor for the image."
                )
            if tiles > max_blocks:
                raise ValueError(
                    f"An image of size {size} needs {tiles} tiles, but the largest "
                    f"encoder bucket holds {max_blocks}. Add a larger bucket to "
                    "num_encoder_input_buckets."
                )
            grid = get_packed_grid(
                size, cfg.image_grid_pinpoints, vc.image_size, g, cfg.max_num_patches
            )
            items.append((pv[:tiles], grid, tpt + grid.num_grid_tokens))

        # 2. Allocate the encoder cache blocks of each image.
        item_block_ids = [
            cache.allocate(h, EncoderCacheBlocks.dense_tokens_per_block(n, cache_bs))
            for h, (_, _, n) in zip(mm_hashes, items)
        ]

        # 3. Split the images into encoder calls that fit the largest bucket.
        chunks: list[list[int]] = []
        cur: list[int] = []
        cur_tiles = 0
        for i, (pv, _, _) in enumerate(items):
            if cur and cur_tiles + pv.shape[0] > max_blocks:
                chunks.append(cur)
                cur, cur_tiles = [], 0
            cur.append(i)
            cur_tiles += pv.shape[0]
        if cur:
            chunks.append(cur)

        device = next(self.visual.parameters()).device
        scratch_base = cache.scratch_block_id * cache_bs
        for chunk in chunks:
            total_tiles = sum(items[i][0].shape[0] for i in chunk)
            nb = next(b for b in bucket_blocks if b >= total_tiles)
            inputs = build_encoder_chunk_inputs(
                [items[i] for i in chunk],
                [item_block_ids[i] for i in chunk],
                nb,
                vc,
                cache_bs,
                scratch_base,
            )

            with record_function_or_nullcontext("embed_multimodal: device_execution"):
                with self._scoped_compiler_args("encoder"):
                    self.visual(
                        inputs["pixel_values"].to(device),
                        inputs["gather_idx"].to(device),
                        inputs["gather_weight"].to(device),
                        inputs["bound_min"].to(device),
                        inputs["bound_max"].to(device),
                        cache.buffer,
                        inputs["write_indices"].to(device),
                    )

        logger.debug(
            "[embed_multimodal] %d images in %d encoder calls: %.1f ms",
            len(items),
            len(chunks),
            (_time.perf_counter() - t_start) * 1000,
        )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower, for the encoder warmup of the runner."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only inputs for the vision forward of one bucket.

        The worker adds ``encoder_cache_buffer``.
        """
        self._check_encoder_block_size(encoder_neuron_config)
        vc = self.config.vision_config
        tpt = vc.tokens_per_tile
        nb = math.ceil(bucket / encoder_neuron_config.encoder_attention_block_size)
        m = gather_rows_for_blocks(nb, tpt, vc.grid_length)
        patch_dim = vc.num_channels * vc.patch_size**2
        return {
            "pixel_values": torch.zeros(
                nb, tpt, patch_dim, dtype=torch.bfloat16, device=device
            ),
            "gather_idx": torch.zeros(NUM_TAPS, m, dtype=torch.int32, device=device),
            "gather_weight": torch.zeros(
                NUM_TAPS, m, dtype=torch.float32, device=device
            ),
            "bound_min": torch.zeros(nb, tpt, 1, dtype=torch.int32, device=device),
            "bound_max": torch.zeros(nb, tpt, 1, dtype=torch.int32, device=device),
            "write_indices": torch.zeros(m, dtype=torch.int64, device=device),
        }

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "BeeForConditionalGeneration":
        config = BeeConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV cache ────────────────────────────────────────────────────────
    # >>> PARALLELISM: KV spec uses per-rank head counts (TP-sharded) <<<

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
                    f"The KV cache of layer {layer_name} is not initialized. Make "
                    "sure that get_kv_spec gives this layer."
                )
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]

    # ── Weight loading ──────────────────────────────────────────────────

    def build_text_weight_mappings(self) -> dict[str, str | list[str]]:
        """Map each text parameter name to its HF checkpoint key or keys."""
        mappings: dict[str, str | list[str]] = {}
        for layer_id in range(self.text_config.num_hidden_layers):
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
            mappings[f"{ours}.self_attn.q_norm.weight"] = (
                f"{hf}.self_attn.q_norm.weight"
            )
            mappings[f"{ours}.self_attn.k_norm.weight"] = (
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
        # <-- MODEL-SPECIFIC: tie_word_embeddings is False for Bee-8B.
        mappings["lm_head.weight"] = (
            f"{HF_TEXT_PREFIX}.embed_tokens.weight"
            if self.text_config.tie_word_embeddings
            else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text weights (text TP group) and the vision weights (encoder TP group).

        >>> PARALLELISM: the weight loaders shard the tensors for this rank <<<

        The vision tower, the projector and the newline load on the host CPU
        and move to the device with the rest of the model.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self.build_text_weight_mappings(),
            device,
            strict=False,
        ).state_dict
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        self.visual.load_weights(
            checkpoint_path, device="cpu", cache_dir=cache_dir, cpu_mode=True
        )
