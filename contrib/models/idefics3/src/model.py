# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Idefics3 multimodal model (BF16) on Neuron.

The text decoder is Llama 3 (``llama_text.py``). The vision path, a SigLIP
tower and the pixel-shuffle connector, is in ``vision_encoder.py``.

The vision path writes the image embeddings into the on-device encoder cache.
During prefill, ``merge_multimodal_embeddings`` reads the cache rows and writes
them at the ``<image>`` token positions.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    Idefics3-specific.

PARALLELISM SHARDING:
  Text: TP, with SP during prefill. The vocabulary (128259) is not a multiple
        of the TP size, so the embedding and the LM head pad the shard of each
        rank. The forward masks the pad logits.
  Vision: the encoder TP and encoder DP groups. See ``vision_encoder.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.functional.merge_multimodal_embeddings import (
    merge_multimodal_embeddings,
)
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .config import Idefics3Config
from .llama_text import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    LlamaTextConfig,
    wait_collective,
)
from .vision_encoder import Idefics3VisionModel, padded_patch_dim, unfold_patches

HF_TEXT_PREFIX = "model.text_model"


def image_cache_rows(
    block_ids: list[int], num_tiles: int, merged: int, block_size: int
) -> torch.Tensor:
    """Return the flat encoder-cache rows of the tokens of one image.

    The ``num_tiles * merged`` image tokens fill the image's blocks in order,
    ``block_size`` rows per block, so the last block can end in unused rows.
    This is the dense layout that the model runner reads back
    (``tokens_per_block`` of ``EncoderCacheBlocks.dense_tokens_per_block``),
    for any block size.

    Args:
        block_ids: The image's cache blocks, in order.
        num_tiles: Tiles of the image.
        merged: Image tokens per tile (169).
        block_size: Rows per cache block.

    Returns:
        int64 ``[num_tiles, merged]``: ``block_id * block_size + offset`` of
        each token of each tile.

    Example:
        >>> image_cache_rows([3, 7], 2, 3, 4).tolist()
        [[12, 13, 14], [15, 28, 29]]
    """
    k = torch.arange(num_tiles * merged, dtype=torch.int64)
    blocks = torch.as_tensor(block_ids, dtype=torch.int64)
    rows = blocks[k // block_size] * block_size + k % block_size
    return rows.reshape(num_tiles, merged)


def _check_text_neuron_config(nc: NeuronConfig | None) -> None:
    """Reject the text features that this model does not implement."""
    if nc is None:
        return
    for name in (
        "embedding_dp_size",
        "attention_dp_size",
        "mlp_dp_size",
        "lm_head_dp_size",
    ):
        value = getattr(nc, name, 1) or 1
        if value > 1:
            raise ValueError(
                f"Idefics3 does not support {name}={value}. Set {name} to 1."
            )
    if getattr(nc, "enable_structured_outputs", False):
        raise ValueError(
            "Idefics3 does not support structured outputs. The padded vocabulary "
            "does not match the structured-output mask. Disable structured outputs."
        )


class Idefics3TextModel(nn.Module):
    """Llama 3 text backbone with the multimodal embedding merge.

    >>> PARALLELISM: SP during prefill <<<
    """

    def __init__(self, config: LlamaTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group for SP <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # >>> PARALLELISM: vocabulary-sharded embedding (pads the last shard) <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding scatters to SP in prefill <<<
        hidden_states = wait_collective(
            self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank)
        )

        # <-- MODEL-SPECIFIC: image embedding merge (prefill only)
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                rank=self.tp_group.rank_in_group_tensor,
            )

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )
        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP all-gather to rebuild the full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = wait_collective(
                self.tp_group.all_gather(hidden_states, dim=0)
            )
        return hidden_states


class Idefics3ForConditionalGeneration(nn.Module, SupportsEncoderWarmup):
    """Idefics3 with the language modeling head and the vision path."""

    def __init__(self, config: Idefics3Config):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        nc = config.text_config.neuron_config
        _check_text_neuron_config(nc)

        self.visual = Idefics3VisionModel(config.vision_config, dtype=torch.bfloat16)
        self.language_model = Idefics3TextModel(config.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        # Gather the logits when logprobs are requested, or when the plugin's
        # debug_logits_dir option is set.
        self._gather_logits = nc is not None and (
            nc.max_logprobs != 0 or nc.debug_logits_dir is not None
        )

        tc = config.text_config
        self.vocab_size = tc.vocab_size
        # >>> PARALLELISM: pad the vocabulary to a multiple of the TP size <<<
        self.padded_vocab_size = math.ceil(tc.vocab_size / self.world_size) * (
            self.world_size
        )
        # >>> PARALLELISM: column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            tc.hidden_size,
            self.padded_vocab_size,
            bias=False,
            dtype=tc.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        # The last rank holds fewer real rows. Fill the rest with zeros.
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.lm_head.out_features_per_rank,
                num_shards=self.lm_head.tp_size,
                pad_shard=True,
            ),
        )
        self.sampler = None
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    # ── Per-graph compiler arguments ─────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc compiler arguments.

        The decode graph and the encoder graph use ``-O3``. The prefill graph
        keeps the base level. An explicit ``--optimization-level`` from the
        caller wins, because the runner then does not call this policy.
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Open a libtorch scope with the resolved arguments of one graph.

        The scope is empty when the runner did not set base arguments on the
        model, so the base arguments apply.
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Forward ──────────────────────────────────────────────────────────

    def _mask_pad_logits(self, logits: torch.Tensor, rank: torch.Tensor | None):
        """Set the logits of the pad vocabulary columns to the dtype minimum."""
        if self.padded_vocab_size == self.vocab_size:
            return logits
        per_rank = logits.shape[-1]
        col = torch.arange(per_rank, device=logits.device, dtype=torch.int64)
        if rank is None:
            col = col + self.rank * per_rank
        else:
            col = col + rank.to(torch.int64).reshape(-1)[0] * per_rank
        return torch.where(
            col < self.vocab_size,
            logits,
            torch.full_like(logits, torch.finfo(logits.dtype).min),
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "Idefics3 does not support speculative decoding. Remove the "
                "speculative config."
            )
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
                f"Prompt length {T} is not valid for SP with world size "
                f"{self.world_size}. Use a prefill bucket that is a multiple of "
                "the world size and larger than it."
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

        # ── No on-device sampling: the logits have the full vocabulary ───
        if self.on_device_sampling_config is None:
            return logits[:, : self.vocab_size]

        # ── On-device sampling: the logits are vocabulary-sharded ────────
        logits = self._mask_pad_logits(logits, rank)

        # >>> PARALLELISM: gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
            gathered_logits = gathered_logits[:, : self.vocab_size]

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── Vision encoder ───────────────────────────────────────────────────

    def _blocks_for_bucket(self, bucket: int, enc_cfg: EncoderNeuronConfig) -> int:
        """Return the encoder block count of one bucket, padded to the DP size."""
        block_size = enc_cfg.encoder_attention_block_size
        dp = enc_cfg.dp_size
        return math.ceil(math.ceil(bucket / block_size) / dp) * dp

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        pixel_attention_mask: torch.Tensor | list[torch.Tensor] | None = None,
        num_patches: torch.Tensor | list[int] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the image tiles and write them into the on-device cache.

        One image has ``num_patches[i]`` tiles of 364x364. Each tile gives 169
        embeddings. The method allocates the cache blocks of each image, cuts
        the tiles into patches on CPU, and runs the vision graph. The graph
        writes each embedding row directly into the cache. The embeddings of
        an image fill its blocks in order, so any ``encoder_cache.block_size``
        works: vLLM Neuron 0.32 gives this model blocks of
        ``encoder_attention_block_size`` rows (676), and a 5-tile image (845
        embeddings) takes 2 of them.

        Args:
            pixel_values: ``[num_tiles, 3, 364, 364]`` for all images.
            pixel_attention_mask: ``[num_tiles, 364, 364]`` bool.
            num_patches: Tile count of each image.
            encoder_cache: The ``EncoderCacheBlocks`` instance.
            mm_hashes: The mm_hash of each image, in the order of
                ``num_patches``.
        """
        if kwargs.get("image_embeds") is not None:
            raise NotImplementedError(
                "Idefics3 does not accept precomputed image_embeds. "
                "Send the image as pixel values."
            )
        if pixel_values is None or num_patches is None:
            raise ValueError(
                "embed_multimodal did not get pixel_values and num_patches. "
                "Use the Idefics3 multimodal processor."
            )
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = torch.cat(list(pixel_values), dim=0)
        if isinstance(pixel_attention_mask, (list, tuple)):
            pixel_attention_mask = torch.cat(list(pixel_attention_mask), dim=0)
        tiles_per_image = [int(n) for n in torch.as_tensor(num_patches).reshape(-1)]

        vc = self.config.vision_config
        enc_cfg = vc.neuron_config
        cache = encoder_cache

        if mm_hashes is None or len(mm_hashes) != len(tiles_per_image):
            raise ValueError(
                f"embed_multimodal got {len(tiles_per_image)} images but "
                f"{0 if mm_hashes is None else len(mm_hashes)} mm_hashes. "
                "Supply one mm_hash for each image."
            )
        if pixel_values.shape[0] != sum(tiles_per_image):
            raise ValueError(
                f"pixel_values has {pixel_values.shape[0]} tiles, but num_patches "
                f"gives {sum(tiles_per_image)}. Use the Idefics3 processor output."
            )
        if enc_cfg.encoder_attention_block_size < vc.num_patches:
            raise ValueError(
                f"encoder_attention_block_size "
                f"{enc_cfg.encoder_attention_block_size} is smaller than one tile "
                f"({vc.num_patches} patches). Set it to {vc.num_patches}."
            )
        # <-- MODEL-SPECIFIC: the Idefics3 processor gives full tiles only.
        if pixel_attention_mask is not None and not bool(pixel_attention_mask.all()):
            raise NotImplementedError(
                "A tile has a partial pixel_attention_mask. This model supports "
                "full tiles only. Use the Idefics3 image processor with its "
                "default resize."
            )

        merged = vc.merged_tokens_per_tile
        cbs = cache.block_size

        # 1. Allocate the cache blocks of each image. The image tokens fill
        #    the blocks in order (``image_cache_rows``), for any block size.
        tile_rows: list[torch.Tensor] = []
        for i, n_tiles in enumerate(tiles_per_image):
            tokens_per_block = cache.dense_tokens_per_block(n_tiles * merged, cbs)
            ids = cache.allocate(mm_hashes[i], tokens_per_block)
            tile_rows.extend(image_cache_rows(ids, n_tiles, merged, cbs))

        # 2. Cut the tiles into patches on CPU.
        patches = unfold_patches(
            pixel_values.to(torch.bfloat16), vc.patch_size, padded_patch_dim(vc)
        )

        # 3. Run the vision graph for each chunk of tiles that fits a bucket.
        buckets = sorted(enc_cfg.num_encoder_input_buckets)
        bucket_blocks = [self._blocks_for_bucket(b, enc_cfg) for b in buckets]
        max_blocks = bucket_blocks[-1]
        device = next(self.visual.parameters()).device
        row = torch.arange(merged, dtype=torch.int64)
        total_tiles = patches.shape[0]
        for start in range(0, total_tiles, max_blocks):
            chunk = min(max_blocks, total_tiles - start)
            nb = next(b for b in bucket_blocks if b >= chunk)
            block_patches = torch.zeros(
                nb, vc.num_patches, patches.shape[-1], dtype=torch.bfloat16
            )
            block_patches[:chunk] = patches[start : start + chunk]

            # Each unused output row goes to the scratch block.
            write_indices = torch.full(
                (nb, merged), cache.scratch_block_id * cbs, dtype=torch.int64
            )
            write_indices = write_indices + (row % cbs)
            for slot in range(chunk):
                write_indices[slot] = tile_rows[start + slot]

            with self._scoped_compiler_args("encoder"):
                self.visual(
                    block_patches.to(device),
                    cache.buffer,
                    write_indices.reshape(-1).to(device),
                )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision path."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Make shape-only inputs for the vision graph of one bucket.

        The worker adds ``encoder_cache_buffer`` to the returned dict.
        """
        vc = self.config.vision_config
        nb = self._blocks_for_bucket(bucket, encoder_neuron_config)
        return {
            "pixel_patches": torch.zeros(
                nb,
                vc.num_patches,
                padded_patch_dim(vc),
                dtype=torch.bfloat16,
                device=device,
            ),
            "write_indices": torch.zeros(
                nb * vc.merged_tokens_per_tile, dtype=torch.int64, device=device
            ),
        }

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ):
        config = Idefics3Config.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses the head counts of one rank <<<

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

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Allocate the KV cache before the bind."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != v_cache.dim():
                raise NotImplementedError(
                    f"{layer_name}: a packed FP8 K cache is not supported for "
                    "Idefics3. Unset fp8_packed_kv."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ── Weight loading ───────────────────────────────────────────────────

    @staticmethod
    def build_text_weight_mappings(
        num_layers: int, tie_word_embeddings: bool = False
    ) -> dict[str, str | list[str]]:
        """Map each text parameter name to its checkpoint key or keys."""
        mappings: dict[str, str | list[str]] = {}
        for i in range(num_layers):
            hf = f"{HF_TEXT_PREFIX}.layers.{i}"
            ours = f"language_model.layers.{i}"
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
            if tie_word_embeddings
            else "lm_head.weight"
        )
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the text weights (text TP) and the vision weights (encoder TP).

        >>> PARALLELISM: the weight loaders shard for TP <<<
        """
        mappings = self.build_text_weight_mappings(
            len(self.language_model.layers), self.config.tie_word_embeddings
        )
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict

        missing = [name for name in mappings if name not in rank_sharded]
        if missing:
            raise RuntimeError(
                f"Text checkpoint load did not supply {len(missing)} parameters, "
                f"for example {missing[:3]}. Make sure that the checkpoint is "
                "an Idefics3 checkpoint."
            )
        target_dtype = self.text_config.torch_dtype
        for name, tensor in rank_sharded.items():
            if tensor.is_floating_point() and tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)
        self.load_state_dict(rank_sharded, strict=False, assign=True)

        # The vision path uses the encoder TP group, not the text TP group.
        self.visual.load_weights(
            checkpoint_path, device="cpu", cpu_mode=True, cache_dir=cache_dir
        )
