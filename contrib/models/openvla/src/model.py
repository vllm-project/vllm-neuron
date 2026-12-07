# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""OpenVLA-7B on the native Neuron backend (BF16).

OpenVLA is a Prismatic vision-language-action model: the fused DINOv2 + SigLIP
vision backbone, an MLP projector and a Llama-2-7B language model. The model
predicts robot actions as text tokens. vLLM's OpenVLA processor puts the 256
image tokens of an image right after BOS; at prefill the image embeddings
replace those tokens.

This module holds the top-level model: the vision tower (``visual``,
``vision_encoder.py``), the language model (``language_model``,
``text_model.py``), the LM head and the sampler, the encoder-cache write of
``embed_multimodal``, the KV-cache contract and the weight loading.

The model runner gives the encoder-cache inputs (``encoder_embedding_buffer``
and ``encoder_slot_mapping``) to every prefill step, with or without an image.
A text position of the slot mapping is out of range, so the merge leaves it
alone, and a text-only prompt runs the plain Llama-2 path.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    OpenVLA-specific code.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import get_neuron_lm_head_tp_group
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

from .config import OpenVLAConfig
from .text_model import OpenVLATextModel, is_prefill_step
from .vision_encoder import OpenVLAVisionModel, patchify_pixel_values

logger = logging.getLogger(__name__)

# <-- MODEL-SPECIFIC: the checkpoint prefix of the Llama-2 language model.
HF_TEXT_PREFIX = "language_model"


def build_text_weight_mappings(num_layers: int) -> dict[str, str | list[str]]:
    """Map the language-model parameter names to the checkpoint keys.

    Example:
        >>> build_text_weight_mappings(1)["lm_head.weight"]
        'language_model.lm_head.weight'
    """
    src = f"{HF_TEXT_PREFIX}.model"
    m: dict[str, str | list[str]] = {}
    for i in range(num_layers):
        p, c = f"language_model.layers.{i}", f"{src}.layers.{i}"
        m[f"{p}.self_attn.qkv_proj_weight"] = [
            f"{c}.self_attn.q_proj.weight",
            f"{c}.self_attn.k_proj.weight",
            f"{c}.self_attn.v_proj.weight",
        ]
        m[f"{p}.self_attn.o_proj_weight"] = f"{c}.self_attn.o_proj.weight"
        m[f"{p}.input_layernorm.weight"] = f"{c}.input_layernorm.weight"
        m[f"{p}.post_attention_layernorm.weight"] = (
            f"{c}.post_attention_layernorm.weight"
        )
        m[f"{p}.mlp.gate_proj_weight"] = f"{c}.mlp.gate_proj.weight"
        m[f"{p}.mlp.up_proj_weight"] = f"{c}.mlp.up_proj.weight"
        m[f"{p}.mlp.down_proj_weight"] = f"{c}.mlp.down_proj.weight"
    m["language_model.embed_tokens.weight"] = f"{src}.embed_tokens.weight"
    m["language_model.norm.weight"] = f"{src}.norm.weight"
    m["lm_head.weight"] = f"{HF_TEXT_PREFIX}.lm_head.weight"
    return m


def check_checkpoint_coverage(
    checkpoint_keys: set[str],
    mappings: dict[str, str | list[str]],
    unused_prefixes: tuple[str, ...],
) -> None:
    """Check that every checkpoint key is loaded or is a known unused key.

    Args:
        checkpoint_keys: The tensor names of the checkpoint.
        mappings: Parameter name -> checkpoint key(s).
        unused_prefixes: Prefixes of the keys that the model does not read.

    Raises:
        ValueError: A mapped key is not in the checkpoint, or a checkpoint key
            is neither mapped nor known unused.

    Example:
        >>> check_checkpoint_coverage({"a", "x.b"}, {"p": "a"}, ("x.",))
    """
    referenced: set[str] = set()
    for v in mappings.values():
        referenced.update(v if isinstance(v, list) else [v])
    missing = sorted(referenced - checkpoint_keys)
    if missing:
        raise ValueError(
            f"The OpenVLA checkpoint does not have {len(missing)} mapped keys, for "
            f"example {missing[:5]}. Use the original openvla/openvla-7b checkpoint."
        )
    unknown = sorted(
        k
        for k in checkpoint_keys - referenced
        if not any(k.startswith(p) for p in unused_prefixes)
    )
    if unknown:
        raise ValueError(
            f"The OpenVLA checkpoint has {len(unknown)} keys that the model does "
            f"not load, for example {unknown[:5]}. Use the original "
            "openvla/openvla-7b checkpoint."
        )


def encoder_blocks_for_bucket(bucket: int, encoder_neuron_config) -> int:
    """Return the encoder block count of a compiled bucket of ``bucket`` tokens."""
    block_size = encoder_neuron_config.encoder_attention_block_size
    dp = encoder_neuron_config.dp_size
    return math.ceil(math.ceil(bucket / block_size) / dp) * dp


class OpenVLAForActionPrediction(nn.Module, SupportsEncoderWarmup):
    """OpenVLA-7B: the fused vision backbone, the projector and Llama-2-7B."""

    def __init__(self, config: OpenVLAConfig) -> None:
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        self.vision_config = config.vision_config
        self.image_token_id = config.image_token_id
        if self.vision_config.neuron_config is None:
            raise ValueError(
                "OpenVLA needs an encoder NeuronConfig. Set "
                "additional_config['encoder_neuron_config']."
            )

        self.visual = OpenVLAVisionModel(
            self.vision_config, dtype=self.text_config.torch_dtype
        )
        self.language_model = OpenVLATextModel(self.text_config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = self.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        # >>> PARALLELISM: column-parallel LM head (vocab 32064 / TP). At an LM
        # head DP degree of 1 this group spans the TP ranks, as in the Llama
        # model. <<<
        if self.text_config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"The vocabulary size {self.text_config.vocab_size} does not divide "
                f"by the TP degree {self.world_size}. Use a TP degree that divides it."
            )
        self.lm_head_tp_group = get_neuron_lm_head_tp_group()
        self.lm_head = neuron_nn.ColumnParallelLinear(
            self.text_config.hidden_size,
            self.text_config.vocab_size,
            bias=False,
            dtype=self.text_config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.lm_head_tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            with_rank_override(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.lm_head.out_features_per_rank,
                    num_shards=self.lm_head.tp_size,
                    is_storage_transposed=False,
                ),
                rank=self.lm_head_tp_group.rank_in_group,
            ),
        )
        self.sampler = (
            Sampler(
                self.on_device_sampling_config,
                process_group=self.lm_head_tp_group.device_group,
            )
            if self.on_device_sampling_config is not None
            else None
        )

    @classmethod
    def from_configs(
        cls,
        hf_config,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "OpenVLAForActionPrediction":
        """Build the model from the HF config and the Neuron configs."""
        if encoder_neuron_config is None:
            raise ValueError(
                "OpenVLA needs an encoder NeuronConfig. Set "
                "additional_config['encoder_neuron_config']."
            )
        config = OpenVLAConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ── Compiler arguments ───────────────────────────────────────────────

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its neuronx-cc arguments.

        The decode and encoder graphs compile at ``-O3``, as in Qwen3-VL. The
        prefill graph keeps the base level.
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

    # ── Forward ──────────────────────────────────────────────────────────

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
        rotary_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # <-- MODEL-SPECIFIC: 1D RoPE. The runner gives rotary_position_ids
        # only to an M-RoPE model, so this model does not read the argument.
        del rotary_position_ids
        if spec_decode_metadata is not None:
            raise NotImplementedError(
                "OpenVLA on Neuron does not support speculative decoding."
            )
        positions = positions.to(torch.int32)

        # >>> PARALLELISM: SP length check <<<
        T = input_ids.shape[0]
        if is_prefill_step(attn_metadata) and (
            T <= self.world_size or T % self.world_size != 0
        ):
            raise ValueError(
                f"The prompt length {T} must be larger than and divisible by the "
                f"TP degree {self.world_size} for SP. Use a prefill bucket that "
                "meets this condition."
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

        # >>> PARALLELISM: gather the sharded logits for the logprobs <<<
        gathered_logits = None
        if self._gather_logits:
            if self.lm_head.gather_output:
                gathered_logits = logits
            else:
                gathered_logits = self.lm_head_tp_group.all_gather(logits, dim=1)

        if self.on_device_sampling_config is None:
            return logits
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, gathered_logits

    # ── Vision encoder ───────────────────────────────────────────────────

    def embed_multimodal(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the images and write their embeddings into the encoder cache.

        One image is one encoder attention block of 256 tokens. The images go
        to the device in runs that each fill one compiled bucket. Each image
        owns the cache rows that ``allocate`` gives it; the pad blocks of a
        run write the scratch block.

        Args:
            pixel_values: ``[num_images, 6, 224, 224]`` from vLLM's OpenVLA
                processor (DINOv2-normalized channels, then SigLIP-normalized).
            encoder_cache: The ``EncoderCacheBlocks`` of the model runner.
            mm_hashes: One hash for each image, in the same order.
            **kwargs: Other processor fields. Precomputed ``image_embeds`` are
                refused.
        """
        if kwargs.get("image_embeds") is not None:
            raise ValueError(
                "Precomputed image_embeds are not supported for OpenVLA on Neuron. "
                "Supply the image pixels."
            )
        if pixel_values is None:
            raise ValueError("OpenVLA embed_multimodal needs pixel_values.")
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = torch.stack(list(pixel_values))
        vc = self.vision_config
        enc = vc.neuron_config
        if enc.encoder_attention_block_size != vc.num_patches:
            raise ValueError(
                f"encoder_attention_block_size is {enc.encoder_attention_block_size}. "
                f"OpenVLA needs {vc.num_patches}: one image gives {vc.num_patches} "
                "tokens."
            )
        if mm_hashes is None or len(mm_hashes) != pixel_values.shape[0]:
            raise ValueError(
                f"OpenVLA got {pixel_values.shape[0]} images and "
                f"{0 if mm_hashes is None else len(mm_hashes)} mm_hashes. Supply "
                "one mm_hash for each image."
            )

        cache = encoder_cache
        patches = patchify_pixel_values(pixel_values, vc.image_size, vc.patch_size).to(
            torch.bfloat16
        )
        bucket_blocks = sorted(
            encoder_blocks_for_bucket(b, enc) for b in enc.num_encoder_input_buckets
        )
        max_blocks = bucket_blocks[-1]
        device = next(self.visual.parameters()).device
        for start in range(0, patches.shape[0], max_blocks):
            chunk = patches[start : start + max_blocks]
            count = chunk.shape[0]
            num_blocks = next(b for b in bucket_blocks if b >= count)
            rows = [
                image_cache_rows(cache, mm_hashes[start + i], vc.num_patches)
                for i in range(count)
            ]
            pad_rows = (num_blocks - count) * vc.num_patches
            if pad_rows:
                rows.append(
                    cache.scratch_block_id * cache.block_size
                    + torch.arange(pad_rows, dtype=torch.int64) % cache.block_size
                )
                chunk = torch.cat(
                    [chunk, chunk.new_zeros(num_blocks - count, *chunk.shape[1:])]
                )
            with self._scoped_compiler_args("encoder"):
                self.visual(
                    chunk.to(device),
                    cache.buffer,
                    torch.cat(rows).to(device),
                )

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower that the encoder warmup compiles."""
        return self.visual

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only encoder inputs. The runner adds the cache buffer."""
        vc = self.vision_config
        num_blocks = encoder_blocks_for_bucket(bucket, encoder_neuron_config)
        return {
            "pixel_values": torch.zeros(
                num_blocks,
                vc.num_patches,
                vc.fused_patch_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_blocks * vc.num_patches, dtype=torch.int64, device=device
            ),
        }

    # ── KV cache ─────────────────────────────────────────────────────────
    # >>> PARALLELISM: the KV spec uses per-rank head counts (TP-sharded) <<<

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
                raise RuntimeError(
                    f"The KV cache of {layer_name} is not allocated. Allocate the "
                    "KV cache before the forward."
                )
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dim() != 4 or v_cache.dim() != 4:
                raise NotImplementedError(
                    f"{layer_name}: the KV cache has the shapes {tuple(k_cache.shape)} "
                    f"and {tuple(v_cache.shape)}. OpenVLA uses a BF16 KV cache "
                    "[num_blocks, kv_heads, block_size, head_dim]. Unset fp8_packed_kv."
                )
            if k_cache.dtype != layer.self_attn.dtype:
                raise NotImplementedError(
                    f"{layer_name}: the KV cache is {k_cache.dtype}. OpenVLA uses a "
                    "BF16 KV cache. Leave --kv-cache-dtype unset."
                )
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    # ── Weight loading ───────────────────────────────────────────────────

    def build_weight_mappings(self) -> dict[str, str | list[str]]:
        """Map every model parameter name to its checkpoint key(s)."""
        mappings = build_text_weight_mappings(len(self.language_model.layers))
        mappings.update(self.visual.build_weight_mappings("visual"))
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the BF16 checkpoint with TP sharding.

        The vision loaders shard with the encoder TP rank (``with_rank_override``),
        so one strict load covers the language model and the vision model.
        """
        mappings = self.build_weight_mappings()
        param_names = {n for n, _ in self.named_parameters()}
        unmapped = sorted(param_names - set(mappings))
        if unmapped:
            raise RuntimeError(
                f"The OpenVLA parameters {unmapped[:5]} have no checkpoint mapping."
            )

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        check_checkpoint_coverage(
            set(checkpoint.get_tensor_names()),
            mappings,
            self.visual.unused_checkpoint_prefixes(),
        )
        state_dict = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device, strict=True
        ).state_dict
        params = dict(self.named_parameters())
        for name, tensor in state_dict.items():
            if tensor.dtype != params[name].dtype:
                state_dict[name] = tensor.to(params[name].dtype)
        missing = sorted(param_names - set(state_dict))
        if missing:
            raise RuntimeError(
                f"The OpenVLA load gave no tensor for {missing[:5]}. Check the "
                "checkpoint and the weight mappings."
            )
        self.load_state_dict(state_dict, strict=False, assign=True)
        logger.info(
            "OpenVLA loaded %d tensors (TP rank %d of %d).",
            len(state_dict),
            self.rank,
            self.world_size,
        )


def image_cache_rows(cache, mm_hash: str, image_tokens: int) -> torch.Tensor:
    """Allocate the encoder cache blocks of one image and return its rows.

    The image fills ``ceil(image_tokens / block_size)`` blocks densely, in
    token order. ``allocate`` records the real row count of each block, and
    the model runner reads only those rows.

    Args:
        cache: The ``EncoderCacheBlocks`` of the model runner.
        mm_hash: The hash of the image.
        image_tokens: The image tokens (256).

    Returns:
        ``[image_tokens]`` int64 flat rows (``block_id * block_size + offset``).
    """
    block_size = cache.block_size
    block_ids = cache.allocate(
        mm_hash, cache.dense_tokens_per_block(image_tokens, block_size)
    )
    token = torch.arange(image_tokens, dtype=torch.int64)
    block = torch.as_tensor(block_ids, dtype=torch.int64)[token // block_size]
    return block * block_size + token % block_size
