# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 with images: Pixtral tower + projector on Neuron, the Llama 3 text decoder of :mod:`.model`.

``embed_multimodal`` patchifies each image on the CPU, packs the images into encoder attention blocks (whole images,
first-fit decreasing, as the Qwen3-VL encoder does), runs the tower on the encoder TP / DP groups and scatters the
merged rows into the on-device encoder cache. Each image owns a run of whole cache blocks. In the prefill graph the
decoder writes the cache rows into the ``[IMG]`` positions (``NF.merge_multimodal_embeddings``); ``[IMG_BREAK]`` and
``[IMG_END]`` keep their text embeddings (the upstream vLLM processor marks only ``[IMG]`` as an embedding position).

The 2.34 Llama 3 forward has no encoder-cache inputs, so :meth:`Ministral3ForConditionalGeneration.forward` merges
them in through ``embed_tokens`` (see :func:`_merged_embed_tokens`).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time

import torch
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig, compiled_block_count
from vllm_neuron.model.qwen3_vl.utils.vision_block_packing import (
    BlockPackBuffer,
    compute_cache_scatter_indices,
    pack_into_blocks,
    pack_vision_run,
    split_items_for_bucket,
)

from .config import ministral3_llama_config
from .model import Ministral3TextModel, _patched
from .vision import PixtralVisionTower, merge_index, patchify, pixtral_cos_sin

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=256)
def _image_tables(rows: int, cols: int, hd: int, theta: float, merge: int):
    """cos, sin [rows*cols, hd] and the image-local merge index for one patch grid (cached)."""
    c, s = pixtral_cos_sin(rows, cols, hd, theta)
    return c, s, merge_index(rows, cols, merge)


def _rope_theta(vc) -> float:
    rp = getattr(vc, "rope_parameters", None)
    return float(rp["rope_theta"] if rp else vc.rope_theta)


class _MergedEmbedding(torch.nn.Module):
    """``embed_tokens`` wrapper that writes the encoder-cache rows into the image positions (prefill only)."""

    def __init__(self, embed, buffer, slot_mapping, rank):
        super().__init__()
        self.embed = embed
        self.buffer = buffer
        self.slot_mapping = slot_mapping
        self.rank = rank

    def forward(self, input_ids, scatter_tokens=False, rank=None):
        hidden = self.embed(input_ids, scatter_tokens=scatter_tokens, rank=rank)
        if not scatter_tokens:
            return hidden
        hidden, _ = NF.merge_multimodal_embeddings(hidden, self.buffer, self.slot_mapping, rank=self.rank)
        return hidden


class Ministral3ForConditionalGeneration(Ministral3TextModel):
    """Text decoder plus the Neuron Pixtral tower as ``visual``."""

    supports_multimodal = True

    def __init__(self, text_config, hf_config, encoder_neuron_config: EncoderNeuronConfig):
        super().__init__(text_config)
        self.hf_config = hf_config
        self.encoder_neuron_config = encoder_neuron_config
        self.mm_language_model_only = bool(getattr(encoder_neuron_config, "mm_language_model_only", False))
        self.visual = (
            None if self.mm_language_model_only else PixtralVisionTower(hf_config, dtype=text_config.torch_dtype)
        )
        self._pack_buffers: dict[int, dict[str, BlockPackBuffer]] = {}

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ):
        return cls(ministral3_llama_config(hf_config, text_neuron_config), hf_config, encoder_neuron_config)

    # ── Weights ──────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def _without_visual(self):
        """Hide the tower from the text loader, which loads every ``named_parameters()`` entry."""
        visual = self._modules.pop("visual", None)
        try:
            yield
        finally:
            if visual is not None:
                self._modules["visual"] = visual

    def load_weights(self, checkpoint_path, device, cache_dir=None):
        with self._without_visual():
            super().load_weights(checkpoint_path, device, cache_dir)
        if self.visual is not None:
            self.visual.load_weights(checkpoint_path, device)

    def load_weights_lite(self, checkpoint_path, device, cache_dir=None):
        with self._without_visual():
            return super().load_weights_lite(checkpoint_path, device, cache_dir)

    # ── Forward: merge the encoder cache into the prefill embeddings ─────

    def forward(self, *args, encoder_embedding_buffer=None, encoder_slot_mapping=None, **kwargs):
        if encoder_embedding_buffer is None or encoder_slot_mapping is None:
            return super().forward(*args, **kwargs)
        merged = _MergedEmbedding(
            self.model.embed_tokens,
            encoder_embedding_buffer,
            encoder_slot_mapping,
            self.tp_group.rank_in_group_tensor,
        )
        with _patched(self.model, "embed_tokens", merged):
            return super().forward(*args, **kwargs)

    # ── Per-graph compiler arguments (the encoder at -O3, as for Qwen3-VL) ──

    def compiler_args_for(self, graph_type, example_inputs, base):
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type == "encoder":
            return with_optimization_level(base, 3)
        parent = getattr(super(), "compiler_args_for", None)
        return parent(graph_type, example_inputs, base) if parent else base

    def _scoped_compiler_args(self, graph_type):
        base = getattr(self, "_neuron_base_compiler_args", None)
        try:
            from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args
        except ImportError:  # CPU-only environments
            return contextlib.nullcontext()
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ── Encoder warmup (SupportsEncoderWarmup) ───────────────────────────

    def get_encoder(self):
        return self.visual

    def build_encoder_synthetic_inputs(self, bucket: int, encoder_neuron_config, device) -> dict:
        vc = self.hf_config.vision_config
        bs = encoder_neuron_config.encoder_attention_block_size
        nb = compiled_block_count(bucket, bs, encoder_neuron_config.dp_size)
        hd = vc.hidden_size // vc.num_attention_heads
        patch_dim = vc.num_channels * vc.patch_size * vc.patch_size
        m = self.hf_config.spatial_merge_size**2
        return {
            "pixel_patches": torch.zeros(nb, bs, patch_dim, dtype=self.visual.dtype, device=device),
            "cos": torch.zeros(nb, bs, hd, dtype=torch.float32, device=device),
            "sin": torch.zeros(nb, bs, hd, dtype=torch.float32, device=device),
            "bound_min": torch.zeros(nb, bs, 1, dtype=torch.int32, device=device),
            "bound_max": torch.zeros(nb, bs, 1, dtype=torch.int32, device=device),
            "merge_idx": torch.zeros(nb, bs // m, m, dtype=torch.int64, device=device),
            "write_indices": torch.zeros(nb * (bs // m), dtype=torch.int64, device=device),
        }

    # ── Encode ───────────────────────────────────────────────────────────

    def _buffer(self, name: str, block_size: int, reserve: int) -> BlockPackBuffer:
        per_size = self._pack_buffers.setdefault(block_size, {})
        if name not in per_size:
            per_size[name] = BlockPackBuffer(reserve)
        return per_size[name]

    def embed_multimodal(self, pixel_values=None, encoder_cache=None, mm_hashes: list[str] | None = None, **kwargs):
        """Encode the images of one step and write them into the on-device encoder cache.

        Args:
            pixel_values: one ``[C, H, W]`` tensor per image (the Mistral 3 processor crops the batch padding), or a
                ``[N, C, H, W]`` tensor of same-size images.
            encoder_cache: ``EncoderCacheBlocks`` (``allocate``, ``buffer``, ``block_size``, ``scratch_block_id``).
            mm_hashes: the item id of each image, in order.
        """
        if pixel_values is None:
            raise ValueError("embed_multimodal needs pixel_values (Mistral 3 processor)")
        if self.visual is None:
            raise RuntimeError("This engine builds no vision tower (language-model-only); it cannot encode images.")
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = list(pixel_values.unbind(0)) if pixel_values.dim() == 4 else [pixel_values]
        vc = self.hf_config.vision_config
        enc = self.encoder_neuron_config
        P = vc.patch_size
        M = self.hf_config.spatial_merge_size
        mf = M * M
        hd = vc.hidden_size // vc.num_attention_heads

        grids = []
        for img in pixel_values:
            rows, cols = img.shape[-2] // P, img.shape[-1] // P
            if rows % M or cols % M:
                raise ValueError(f"Image patch grid {rows}x{cols} is not a multiple of spatial_merge_size={M}.")
            grids.append((rows, cols))
        tokens = [r * c for r, c in grids]
        block_sizes = enc.get_attention_block_sizes()
        buckets = enc.num_encoder_input_buckets
        by_size = enc.get_buckets_by_block_size()

        # Encode the images in runs that each fit one compiled graph. Do this before any cache block is allocated.
        runs = split_items_for_bucket([[t] for t in tokens], block_sizes, buckets, enc.dp_size, by_size)
        if len(runs) > 1:
            for run in runs:
                self.embed_multimodal(
                    pixel_values=[pixel_values[i] for i in run],
                    encoder_cache=encoder_cache,
                    mm_hashes=[mm_hashes[i] for i in run],
                )
            return

        t0 = time.perf_counter()
        _, assignment = pack_vision_run(tokens, block_sizes, buckets, dp_size=enc.dp_size, buckets_by_size=by_size)
        bs, nb = assignment.block_size, assignment.num_blocks
        reserve = max(sh.num_blocks for sh in enc.get_encoder_graph_shapes() if sh.block_size == bs)

        cb = encoder_cache.block_size
        merged = [t // mf for t in tokens]
        for i, n in enumerate(merged):
            if n % cb:
                raise ValueError(
                    f"Image {i} has {n} merged tokens, which is not a multiple of encoder_cache_block_size ({cb}). "
                    "Set encoder_cache_block_size to 1 (the default) or remove it."
                )

        patches, cos_l, sin_l, midx_l = [], [], [], []
        theta = _rope_theta(vc)
        for img, (rows, cols) in zip(pixel_values, grids):
            c, s, mi = _image_tables(rows, cols, hd, theta, M)
            patches.append(patchify(img.cpu().to(self.visual.dtype), P, rows, cols))
            cos_l.append(c)
            sin_l.append(s)
            midx_l.append(mi)

        patch_dim = vc.num_channels * P * P
        px = pack_into_blocks(patches, assignment, self._buffer("px", bs, reserve).get(nb, bs, (patch_dim,), self.visual.dtype))
        cos = pack_into_blocks(cos_l, assignment, self._buffer("cos", bs, reserve).get(nb, bs, (hd,), torch.float32))
        sin = pack_into_blocks(sin_l, assignment, self._buffer("sin", bs, reserve).get(nb, bs, (hd,), torch.float32))
        bmin = torch.zeros(nb, bs, 1, dtype=torch.int32)
        bmax = torch.zeros(nb, bs, 1, dtype=torch.int32)
        midx = torch.zeros(nb, bs // mf, mf, dtype=torch.int64)
        for b, members in enumerate(assignment.bins):
            off = 0
            moff = 0
            for i in sorted(members):
                n = tokens[i]
                bmin[b, off : off + n] = off
                bmax[b, off : off + n] = off + n
                midx[b, moff : moff + merged[i]] = midx_l[i] + off
                off += n
                moff += merged[i]

        # Allocate the cache blocks only now: every check above passed.
        per_image_blocks = [
            encoder_cache.allocate(h, [cb] * (n // cb)) for h, n in zip(mm_hashes, merged)
        ]
        write_indices = compute_cache_scatter_indices(
            tokens, assignment, per_image_blocks, M, cb, encoder_cache.scratch_block_id
        )
        device = next(self.visual.parameters()).device
        t1 = time.perf_counter()
        with self._scoped_compiler_args("encoder"):
            self.visual(
                px.to(device),
                cos.to(device),
                sin.to(device),
                bmin.to(device),
                bmax.to(device),
                midx.to(device),
                encoder_cache.buffer,
                write_indices.to(device),
            )
        logger.debug(
            "[ministral3 encoder] %d images, %d patches, %d x %d block(s): host %.1f ms, dispatch %.1f ms",
            len(tokens), sum(tokens), nb, bs, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000,
        )
