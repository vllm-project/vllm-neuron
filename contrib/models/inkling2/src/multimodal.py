# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini with images: the vision tower as its own compiled encoder graph, the text decoder of ``model.py``.

Encoder graph (``Inkling2PackedVisionTower``, the model's ``visual``). The images of one encoder run are packed into
``[num_blocks, block_size]`` rows (whole images, first-fit decreasing, as the Qwen3-VL and Ministral 3 encoders do).
An image of ``rows x cols`` language-model tokens is ``4 * rows * cols + 1`` ViT rows: its class token, then its 20 px
patches in Hugging Face's block-major order (cell by cell, 2 x 2 patches each). Everything that depends only on the
image grid is computed on the host and passed in, so the graph has static shapes:

* the bilinear taps of the learned 32 x 32 position grid (4 indices and weights a row; the class token none), which
  reproduce ``F.interpolate(..., mode="bilinear", align_corners=False)`` of ``vision.py``;
* the axial RoPE cos / sin (rotate-half layout; ``vision.py`` permutes the q / k rows at load);
* the attention bounds of each row (its image's rows; padding rows none), for ``NF.flash_attention`` with
  ``causal_mask=False`` (the NKI kernel on device, its torch reference in CPU mode);
* the 2 x 2 merge index: the 4 patch rows of each cell (the class token is dropped);
* the encoder-cache slot of each merged row (``compute_cache_scatter_indices``; padding rows go to the scratch block).

The graph writes one ``text_hidden`` row per image token into the on-device encoder cache. Prefill steps then merge
the cache rows into the image-token positions after the embedding norm (``model.merge_image_rows``), as Hugging Face
does (``masked_scatter`` of the image features into the normed embeddings).

Parallelism: the encoder TP group shards heads / MLP / projector (``vision.Inkling2VisionTower``); encoder DP splits
the blocks over the DP ranks and all-gathers the merged rows, as the Ministral 3 encoder does.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time

import torch
import torch.nn.functional as F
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

from .model import DTYPE, Inkling2ForCausalLM
from .vision import PREFIX, Inkling2VisionTower, VisionDims

logger = logging.getLogger(__name__)

_ATTN_SEQ_ALIGN = 128  # the encoder attention kernel's row tile


def vit_rows(rows: int, cols: int, merge: int = 2) -> int:
    """ViT rows of one image: its class token and ``merge**2`` patches per language-model token."""
    return merge * merge * rows * cols + 1


# ----------------------------------------------------------------------------------------------- host-side tables

def _bilinear_taps(out_len: int, in_len: int):
    """1-D taps of ``F.interpolate(mode="bilinear", align_corners=False)``, no antialias: (i0, i1, w0, w1) [out]."""
    scale = in_len / out_len
    src = ((torch.arange(out_len, dtype=torch.float64) + 0.5) * scale - 0.5).clamp(min=0.0)
    i0 = src.floor().to(torch.int64).clamp(max=in_len - 1)
    i1 = torch.where(i0 < in_len - 1, i0 + 1, i0)
    w1 = src - i0.to(torch.float64)
    return i0, i1, 1.0 - w1, w1


@functools.lru_cache(maxsize=256)
def image_tables(rows: int, cols: int, merge: int, grid: int, head_dim: int, theta: float):
    """Per-row tables of one image (class token first, then patches in block-major order).

    Returns ``pos_idx [S, 4]`` int64 and ``pos_w [S, 4]`` fp32 (bilinear taps into the row-major position grid; zero
    weights for the class token), ``cos`` / ``sin [S, head_dim]`` fp32, and ``merge [rows * cols, merge**2]`` int64
    (image-local rows of each cell's patches)."""
    m = merge
    cy, cx, iy, ix = torch.meshgrid(torch.arange(rows), torch.arange(cols), torch.arange(m), torch.arange(m),
                                    indexing="ij")
    y, x = (cy * m + iy).flatten(), (cx * m + ix).flatten()
    yi0, yi1, yw0, yw1 = _bilinear_taps(rows * m, grid)
    xi0, xi1, xw0, xw1 = _bilinear_taps(cols * m, grid)
    idx = torch.stack([yi0[y] * grid + xi0[x], yi0[y] * grid + xi1[x], yi1[y] * grid + xi0[x], yi1[y] * grid + xi1[x]],
                      -1)
    w = torch.stack([yw0[y] * xw0[x], yw0[y] * xw1[x], yw1[y] * xw0[x], yw1[y] * xw1[x]], -1)
    pos_idx = torch.cat([torch.zeros(1, 4, dtype=torch.int64), idx])
    pos_w = torch.cat([torch.zeros(1, 4, dtype=torch.float64), w]).float()
    # axial RoPE as vision.Inkling2VisionTower._rope: class token at (0, 0), patches at (y + 1, x + 1); columns first
    half = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    py = torch.cat([torch.zeros(1), (y + 1).float()])
    px = torch.cat([torch.zeros(1), (x + 1).float()])
    ang = torch.cat([px[:, None] * inv, py[:, None] * inv], -1)
    ang = torch.cat([ang, ang], -1)
    merge_idx = 1 + torch.arange(rows * cols * m * m, dtype=torch.int64).view(rows * cols, m * m)
    return pos_idx, pos_w, ang.cos(), ang.sin(), merge_idx


def patchify(cells: torch.Tensor, merge: int, patch: int) -> torch.Tensor:
    """[cells, 40, 40, C] -> [cells * merge**2, patch * patch * C] in Hugging Face's block-major patch order."""
    n, C = cells.shape[0], cells.shape[-1]
    return (cells.reshape(n, merge, patch, merge, patch, C).transpose(2, 3).reshape(n * merge * merge, -1)
            .contiguous())


def _gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact (erf) GELU in plain ops."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


# ------------------------------------------------------------------------------------------------ the encoder graph

class Inkling2PackedVisionTower(Inkling2VisionTower):
    """``vision.Inkling2VisionTower``'s weights, run over block-packed images (see the module docstring).

    ``tp_group`` / ``dp_group``: vLLM ``GroupCoordinator`` s of the encoder (None: one rank)."""

    def __init__(self, vision_cfg, dtype: torch.dtype = DTYPE, tp_group=None, dp_group=None):
        tp = tp_group.world_size if tp_group is not None else 1
        rank = tp_group.rank_in_group if tp_group is not None else 0
        reduce = (lambda x: tp_group.all_reduce(x)) if tp > 1 else None
        super().__init__(vision_cfg, tp_rank=rank, tp_size=tp, dtype=dtype, all_reduce=reduce)
        self.dp_group = dp_group
        self.dp_size = dp_group.world_size if dp_group is not None else 1

    @classmethod
    def from_encoder_groups(cls, vision_cfg, dtype: torch.dtype = DTYPE):
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
            get_neuron_encoder_tp_group,
        )

        return cls(vision_cfg, dtype, get_neuron_encoder_tp_group(), get_neuron_encoder_dp_group())

    def forward(self, patches, pos_idx, pos_w, cls_mask, cos, sin, bound_min, bound_max, merge_idx,
                encoder_cache_buffer, write_indices):
        """Encode packed images and write the merged rows into the encoder cache.

        patches [nb, bs, patch * patch * C]; pos_idx [nb, bs, 4] int64, pos_w [nb, bs, 4] fp32; cls_mask [nb, bs, 1]
        (1 on class-token rows); cos / sin [nb, bs, head_dim] fp32; bound_min / bound_max [nb, bs, 1] int32;
        merge_idx [nb, bs // 4, 4] int64 (block-local rows); write_indices [nb * bs // 4] int64 (flat cache slots)."""
        d, dt = self.dims, self.dtype
        if self.dp_size > 1:
            per = patches.shape[0] // self.dp_size
            idx = (torch.arange(per, device=patches.device, dtype=torch.int64)
                   + self.dp_group.rank_in_group_tensor.to(torch.int64) * per)
            patches, pos_idx, pos_w, cls_mask, cos, sin, bound_min, bound_max, merge_idx = (
                t.index_select(0, idx) for t in (patches, pos_idx, pos_w, cls_mask, cos, sin, bound_min, bound_max,
                                                  merge_idx))
        pad = (-patches.shape[1]) % _ATTN_SEQ_ALIGN
        if pad:
            patches, pos_idx, pos_w, cls_mask, cos, sin, bound_min, bound_max = (
                F.pad(t, (0, 0, 0, pad)) for t in (patches, pos_idx, pos_w, cls_mask, cos, sin, bound_min, bound_max))
        nb, bs, _ = patches.shape
        D, H, hd = d.hidden, self.heads, d.head_dim
        x = patches.to(dt) @ self.patch_w.T
        grid = self.pos_grid.float()
        pos = sum(grid[pos_idx[..., k]] * pos_w[..., k:k + 1] for k in range(4))
        x = x + pos.to(dt) + cls_mask.to(dt) * self.cls
        x = F.layer_norm(x, (D,), self.ln_pre_w, self.ln_pre_b, d.eps)
        c, s = cos.unsqueeze(2), sin.unsqueeze(2)
        bmin = bound_min.repeat_interleave(H, dim=0)
        bmax = bound_max.repeat_interleave(H, dim=0)
        qkv = H * hd

        def heads_first(t):
            return t.permute(0, 2, 1, 3).reshape(nb * H, bs, hd)

        for L in self.layers:
            y = F.layer_norm(x, (D,), L.ln_1_w, L.ln_1_b, d.eps)
            q, k, v = (y @ L.qkv_w.T + L.qkv_b).split(qkv, -1)
            q = self._apply_rope(q.view(nb, bs, H, hd), c, s)
            k = self._apply_rope(k.view(nb, bs, H, hd), c, s)
            a = NF.flash_attention(heads_first(q), heads_first(k), heads_first(v.view(nb, bs, H, hd)),
                                   scale=hd ** -0.5, causal_mask=False, tp_q=True, tp_k=True,
                                   bound_min=bmin, bound_max=bmax)
            a = a.view(nb, H, bs, hd).permute(0, 2, 1, 3).reshape(nb, bs, qkv)
            x = x + L.ls_1 * self.all_reduce(a @ L.out_w.T + L.out_b)
            y = F.layer_norm(x, (D,), L.ln_2_w, L.ln_2_b, d.eps)
            x = x + L.ls_2 * self.all_reduce(_gelu(y @ L.fc_w.T + L.fc_b) @ L.proj_w.T + L.proj_b)
        mb, mm = merge_idx.shape[1], merge_idx.shape[2]
        merged = torch.gather(x, 1, merge_idx.reshape(nb, mb * mm, 1).expand(-1, -1, D)).reshape(nb, mb, mm * D)
        out = self.all_reduce(_gelu(merged @ self.proj_in_w.T) @ self.proj_out_w.T)
        if self.dp_size > 1:
            out = self.dp_group.all_gather(out, dim=0)
        cb = encoder_cache_buffer.shape[1]
        out = out.reshape(-1, out.shape[-1]).to(encoder_cache_buffer.dtype)
        encoder_cache_buffer.index_put_((write_indices // cb, write_indices % cb), out)
        return encoder_cache_buffer


# ------------------------------------------------------------------------------------------------- the served model

def _vision_tensors(checkpoint_path: str, cache_dir: str | None):
    """The checkpoint's ``model.visual.*`` tensors (None with ``--load-format dummy``)."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    ckpt = SafetensorsCheckpoint(checkpoint_path, cache_dir)
    if ckpt.is_dummy:
        return None
    return {n: ckpt._get_slice(n)[:] for n in sorted(ckpt.get_tensor_names()) if n.startswith(PREFIX)}


class Inkling2MMForCausalLM(Inkling2ForCausalLM):
    """The text decoder plus the vision tower as ``visual`` (an encoder graph of its own)."""

    supports_multimodal = True

    def __init__(self, config, hf_config, encoder_neuron_config: EncoderNeuronConfig):
        super().__init__(config)
        from .processing import vision_config

        self.hf_config = hf_config
        self.encoder_neuron_config = encoder_neuron_config
        vc = vision_config(hf_config)
        self.vision_dims = d = VisionDims(vc)
        if d.text_hidden != config.hidden_size:
            raise ValueError(f"vision text_hidden_size {d.text_hidden} != text hidden_size {config.hidden_size}")
        for size in encoder_neuron_config.get_attention_block_sizes():
            if size % (d.merge * d.merge):
                raise ValueError(f"encoder_attention_block_size {size} is not a multiple of {d.merge * d.merge}")
        self._vision_cfg = vc
        self.visual = Inkling2PackedVisionTower.from_encoder_groups(vc, dtype=DTYPE)
        self._pack_buffers: dict[int, dict[str, BlockPackBuffer]] = {}

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, text_neuron_config: NeuronConfig | None = None,
                     encoder_neuron_config: EncoderNeuronConfig | None = None):
        return cls(cls.text_config(hf_config, text_neuron_config), hf_config, encoder_neuron_config)

    # -- weights --

    @contextlib.contextmanager
    def _without_visual(self):
        """Hide the tower from the text loader, which loads (and checks) every ``named_parameters()`` entry."""
        visual = self._modules.pop("visual", None)
        try:
            yield
        finally:
            if visual is not None:
                self._modules["visual"] = visual

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None) -> None:
        with self._without_visual():
            super().load_weights(checkpoint_path, device, cache_dir)
        visual = getattr(self.visual, "_orig_mod", self.visual)
        visual.to_empty(device="cpu")  # the runner builds the model on the meta device
        d = self.vision_dims
        half = d.head_dim // 2
        visual.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        tensors = _vision_tensors(checkpoint_path, cache_dir)
        if tensors is None:
            with torch.no_grad():
                for p in visual.parameters():
                    p.normal_(0.0, 0.02)
        else:
            visual.load_state_dict_from_checkpoint(tensors)
        visual.to(device)

    # -- per-graph compiler arguments --

    def compiler_args_for(self, graph_type, example_inputs, base):
        """The encoder graph keeps the base level unless ``INKLING2_ENCODER_O`` is set; others as the text model."""
        import os

        if graph_type == "encoder":
            from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

            base = list(base or [])
            level = os.environ.get("INKLING2_ENCODER_O")
            return with_optimization_level(base, int(level)) if level else base
        return super().compiler_args_for(graph_type, example_inputs, base)

    def _scoped_compiler_args(self, graph_type):
        base = getattr(self, "_neuron_base_compiler_args", None)
        try:
            from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args
        except ImportError:  # CPU-only environments
            return contextlib.nullcontext()
        return scoped_compiler_args(None if base is None else self.compiler_args_for(graph_type, None, base))

    # -- encoder warmup (SupportsEncoderWarmup) --

    def get_encoder(self):
        return self.visual

    def build_encoder_synthetic_inputs(self, bucket: int, encoder_neuron_config, device) -> dict:
        d = self.vision_dims
        bs = encoder_neuron_config.encoder_attention_block_size
        nb = compiled_block_count(bucket, bs, encoder_neuron_config.dp_size)
        mf = d.merge * d.merge
        z = lambda *s, dtype: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        return {
            "patches": z(nb, bs, d.patch * d.patch * d.channels, dtype=DTYPE),
            "pos_idx": z(nb, bs, 4, dtype=torch.int64),
            "pos_w": z(nb, bs, 4, dtype=torch.float32),
            "cls_mask": z(nb, bs, 1, dtype=DTYPE),
            "cos": z(nb, bs, d.head_dim, dtype=torch.float32),
            "sin": z(nb, bs, d.head_dim, dtype=torch.float32),
            "bound_min": z(nb, bs, 1, dtype=torch.int32),
            "bound_max": z(nb, bs, 1, dtype=torch.int32),
            "merge_idx": z(nb, bs // mf, mf, dtype=torch.int64),
            "write_indices": z(nb * (bs // mf), dtype=torch.int64),
        }

    # -- encode --

    def _buffer(self, name: str, block_size: int, reserve: int) -> BlockPackBuffer:
        per_size = self._pack_buffers.setdefault(block_size, {})
        if name not in per_size:
            per_size[name] = BlockPackBuffer(reserve)
        return per_size[name]

    @staticmethod
    def _grids(image_grid) -> list[tuple[int, int]]:
        if isinstance(image_grid, (list, tuple)):
            image_grid = torch.stack([torch.as_tensor(g).reshape(2) for g in image_grid])
        return [(int(r), int(c)) for r, c in torch.as_tensor(image_grid).reshape(-1, 2).tolist()]

    def embed_multimodal(self, pixel_values=None, image_grid=None, encoder_cache=None,
                         mm_hashes: list[str] | None = None, **kwargs):
        """Encode the images of one step into the on-device encoder cache.

        pixel_values: the images' cells, ``[sum rows * cols, 40, 40, 3]`` (or one tensor per image), normalized on
        the host (``processing.py``); image_grid: ``[num_images, 2]`` (rows, cols); mm_hashes: one id per image."""
        if pixel_values is None or image_grid is None:
            raise ValueError("embed_multimodal needs pixel_values and image_grid (the Inkling 2 processor)")
        grids = self._grids(image_grid)
        sizes = [r * c for r, c in grids]
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = torch.cat([torch.as_tensor(p).reshape(-1, *p.shape[-3:]) for p in pixel_values])
        cells = list(pixel_values.split(sizes))
        if len(mm_hashes) != len(grids):
            raise ValueError(f"{len(mm_hashes)} item ids for {len(grids)} images")
        d, enc = self.vision_dims, self.encoder_neuron_config
        m, mf = d.merge, d.merge * d.merge
        tokens = [vit_rows(r, c, m) for r, c in grids]
        block_sizes = enc.get_attention_block_sizes()
        buckets = encoder_buckets(enc)
        by_size = enc.get_buckets_by_block_size()

        # encode in runs that each fit one compiled graph, before any cache block is allocated
        runs = split_items_for_bucket([[t] for t in tokens], block_sizes, buckets, enc.dp_size, by_size)
        if len(runs) > 1:
            for run in runs:
                self.embed_multimodal(pixel_values=torch.cat([cells[i] for i in run]),
                                      image_grid=torch.tensor([grids[i] for i in run]),
                                      encoder_cache=encoder_cache, mm_hashes=[mm_hashes[i] for i in run])
            return

        t0 = time.perf_counter()
        _, assignment = pack_vision_run(tokens, block_sizes, buckets, dp_size=enc.dp_size, buckets_by_size=by_size)
        bs, nb = assignment.block_size, assignment.num_blocks
        reserve = max(sh.num_blocks for sh in enc.get_encoder_graph_shapes() if sh.block_size == bs)
        cb = encoder_cache.block_size
        for i, n in enumerate(sizes):
            if n % cb:
                raise ValueError(f"image {i} has {n} tokens, not a multiple of encoder_cache_block_size ({cb}); "
                                 "set encoder_cache_block_size to 1 (the default)")

        hd = d.head_dim
        dt = getattr(self.visual, "_orig_mod", self.visual).dtype
        src = {k: [] for k in ("px", "pi", "pw", "cls", "cos", "sin")}
        merges = []
        for px, (r, c) in zip(cells, grids):
            pos_idx, pos_w, cos, sin, mi = image_tables(r, c, m, d.grid, hd, d.rope_theta)
            p = patchify(px.cpu().to(dt), m, d.patch)
            src["px"].append(torch.cat([p.new_zeros(1, p.shape[1]), p]))
            src["pi"].append(pos_idx)
            src["pw"].append(pos_w)
            cls = torch.zeros(len(pos_idx), 1, dtype=dt)
            cls[0] = 1
            src["cls"].append(cls)
            src["cos"].append(cos)
            src["sin"].append(sin)
            merges.append(mi)
        pd = d.patch * d.patch * d.channels
        spec = {"px": ((pd,), dt), "pi": ((4,), torch.int64), "pw": ((4,), torch.float32), "cls": ((1,), dt),
                "cos": ((hd,), torch.float32), "sin": ((hd,), torch.float32)}
        packed = {k: pack_into_blocks(src[k], assignment, self._buffer(k, bs, reserve).get(nb, bs, *spec[k]))
                  for k in spec}
        bmin = torch.zeros(nb, bs, 1, dtype=torch.int32)
        bmax = torch.zeros(nb, bs, 1, dtype=torch.int32)
        midx = torch.zeros(nb, bs // mf, mf, dtype=torch.int64)
        for b, members in enumerate(assignment.bins):
            off = moff = 0
            for i in sorted(members):
                n = tokens[i]
                bmin[b, off:off + n] = off
                bmax[b, off:off + n] = off + n
                midx[b, moff:moff + sizes[i]] = merges[i] + off
                off += n
                moff += sizes[i]

        # allocate only now: every check above passed
        per_image_blocks = [encoder_cache.allocate(h, [cb] * (n // cb)) for h, n in zip(mm_hashes, sizes)]
        write_indices = compute_cache_scatter_indices(tokens, assignment, per_image_blocks, m, cb,
                                                      encoder_cache.scratch_block_id)
        device = next(self.visual.parameters()).device
        t1 = time.perf_counter()
        with self._scoped_compiler_args("encoder"):
            self.visual(packed["px"].to(device), packed["pi"].to(device), packed["pw"].to(device),
                        packed["cls"].to(device), packed["cos"].to(device), packed["sin"].to(device),
                        bmin.to(device), bmax.to(device), midx.to(device), encoder_cache.buffer,
                        write_indices.to(device))
        logger.debug("[inkling2 encoder] %d images, %d rows, %d x %d block(s): host %.1f ms, dispatch %.1f ms",
                     len(tokens), sum(tokens), nb, bs, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3)


def encoder_buckets(encoder_neuron_config) -> list[int] | None:
    """The raw-token capacities of the compiled encoder graphs: ``num_encoder_input_buckets`` (vLLM Neuron
    0.32.0.1.4.0), or ``encoder_buckets`` from ``encoder_graph_shapes`` (newer releases)."""
    if hasattr(encoder_neuron_config, "num_encoder_input_buckets"):
        return encoder_neuron_config.num_encoder_input_buckets
    return getattr(encoder_neuron_config, "encoder_buckets", None)


def max_image_tokens(encoder_neuron_config: EncoderNeuronConfig, merge: int = 2) -> int | None:
    """The largest image (in language-model tokens) the compiled encoder takes: its ViT rows fit one attention
    block of the largest size and the largest bucket."""
    buckets = encoder_buckets(encoder_neuron_config)
    if not buckets:
        return None
    largest = min(max(encoder_neuron_config.get_attention_block_sizes()), max(buckets))
    return max(0, (largest - 1) // (merge * merge))


__all__ = ["Inkling2MMForCausalLM", "Inkling2PackedVisionTower", "image_tables", "max_image_tokens", "patchify",
           "vit_rows"]
