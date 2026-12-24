# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 vision tower (ViT + 2 x 2 merger / projector) in plain torch, numerically equivalent to Hugging Face's
``Inkling2VisionModel`` (transformers 5.27, ``pooler_output``).

Per image of ``rows x cols`` language-model tokens (``40 x 40`` px cells, see ``vision_preprocessing``):

* each cell is cut into 2 x 2 native 20 px patches; patches are kept in HF's block-major order (cell by cell, then
  ``(in_row, in_col)``), so the merger is a plain reshape of 4 consecutive patches;
* patch embedding (no bias) + the learned 32 x 32 position grid bilinearly resized (``align_corners=False``) to the
  native ``2 rows x 2 cols`` grid; a class token (``class_embedding + cls_position_embedding``) in front;
* ``ln_pre``, then pre-LN encoder layers: ``x += ls_1 * attn(ln_1(x))``, ``x += ls_2 * mlp(ln_2(x))`` with exact GELU;
* attention is full within an image and absent across images, with an axial 2D RoPE: the class token at (0, 0),
  patches at (row + 1, col + 1) in native patch units, the first half of each head's frequency pairs on the column,
  the second on the row. HF rotates interleaved channel pairs; here the q / k output rows of each head are permuted
  at load (even channels first, then odd) so the rotation is the usual rotate-half form -- q . k is unchanged;
* the class token is dropped, the 4 patches of each cell are concatenated, then ``proj_out(gelu(proj_in(.)))``
  (no projector bias) gives one ``text_hidden`` vector per cell.

Tensor parallelism: ``tp_size`` ranks each hold ``heads / tp_size`` heads (q / k / v and ``c_fc`` / ``proj_in`` rows
split, ``out_proj`` / ``c_proj`` / ``proj_out`` columns split; their biases on rank 0 only). ``all_reduce`` (sum over
the ranks, identity for ``tp_size == 1``) is called after ``out_proj`` and ``c_proj`` in each layer and, unless
``reduce_output=False``, on the projector output; with ``reduce_output=False`` the ranks' outputs sum to the full
result.
"""

from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

PREFIX = "model.visual."


def _cfg(cfg, name, *aliases, default=None):
    for key in (name, *aliases):
        val = cfg.get(key) if isinstance(cfg, Mapping) else getattr(cfg, key, None)
        if val is not None:
            return val
    return default


class VisionDims:
    """The vision config fields the tower needs. Accepts the config.json ``vision_config`` dict or an HF config."""

    def __init__(self, cfg):
        self.hidden = int(_cfg(cfg, "hidden_size", default=1024))
        self.layers = int(_cfg(cfg, "num_hidden_layers", default=23))
        self.heads = int(_cfg(cfg, "num_attention_heads", default=16))
        self.head_dim = self.hidden // self.heads
        mlp_ratio = float(_cfg(cfg, "mlp_ratio", default=4.0))
        self.intermediate = int(_cfg(cfg, "intermediate_size", default=int(self.hidden * mlp_ratio)))
        self.patch = int(_cfg(cfg, "patch_size", "native_patch_size", default=20))
        self.merge = int(_cfg(cfg, "spatial_merge_size", "adapter_merge_size", default=2))
        self.channels = int(_cfg(cfg, "num_channels", default=3))
        self.grid = int(_cfg(cfg, "posemb_grid_size", default=32))
        self.proj_hidden = int(_cfg(cfg, "projection_hidden_dim", default=4096))
        self.text_hidden = int(_cfg(cfg, "text_hidden_size", default=4608))
        self.eps = float(_cfg(cfg, "layer_norm_eps", default=1e-5))
        rope = _cfg(cfg, "rope_parameters", default=None) or {}
        self.rope_theta = float(rope.get("rope_theta", 10000.0))
        if _cfg(cfg, "projector_bias", default=False):
            raise NotImplementedError("projector_bias=True")
        if _cfg(cfg, "hidden_act", default="gelu") != "gelu":
            raise NotImplementedError("only exact GELU")
        if self.head_dim % 4:
            raise ValueError("axial RoPE needs head_dim % 4 == 0")


def rope_row_permutation(head_dim: int) -> torch.Tensor:
    """Per-head channel order turning HF's interleaved-pair rotation into rotate-half: even channels, then odd."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def _identity(t: torch.Tensor) -> torch.Tensor:
    return t


class _Layer(nn.Module):
    def __init__(self, d: VisionDims, heads: int, inter: int, dtype):
        super().__init__()
        D, qkv = d.hidden, heads * d.head_dim
        def p(*s):
            return nn.Parameter(torch.zeros(*s, dtype=dtype), requires_grad=False)

        self.ln_1_w, self.ln_1_b, self.ln_2_w, self.ln_2_b = p(D), p(D), p(D), p(D)
        self.qkv_w, self.qkv_b = p(3 * qkv, D), p(3 * qkv)  # [q; k; v] rows of this rank's heads (q / k permuted)
        self.out_w, self.out_b = p(D, qkv), p(D)  # out_b is zero on ranks > 0
        self.fc_w, self.fc_b = p(inter, D), p(inter)
        self.proj_w, self.proj_b = p(D, inter), p(D)  # proj_b is zero on ranks > 0
        self.ls_1, self.ls_2 = p(D), p(D)


class Inkling2VisionTower(nn.Module):
    """Vision tower: list of ``(pixel_values [rows * cols, 40, 40, 3], (rows, cols))`` -> ``[sum rows * cols,
    text_hidden]`` (one row per image token, images in order)."""

    def __init__(self, vision_cfg, tp_rank: int = 0, tp_size: int = 1, dtype: torch.dtype = torch.bfloat16,
                 all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None):
        super().__init__()
        d = self.dims = VisionDims(vision_cfg)
        for name, n in (("num_attention_heads", d.heads), ("intermediate_size", d.intermediate),
                        ("projection_hidden_dim", d.proj_hidden)):
            if n % tp_size:
                raise ValueError(f"{name}={n} is not divisible by tp_size={tp_size}")
        if tp_size > 1 and all_reduce is None:
            raise ValueError("tp_size > 1 needs an all_reduce")
        self.tp_rank, self.tp_size, self.dtype = tp_rank, tp_size, dtype
        self.all_reduce = all_reduce or _identity
        self.heads = d.heads // tp_size
        self.inter = d.intermediate // tp_size
        self.proj_hidden = d.proj_hidden // tp_size
        def p(*s):
            return nn.Parameter(torch.zeros(*s, dtype=dtype), requires_grad=False)

        D = d.hidden
        self.patch_w = p(D, d.patch * d.patch * d.channels)
        self.pos_grid = p(d.grid * d.grid, D)  # row-major (y, x) learned grid
        self.cls = p(D)  # class_embedding + cls_position_embedding
        self.ln_pre_w, self.ln_pre_b = p(D), p(D)
        self.layers = nn.ModuleList(_Layer(d, self.heads, self.inter, dtype) for _ in range(d.layers))
        self.proj_in_w = p(self.proj_hidden, d.merge * d.merge * D)
        self.proj_out_w = p(d.text_hidden, self.proj_hidden)
        half = d.head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (d.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half)),
                             persistent=False)

    # ---------------------------------------------------------------- loading
    def load_state_dict_from_checkpoint(self, tensors: Mapping[str, torch.Tensor], prefix: str = PREFIX) -> None:
        """Load from checkpoint names (``model.visual.backbone.*``, ``model.visual.proj_{in,out}.weight``), applying
        the q / k RoPE row permutation and this rank's TP slice. Raises on a missing or unexpected vision key."""
        d, r, n, hd = self.dims, self.tp_rank, self.tp_size, self.dims.head_dim
        used = set()

        def get(name):
            key = prefix + name
            if key not in tensors:
                raise KeyError(f"missing checkpoint tensor {key}")
            used.add(key)
            return tensors[key]

        def rows(t, parts):  # this rank's contiguous slice of dim 0
            return t.chunk(parts, 0)[r] if parts > 1 else t

        def cols(t, parts):
            return t.chunk(parts, 1)[r] if parts > 1 else t

        perm = rope_row_permutation(hd)

        def heads(t, permute):  # [H * hd, ...] -> this rank's heads, per-head rows permuted for q / k
            t = t.reshape(d.heads, hd, *t.shape[1:])
            if permute:
                t = t[:, perm]
            return rows(t, n).reshape(self.heads * hd, *t.shape[2:])

        def put(param, value):
            if tuple(param.shape) != tuple(value.shape):
                raise ValueError(f"shape {tuple(value.shape)} != {tuple(param.shape)}")
            param.data.copy_(value.to(param.dtype))

        first = r == 0
        bb = "backbone."
        put(self.patch_w, get(bb + "embeddings.patch_embedding.weight"))
        put(self.pos_grid, get(bb + "embeddings.position_embedding"))
        put(self.cls, get(bb + "embeddings.class_embedding").float() + get(bb + "embeddings.cls_position_embedding").float())
        put(self.ln_pre_w, get(bb + "ln_pre.weight"))
        put(self.ln_pre_b, get(bb + "ln_pre.bias"))
        for i, L in enumerate(self.layers):
            def g(s, i=i):
                return get(f"{bb}layers.{i}.{s}")

            for name in ("ln_1", "ln_2"):
                put(getattr(L, f"{name}_w"), g(f"{name}.weight"))
                put(getattr(L, f"{name}_b"), g(f"{name}.bias"))
            put(L.ls_1, g("ls_1.gamma"))
            put(L.ls_2, g("ls_2.gamma"))
            put(L.qkv_w, torch.cat([heads(g(f"self_attn.{x}_proj.weight"), x != "v") for x in "qkv"]))
            put(L.qkv_b, torch.cat([heads(g(f"self_attn.{x}_proj.bias"), x != "v") for x in "qkv"]))
            put(L.out_w, cols(g("self_attn.out_proj.weight"), n))
            put(L.out_b, g("self_attn.out_proj.bias") * float(first))
            put(L.fc_w, rows(g("mlp.c_fc.weight"), n))
            put(L.fc_b, rows(g("mlp.c_fc.bias"), n))
            put(L.proj_w, cols(g("mlp.c_proj.weight"), n))
            put(L.proj_b, g("mlp.c_proj.bias") * float(first))
        put(self.proj_in_w, rows(get("proj_in.weight"), n))
        put(self.proj_out_w, cols(get("proj_out.weight"), n))
        extra = sorted(k for k in tensors if k.startswith(prefix) and k not in used)
        if extra:
            raise KeyError(f"unexpected vision tensors: {extra[:5]}{' ...' if len(extra) > 5 else ''}")

    # ---------------------------------------------------------------- forward
    def _positions(self, rows: int, cols: int):
        """Block-major native-patch (y, x) coordinates of one image: [rows * cols * m * m, 2]."""
        m = self.dims.merge
        cy, cx, iy, ix = torch.meshgrid(torch.arange(rows), torch.arange(cols), torch.arange(m), torch.arange(m),
                                        indexing="ij")
        return torch.stack([(cy * m + iy).flatten(), (cx * m + ix).flatten()], -1)

    def _rope(self, pos: torch.Tensor):
        """cos / sin [S, 1, head_dim] (fp32, rotate-half layout) for (y, x) positions [S, 2] (class token at 0)."""
        inv = self.inv_freq.to(pos.device)
        ang = torch.cat([pos[:, 1:2].float() * inv, pos[:, 0:1].float() * inv], -1)  # columns first, then rows
        ang = torch.cat([ang, ang], -1)
        return ang.cos()[:, None], ang.sin()[:, None]

    @staticmethod
    def _apply_rope(t, cos, sin):
        dt = t.dtype
        t = t.to(torch.promote_types(dt, torch.float32))
        h = t.shape[-1] // 2
        rot = torch.cat([-t[..., h:], t[..., :h]], -1)
        return (t * cos + rot * sin).to(dt)

    def encode_image(self, pixel_values: torch.Tensor, grid: Sequence[int], reduce_output: bool = True) -> torch.Tensor:
        """One image: pixel_values [rows * cols, 40, 40, 3] -> [rows * cols, text_hidden]."""
        d, m, p = self.dims, self.dims.merge, self.dims.patch
        rows, cols = int(grid[0]), int(grid[1])
        n_cells = rows * cols
        if pixel_values.shape[0] != n_cells:
            raise ValueError(f"{pixel_values.shape[0]} cells for grid {rows} x {cols}")
        D, H, hd, dt = d.hidden, self.heads, d.head_dim, self.dtype
        dev = self.patch_w.device
        px = pixel_values.to(dev, dt)
        # [cells, m(in_row), p, m(in_col), p, C] -> [cells, in_row, in_col, p, p, C]: block-major native patches
        patches = px.reshape(n_cells, m, p, m, p, px.shape[-1]).transpose(2, 3).reshape(n_cells * m * m, -1)
        x = patches @ self.patch_w.T
        pos = self._positions(rows, cols).to(dev)
        grid_emb = self.pos_grid.to(torch.promote_types(dt, torch.float32)).T.reshape(1, D, d.grid, d.grid)
        grid_emb = F.interpolate(grid_emb, (rows * m, cols * m), mode="bilinear", align_corners=False)[0]
        x = x + grid_emb[:, pos[:, 0], pos[:, 1]].T.to(dt)
        x = torch.cat([self.cls[None], x])
        x = F.layer_norm(x, (D,), self.ln_pre_w, self.ln_pre_b, d.eps)
        cos, sin = self._rope(torch.cat([pos.new_zeros(1, 2), pos + 1]))
        S, qkv = x.shape[0], H * hd
        for L in self.layers:
            y = F.layer_norm(x, (D,), L.ln_1_w, L.ln_1_b, d.eps)
            q, k, v = (y @ L.qkv_w.T + L.qkv_b).split(qkv, -1)
            q = self._apply_rope(q.view(S, H, hd), cos, sin)
            k = self._apply_rope(k.view(S, H, hd), cos, sin)
            a = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.view(S, H, hd).transpose(0, 1))
            a = self.all_reduce(a.transpose(0, 1).reshape(S, qkv) @ L.out_w.T + L.out_b)
            x = x + L.ls_1 * a
            y = F.layer_norm(x, (D,), L.ln_2_w, L.ln_2_b, d.eps)
            y = self.all_reduce(F.gelu(y @ L.fc_w.T + L.fc_b) @ L.proj_w.T + L.proj_b)
            x = x + L.ls_2 * y
        merged = x[1:].reshape(n_cells, m * m * D)
        out = F.gelu(merged @ self.proj_in_w.T) @ self.proj_out_w.T
        return self.all_reduce(out) if reduce_output else out

    def forward(self, images: Sequence[tuple[torch.Tensor, Sequence[int]]], reduce_output: bool = True) -> torch.Tensor:
        """images: [(pixel_values [rows * cols, 40, 40, 3], (rows, cols)), ...] -> [sum rows * cols, text_hidden]."""
        outs = [self.encode_image(px, g, reduce_output) for px, g in images]
        if not outs:
            return torch.zeros(0, self.dims.text_hidden, dtype=self.dtype, device=self.patch_w.device)
        return torch.cat(outs)

    def forward_packed(self, pixel_values: torch.Tensor, grids: Sequence[Sequence[int]],
                       reduce_output: bool = True) -> torch.Tensor:
        """HF-style input: all images' cells concatenated plus their (rows, cols)."""
        sizes = [int(r) * int(c) for r, c in grids]
        return self.forward(list(zip(pixel_values.split(sizes), grids)), reduce_output)


__all__ = ["Inkling2VisionTower", "PREFIX", "VisionDims", "rope_row_permutation"]
