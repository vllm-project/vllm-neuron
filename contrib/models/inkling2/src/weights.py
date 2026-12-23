# SPDX-License-Identifier: Apache-2.0
"""This rank's share of each Inkling 2 Mini checkpoint tensor, in the layouts ``ops.py`` reads.

Head-major layouts split contiguously by head: query channels ``h * 128 + d`` (3 heads a rank at TP 8), key / value
channels ``kvh * 128 + d`` (one KV head a rank), the relative-bias projection rows ``h * 16 + r``, the dynamic
convolution's tap rows ``kvh * 4 + lag``. The experts keep all 128 experts on every rank and split the intermediate
dim (1152 / TP).

Experts are stored NVFP4 (layers 0 to 19) or MXFP8 (20 to 23) and dequantized to bf16 here, as Hugging Face does at
load (``Inkling2LoopDequantizeExperts``): the per-expert ``amax`` is rounded to bf16 first, as HF's load casts it.
``w13`` interleaves the rows (gate ``i`` at row ``2i``, up ``i`` at ``2i + 1``), so one rank's rows are one
contiguous block of ``2 * I_r``; the result is ``[gate (I_r) | up (I_r)]`` per expert.
"""

from __future__ import annotations

import torch

DTYPE = torch.bfloat16
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def rows(t, rank: int, n: int) -> torch.Tensor:
    return t[rank * n:(rank + 1) * n]


def cols(t, rank: int, n: int) -> torch.Tensor:
    return t[:, rank * n:(rank + 1) * n]


def nvfp4(codes: torch.Tensor, scale: torch.Tensor, amax: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """``codes [E, R, C/2]`` uint8 (even element in the low nibble), ``scale [E, R, C/16]`` e4m3, per-expert
    ``amax [E]`` and scalar ``denom``: ``E2M1[code] * scale * amax / denom`` in fp32, returned bf16 ``[E, R, C]``."""
    table = torch.tensor(E2M1, dtype=torch.float32)
    c = codes.to(torch.uint8).long()
    vals = torch.stack((table[c & 0xF], table[c >> 4]), dim=-1).reshape(*c.shape[:-1], -1)   # [E, R, C]
    s = scale.to(torch.bfloat16).float().repeat_interleave(16, dim=-1)
    factor = amax.to(torch.bfloat16).float() / denom.to(torch.bfloat16).float().reshape(())
    return (vals * s * factor.view(-1, 1, 1)).to(DTYPE)


def mxfp8(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``values [E, R, C]`` e4m3, ``scale [E, R, C/32]`` E8M0: ``value * 2 ** (scale - 127)``, returned bf16."""
    s = torch.exp2(scale.to(torch.uint8).float() - 127).repeat_interleave(32, dim=-1)
    return (values.float() * s).to(DTYPE)


def gate_up(w13, scale, amax, denom, rank: int, inter_r: int) -> torch.Tensor:
    """This rank's ``[E, 2 * I_r, H]``: ``[gate | up]`` of intermediate channels ``rank * I_r ...``."""
    r0, r1 = 2 * inter_r * rank, 2 * inter_r * (rank + 1)
    if amax is not None:
        w = nvfp4(w13[:, r0:r1, :], scale[:, r0:r1, :], amax[:], denom[:])
    else:
        w = mxfp8(w13[:, r0:r1, :], scale[:, r0:r1, :])
    return torch.cat([w[:, 0::2], w[:, 1::2]], dim=1).contiguous()


def down(w2, scale, amax, denom, rank: int, inter_r: int) -> torch.Tensor:
    """This rank's ``[E, H, I_r]`` of the down projection (input channels ``rank * I_r ...``)."""
    if amax is not None:
        c0, c1 = inter_r * rank, inter_r * (rank + 1)
        return nvfp4(w2[:, :, c0 // 2:c1 // 2], scale[:, :, c0 // 16:c1 // 16], amax[:], denom[:]).contiguous()
    return mxfp8(w2[:], scale[:])[:, :, inter_r * rank:inter_r * (rank + 1)].contiguous()


def message_queries(q, kv) -> torch.Tensor:
    """``middle_cycle_cross_pass_queries`` and ``..._kv_queries`` (``[2 * loop_layers, H]`` each) as
    ``[loop_layers, 4, H]`` fp32 (query, key, value, mlp)."""
    q, kv = q[:].float(), kv[:].float()
    q, kv = q.view(-1, 2, q.shape[-1]), kv.view(-1, 2, kv.shape[-1])
    return torch.cat([q[:, 0:1], kv, q[:, 1:2]], dim=1).contiguous()


def lm_head(w, rank: int, rows_per_rank: int, unpadded: int) -> torch.Tensor:
    """Rows ``rank * R ...`` of the first ``unpadded`` rows of the unembedding, zero-padded to ``R``."""
    r0 = rank * rows_per_rank
    r1 = min(r0 + rows_per_rank, unpadded)
    hidden = (w.get_shape() if hasattr(w, "get_shape") else w.shape)[-1]   # a safetensors slice or a tensor
    out = torch.zeros(rows_per_rank, hidden, dtype=DTYPE)
    if r1 > r0:
        out[:r1 - r0] = w[r0:r1].to(DTYPE)
    return out


def gate_up_plain(w13, rank: int, inter_r: int) -> torch.Tensor:
    """Unquantized ``w13 [E, 2I, H]`` (rows interleaved like the quantized ones): this rank's ``[E, 2 I_r, H]``."""
    r0, r1 = 2 * inter_r * rank, 2 * inter_r * (rank + 1)
    w = w13[:, r0:r1, :].to(DTYPE)
    return torch.cat([w[:, 0::2], w[:, 1::2]], dim=1).contiguous()


def down_plain(w2, rank: int, inter_r: int) -> torch.Tensor:
    """Unquantized ``w2 [E, H, I]``: this rank's ``[E, H, I_r]``."""
    return w2[:, :, inter_r * rank:inter_r * (rank + 1)].to(DTYPE).contiguous()


# trn2 decodes float8_e4m3fn bytes as IEEE e4m3 (max 240; the plugin compiles with
# --experimental-unsafe-fp8e4m3fn-as-fp8e4m3, and NKI kernels read the same bytes). The two formats agree on every
# value up to 240, so codes are scaled into +-240: the bytes then mean the same thing on device, on CPU and in torch.
FP8_E4M3_MAX = 240.0


def to_fp8_e4m3(w_in_out: torch.Tensor, per: str = "out"):
    """Requantize dequantized experts ``[E, in, out]`` to e4m3 with a bf16 scale per (expert, channel).

    ``per="out"`` (gate_up): one scale per output column, shape ``[E, 1, out]``; ``x @ (codes * s) = (x @ codes) * s``,
    so the scale multiplies the matmul's ``[T, out]`` result, not the weights.
    ``per="in"`` (down): one scale per input row, shape ``[E, in, 1]``; ``a @ (s * codes) = (a * s) @ codes``, so the
    scale folds into the activation ``a`` together with the routing weight, and the experts' outputs can still sum
    in one accumulator.
    Returns ``(codes [E, in, out] e4m3, scale)``, ``w ~= codes * scale``."""
    w = w_in_out.float()
    amax = w.abs().amax(dim=1 if per == "out" else 2, keepdim=True).clamp_(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(DTYPE).float().clamp_(min=1e-12)   # bf16-representable scale
    codes = (w / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.contiguous(), scale.to(DTYPE).contiguous()


def expert_formats(checkpoint_path: str, num_layers: int) -> dict:
    """Per layer, how the checkpoint stores the experts: ``nvfp4``, ``mxfp8`` or ``bf16`` (no scale tensors), read
    from the safetensors index (or the single file's keys)."""
    import json
    import os

    keys = None
    idx = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.exists(idx):
        keys = set(json.load(open(idx))["weight_map"])
    else:
        from safetensors import safe_open
        f = os.path.join(checkpoint_path, "model.safetensors")
        if os.path.exists(f):
            with safe_open(f, "pt") as s:
                keys = set(s.keys())
    out = {}
    if keys is None:
        return out
    for L in range(num_layers):
        e = f"model.llm.layers.{L}.mlp.experts.w13_weight"
        if e + "_amax" in keys:
            out[L] = "nvfp4"
        elif e + "_scale" in keys:
            out[L] = "mxfp8"
        elif e in keys:
            out[L] = "bf16"
    return out
