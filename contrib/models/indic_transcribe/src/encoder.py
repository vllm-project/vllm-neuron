# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2026, Bodhan.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FastConformer audio encoder of IndicCanary (bf16, with fp32 islands).

Adapted from the checkpoint's ``modeling_indic_canary.py`` (Apache-2.0,
Copyright (c) 2020 NVIDIA CORPORATION, Copyright (c) 2026 Bodhan), classes
``IndicCanaryPreEncode``, ``IndicCanaryRelPositionalEncoding``,
``IndicCanaryRelPosAttention``, ``IndicCanaryConformerConvolution`` and
``IndicCanaryConformerLayer``.

One graph is compiled for each encoder bucket. A bucket holds ``num_blocks``
encoder-cache blocks of 32 rows, so the mel input of a bucket has
``T_mel = 256 * num_blocks`` frames and the output has ``32 * num_blocks``
rows. The processor pads the mel (never the audio) to the bucket. The encoder
masks the padded frames so that the valid rows equal a true-length run:

* The HF subsampling is not length-masked. A true-length run sees the conv
  zero padding after the last valid frame of each stage; in a padded bucket
  those frames hold ``relu(bias)``. So the frames at or after the valid length
  are zeroed after each subsampling stage.
* The attention uses an additive ``-1e9`` key/query mask in fp32, and the
  probabilities are multiplied by the query-valid mask (HF fills 0 after the
  softmax).
* The padded frames are zeroed before each depthwise conv, as HF does.

Numerics (measured against the HF fp32 reference):

* The rel-pos (Transformer-XL) attention logits reach about 2.5k at layer 18.
  bf16 rounding of these logits moves the encoder output past the tolerance.
  So every layer computes q + pos_bias_u/v, k, p, ``AC``, ``BD``, rel_shift,
  the sum, the 1/sqrt(d_k) scale, the mask and the softmax in fp32. A bf16
  Q/K input to an fp32-accumulating matmul is not enough.
* LayerNorm runs in fp32. attn @ V, the Linear layers, the conv module, the
  FFNs and the residual stream stay bf16.
* BatchNorm (eval) is folded into the depthwise conv at load time, in fp32.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import nn

NEG_BIG = -1.0e9
# Encoder rows for each encoder-cache block, and mel frames for each row.
ROWS_PER_BLOCK = 32
SUBSAMPLING_FACTOR = 8


def sub_len(length: int) -> int:
    """One stride-2 conv stage of the subsampling, on a python int."""
    return (length - 1) // 2 + 1


def encoder_rows_for_mel_len(mel_len: int) -> int:
    """Valid encoder rows for ``mel_len`` valid mel frames (3 stride-2 stages)."""
    return sub_len(sub_len(sub_len(mel_len)))


def rel_pos_table(max_rows: int, d_model: int) -> torch.Tensor:
    """NeMo RelPositionalEncoding table for positions ``max_rows-1 .. -(max_rows-1)``.

    The same computation as ``IndicCanaryRelPositionalEncoding.extend_pe`` (fp32).
    ``rel_pos_slice`` gives the center slice for a shorter length, which equals
    the table that HF builds for that length.

    Returns:
        ``[2 * max_rows - 1, d_model]`` fp32.
    """
    positions = torch.arange(
        max_rows - 1, -max_rows, -1, dtype=torch.float32
    ).unsqueeze(1)
    pe = torch.zeros(positions.size(0), d_model)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * -(math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe


class _LayerNormFP32(nn.LayerNorm):
    """LayerNorm with fp32 parameters and math. Gives fp32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(), self.normalized_shape, self.weight, self.bias, self.eps
        )


class IndicCanarySubsampling(nn.Module):
    """dw_striding subsampling (8x in time and frequency) with per-stage masks."""

    def __init__(self, channels: int, n_mels: int, d_model: int, dtype):
        super().__init__()
        self.conv0 = nn.Conv2d(1, channels, 3, 2, 1, dtype=dtype)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, 2, 1, groups=channels, dtype=dtype
        )
        self.conv3 = nn.Conv2d(channels, channels, 1, dtype=dtype)
        self.conv5 = nn.Conv2d(
            channels, channels, 3, 2, 1, groups=channels, dtype=dtype
        )
        self.conv6 = nn.Conv2d(channels, channels, 1, dtype=dtype)
        freq = n_mels
        for _ in range(3):
            freq = sub_len(freq)
        self.out = nn.Linear(channels * freq, d_model, dtype=dtype)

    @staticmethod
    def _stage_len(length: torch.Tensor) -> torch.Tensor:
        return torch.floor((length - 1.0) / 2.0 + 1.0)

    def forward(
        self, x: torch.Tensor, mel_len: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: ``[B, T_mel, n_mels]``; mel_len: ``[B]`` fp32. Gives rows and lengths."""
        dt = self.out.weight.dtype
        l1 = self._stage_len(mel_len)
        l2 = self._stage_len(l1)
        l3 = self._stage_len(l2)
        x = x.unsqueeze(1).to(dt)
        x = F.relu(self.conv0(x))
        t1 = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)
        x = x * (t1.view(1, 1, -1, 1) < l1.view(-1, 1, 1, 1)).to(dt)
        x = F.relu(self.conv3(self.conv2(x)))
        t2 = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)
        x = x * (t2.view(1, 1, -1, 1) < l2.view(-1, 1, 1, 1)).to(dt)
        x = F.relu(self.conv6(self.conv5(x)))
        b, _c, t, _f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, -1))
        return x, l3


class IndicCanaryFeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dtype):
        super().__init__()
        self.linear1 = nn.Linear(d_model, ffn_dim, dtype=dtype)
        self.linear2 = nn.Linear(ffn_dim, d_model, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class IndicCanaryRelPosAttention(nn.Module):
    """Transformer-XL rel-pos attention. The score path runs in fp32."""

    def __init__(self, d_model: int, num_heads: int, dtype):
        super().__init__()
        self.h = num_heads
        self.d_k = d_model // num_heads
        self.s_d_k = math.sqrt(self.d_k)
        self.linear_q = nn.Linear(d_model, d_model, dtype=dtype)
        self.linear_k = nn.Linear(d_model, d_model, dtype=dtype)
        self.linear_v = nn.Linear(d_model, d_model, dtype=dtype)
        self.linear_out = nn.Linear(d_model, d_model, dtype=dtype)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        # fp32: the biases are added in the fp32 score island.
        self.pos_bias_u = nn.Parameter(
            torch.empty(self.h, self.d_k, dtype=torch.float32)
        )
        self.pos_bias_v = nn.Parameter(
            torch.empty(self.h, self.d_k, dtype=torch.float32)
        )

    @staticmethod
    def rel_shift(x: torch.Tensor) -> torch.Tensor:
        b, h, qlen, pos_len = x.size()
        x = F.pad(x, pad=(1, 0))
        x = x.view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(
        self,
        x: torch.Tensor,
        att_bias: torch.Tensor,
        q_valid: torch.Tensor,
        pos_emb: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k).float()
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2).float()
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = (
            self.linear_pos(pos_emb)
            .view(pos_emb.size(0), -1, self.h, self.d_k)
            .transpose(1, 2)
            .float()
        )
        # fp32 score island (see the module docstring).
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        matrix_bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        scores = (matrix_ac + matrix_bd[:, :, :, :t]) / self.s_d_k
        attn = torch.softmax(scores + att_bias, dim=-1) * q_valid
        out = torch.matmul(attn.to(v.dtype), v).transpose(1, 2).reshape(b, t, -1)
        return self.linear_out(out)


class IndicCanaryConvModule(nn.Module):
    """Conformer conv module. BatchNorm is folded into ``depthwise`` at load."""

    def __init__(self, d_model: int, kernel_size: int, dtype):
        super().__init__()
        # The 1x1 convs run as Linear on [B, T, C].
        self.pointwise1 = nn.Linear(d_model, 2 * d_model, dtype=dtype)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            dtype=dtype,
        )
        self.pointwise2 = nn.Linear(d_model, d_model, dtype=dtype)

    def forward(self, x: torch.Tensor, valid_btc: torch.Tensor) -> torch.Tensor:
        x = F.glu(self.pointwise1(x), dim=-1) * valid_btc
        x = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
        return self.pointwise2(F.silu(x))


class IndicCanaryConformerLayer(nn.Module):
    def __init__(
        self, d_model: int, num_heads: int, ffn_dim: int, kernel_size: int, dtype
    ):
        super().__init__()
        self.dtype = dtype
        self.fc_factor = 0.5
        self.norm_feed_forward1 = _LayerNormFP32(d_model, dtype=torch.float32)
        self.feed_forward1 = IndicCanaryFeedForward(d_model, ffn_dim, dtype)
        self.norm_self_att = _LayerNormFP32(d_model, dtype=torch.float32)
        self.self_attn = IndicCanaryRelPosAttention(d_model, num_heads, dtype)
        self.norm_conv = _LayerNormFP32(d_model, dtype=torch.float32)
        self.conv = IndicCanaryConvModule(d_model, kernel_size, dtype)
        self.norm_feed_forward2 = _LayerNormFP32(d_model, dtype=torch.float32)
        self.feed_forward2 = IndicCanaryFeedForward(d_model, ffn_dim, dtype)
        self.norm_out = _LayerNormFP32(d_model, dtype=torch.float32)

    def forward(self, x, att_bias, q_valid, pos_emb, valid_btc):
        dt = self.dtype
        r = x + self.feed_forward1(self.norm_feed_forward1(x).to(dt)) * self.fc_factor
        r = r + self.self_attn(self.norm_self_att(r).to(dt), att_bias, q_valid, pos_emb)
        r = r + self.conv(self.norm_conv(r).to(dt), valid_btc)
        r = r + self.feed_forward2(self.norm_feed_forward2(r).to(dt)) * self.fc_factor
        return self.norm_out(r).to(dt)


class IndicCanaryAudioEncoder(nn.Module):
    """Subsampling + Conformer stack. Writes its rows into the encoder cache.

    ``forward(input_features [1, n_mels, T_mel] fp32, feature_lens [1] int32,
    write_block_ids [num_blocks] int64, encoder_cache_buffer)``. ``T_mel`` is
    ``256 * num_blocks``. The rows ``[32 * num_blocks, d_model]`` go to the
    cache blocks ``write_block_ids``. The rows at or after the valid length are
    padding; the prefill reads only the valid rows.
    """

    def __init__(self, config):
        super().__init__()
        ec = config.encoder_config
        dtype = ec.torch_dtype
        self.dtype = dtype
        self.d_model = ec.d_model
        self.max_rows = ec.max_encoder_rows
        self.subsampling = IndicCanarySubsampling(
            ec.subsampling_conv_channels, ec.num_mel_bins, ec.d_model, dtype
        )
        self.layers = nn.ModuleList(
            IndicCanaryConformerLayer(
                ec.d_model,
                ec.encoder_attention_heads,
                ec.encoder_ffn_dim,
                ec.conv_kernel_size,
                dtype,
            )
            for _ in range(ec.encoder_layers)
        )
        # [2 * max_rows - 1, d_model] in the weight dtype. load_weights sets it,
        # because the model is built on the meta device.
        self.pos_table = None

    def forward(
        self,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        write_block_ids: torch.Tensor | None = None,
        encoder_cache_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mel_len = feature_lens.to(torch.float32)
        x, rows_len = self.subsampling(input_features.transpose(1, 2), mel_len)
        b, t, _ = x.shape
        center = self.max_rows - 1
        pos_emb = self.pos_table[center - (t - 1) : center + t].unsqueeze(0)
        idx = torch.arange(t, device=x.device, dtype=torch.float32)
        valid = (idx.view(1, t) < rows_len.view(-1, 1)).to(torch.float32)
        pair = valid.unsqueeze(2) * valid.unsqueeze(1)
        att_bias = ((1.0 - pair) * NEG_BIG).unsqueeze(1)
        q_valid = valid.view(b, 1, t, 1)
        valid_btc = valid.unsqueeze(-1).to(self.dtype)
        for layer in self.layers:
            x = layer(x, att_bias, q_valid, pos_emb, valid_btc)
        if encoder_cache_buffer is not None:
            rows = x.reshape(-1, ROWS_PER_BLOCK, self.d_model)
            encoder_cache_buffer.index_put_(
                (write_block_ids,), rows.to(encoder_cache_buffer.dtype)
            )
        return x

    # ------------------------------------------------------------------
    # Weights
    # ------------------------------------------------------------------

    @staticmethod
    def checkpoint_state_dict(
        tensors: dict[str, torch.Tensor], num_layers: int
    ) -> dict:
        """Map the checkpoint encoder tensors to this module's parameter names.

        The BatchNorm of each conv module is folded into the depthwise conv in
        fp32. The 1x1 convs become Linear weights.

        Args:
            tensors: The checkpoint tensors under ``model.encoder.`` (fp32), with
                that prefix removed.
            num_layers: Conformer layers to map.
        """
        sd: dict[str, torch.Tensor] = {}
        for ours, theirs in (
            ("conv0", 0),
            ("conv2", 2),
            ("conv3", 3),
            ("conv5", 5),
            ("conv6", 6),
        ):
            sd[f"subsampling.{ours}.weight"] = tensors[
                f"pre_encode.conv.{theirs}.weight"
            ]
            sd[f"subsampling.{ours}.bias"] = tensors[f"pre_encode.conv.{theirs}.bias"]
        sd["subsampling.out.weight"] = tensors["pre_encode.out.weight"]
        sd["subsampling.out.bias"] = tensors["pre_encode.out.bias"]
        for i in range(num_layers):
            p = f"layers.{i}."
            for n in (
                "norm_feed_forward1",
                "norm_self_att",
                "norm_conv",
                "norm_feed_forward2",
                "norm_out",
            ):
                sd[f"{p}{n}.weight"] = tensors[f"{p}{n}.weight"]
                sd[f"{p}{n}.bias"] = tensors[f"{p}{n}.bias"]
            for ff in ("feed_forward1", "feed_forward2"):
                for lin in ("linear1", "linear2"):
                    sd[f"{p}{ff}.{lin}.weight"] = tensors[f"{p}{ff}.{lin}.weight"]
                    sd[f"{p}{ff}.{lin}.bias"] = tensors[f"{p}{ff}.{lin}.bias"]
            for lin in ("linear_q", "linear_k", "linear_v", "linear_out"):
                sd[f"{p}self_attn.{lin}.weight"] = tensors[f"{p}self_attn.{lin}.weight"]
                sd[f"{p}self_attn.{lin}.bias"] = tensors[f"{p}self_attn.{lin}.bias"]
            sd[f"{p}self_attn.linear_pos.weight"] = tensors[
                f"{p}self_attn.linear_pos.weight"
            ]
            sd[f"{p}self_attn.pos_bias_u"] = tensors[f"{p}self_attn.pos_bias_u"]
            sd[f"{p}self_attn.pos_bias_v"] = tensors[f"{p}self_attn.pos_bias_v"]
            c = f"{p}conv."
            sd[f"{c}pointwise1.weight"] = tensors[f"{c}pointwise_conv1.weight"][:, :, 0]
            sd[f"{c}pointwise1.bias"] = tensors[f"{c}pointwise_conv1.bias"]
            sd[f"{c}pointwise2.weight"] = tensors[f"{c}pointwise_conv2.weight"][:, :, 0]
            sd[f"{c}pointwise2.bias"] = tensors[f"{c}pointwise_conv2.bias"]
            bn = f"{c}batch_norm."
            scale = tensors[f"{bn}weight"].float() / torch.sqrt(
                tensors[f"{bn}running_var"].float() + 1e-5
            )
            sd[f"{c}depthwise.weight"] = tensors[
                f"{c}depthwise_conv.weight"
            ].float() * scale.view(-1, 1, 1)
            sd[f"{c}depthwise.bias"] = (
                tensors[f"{c}depthwise_conv.bias"].float()
                - tensors[f"{bn}running_mean"].float()
            ) * scale + tensors[f"{bn}bias"].float()
        return sd

    def load_weights(self, checkpoint_path: str, device: torch.device) -> None:
        """Load, fold and cast the encoder weights, then build the rel-pos table."""
        from safetensors import safe_open

        prefix = "model.encoder."
        tensors = {}
        with safe_open(
            os.path.join(checkpoint_path, "model.safetensors"), framework="pt"
        ) as f:
            for key in f.keys():  # noqa: SIM118 (safe_open handle: keys() only)
                if key.startswith(prefix):
                    tensors[key[len(prefix) :]] = f.get_tensor(key)
        sd = self.checkpoint_state_dict(tensors, len(self.layers))
        own = dict(self.named_parameters())
        missing = sorted(set(own) - set(sd))
        if missing:
            raise RuntimeError(
                f"The checkpoint has no encoder tensor for {len(missing)} "
                f"parameters, for example {missing[:3]}."
            )
        sd = {k: v.to(own[k].dtype).to(device) for k, v in sd.items() if k in own}
        self.load_state_dict(sd, strict=True, assign=True)
        self.pos_table = (
            rel_pos_table(self.max_rows, self.d_model).to(self.dtype).to(device)
        )
