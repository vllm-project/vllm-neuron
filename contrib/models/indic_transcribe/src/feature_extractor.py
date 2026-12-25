# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2026, Bodhan.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mel front end of IndicCanary (host, fp32).

Copied from the checkpoint's ``feature_extraction_indic_canary.py``
(Apache-2.0; derived from NeMo ``FilterbankFeatures``) so that the processor
needs no remote code. The math is unchanged:

* stft(n_fft=512, hop=160, win=400, center=True, reflect pad), with the
  ``hann(400, periodic=False)`` window of the checkpoint;
* magnitude, power 2, the checkpoint mel ``fb`` matmul, ``log(x + 2**-24)``;
* per-feature normalization over the true length: mean, the unbiased std,
  then ``std += 1e-5``;
* ``seq_len = floor(samples / 160) + 1``; the frames after it are zero.

Resampling must use torchaudio ``sinc_interp_hann`` to match the production
path; ``resample`` does that. The processor gives 16 kHz audio to
``features``.
"""

from __future__ import annotations

import os

import torch
from torch import nn

FEATURE_FILE = "feature_extractor.safetensors"
SAMPLE_RATE = 16000
HOP_LENGTH = 160
CONSTANT = 1e-5
LOG_ZERO_GUARD = 2.0**-24


def mel_len_for_samples(num_samples: int) -> int:
    """Valid mel frames for ``num_samples`` 16 kHz samples."""
    return num_samples // HOP_LENGTH + 1


class IndicCanaryFeatureExtractor(nn.Module):
    sample_rate = SAMPLE_RATE
    n_fft = 512
    win_length = 400
    hop_length = HOP_LENGTH
    n_mels = 128

    def __init__(self):
        super().__init__()
        self.preemph = 0.97
        self.register_buffer(
            "window", torch.hann_window(self.win_length, periodic=False)
        )
        self.register_buffer("fb", torch.zeros(1, self.n_mels, self.n_fft // 2 + 1))
        self._resamplers = {}

    def resample(self, audio: torch.Tensor, orig_sr: int) -> torch.Tensor:
        """torchaudio sinc_interp_hann resample, trimmed to lhotse's sample count."""
        if orig_sr == self.sample_rate:
            return audio
        from decimal import ROUND_HALF_UP, Decimal

        import torchaudio

        if orig_sr not in self._resamplers:
            self._resamplers[orig_sr] = torchaudio.transforms.Resample(
                orig_freq=orig_sr, new_freq=self.sample_rate
            )
        out = self._resamplers[orig_sr](audio)
        duration = audio.shape[-1] / orig_sr
        n = int(
            Decimal(round(duration * self.sample_rate, 8)).quantize(
                0, rounding=ROUND_HALF_UP
            )
        )
        if out.shape[-1] > n:
            out = out[..., :n]
        elif out.shape[-1] < n:
            out = torch.nn.functional.pad(out, (0, n - out.shape[-1]))
        return out

    @torch.no_grad()
    def forward(
        self, audio: torch.Tensor, sample_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """audio ``[B, S]`` fp32 16 kHz; sample_lens ``[B]``. Gives ``[B, 128, T]`` and lengths."""
        x = audio.to(torch.float32)
        seq_len = (torch.floor_divide(sample_lens, self.hop_length) + 1).to(torch.long)
        if bool((seq_len <= 1).any()):
            raise ValueError(
                "The audio is shorter than one hop (160 samples). Send at least "
                "1 s of audio."
            )
        x = torch.cat((x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]), dim=1)
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(dtype=torch.float),
            center=True,
            return_complex=True,
        )
        x = torch.view_as_real(x)
        x = torch.sqrt(x.pow(2).sum(-1))
        x = x.pow(2.0)
        x = torch.matmul(self.fb.to(x.dtype), x)
        x = torch.log(x + LOG_ZERO_GUARD)
        b, _, t = x.shape
        time_steps = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        valid_mask = time_steps < seq_len.unsqueeze(1)
        denom = valid_mask.sum(dim=1)
        mean = torch.where(valid_mask.unsqueeze(1), x, 0.0).sum(
            dim=2
        ) / denom.unsqueeze(1)
        std = torch.sqrt(
            torch.sum(
                torch.where(valid_mask.unsqueeze(1), x - mean.unsqueeze(2), 0.0) ** 2,
                dim=2,
            )
            / (denom.unsqueeze(1) - 1.0)
        )
        std += CONSTANT
        x = (x - mean.unsqueeze(2)) / std.unsqueeze(2)
        x = x.masked_fill(~valid_mask.unsqueeze(1), 0.0)
        return x, seq_len

    @classmethod
    def from_pretrained(cls, load_dir: str) -> IndicCanaryFeatureExtractor:
        from safetensors.torch import load_file

        fe = cls()
        tensors = load_file(os.path.join(load_dir, FEATURE_FILE))
        fe.fb.copy_(tensors["fb"])
        fe.window.copy_(tensors["window"])
        return fe.eval()
