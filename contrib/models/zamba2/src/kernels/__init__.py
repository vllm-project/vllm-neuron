# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the Zamba2 Mamba-2 mixer: causal conv1d and the SSD scan."""

from .causal_conv1d import (
    MAX_TAPS,
    causal_conv1d_decode,
    causal_conv1d_decode_impl,
    causal_conv1d_prefill,
    causal_conv1d_prefill_impl,
)
from .ssd_decode import ssd_decode, ssd_decode_impl
from .ssd_prefill import (
    CHUNK,
    MAX_HEAD_DIM,
    MAX_STATE,
    ssd_prefill,
    ssd_prefill_impl,
)

__all__ = [
    "CHUNK",
    "MAX_HEAD_DIM",
    "MAX_STATE",
    "MAX_TAPS",
    "causal_conv1d_decode",
    "causal_conv1d_decode_impl",
    "causal_conv1d_prefill",
    "causal_conv1d_prefill_impl",
    "ssd_decode",
    "ssd_decode_impl",
    "ssd_prefill",
    "ssd_prefill_impl",
]
