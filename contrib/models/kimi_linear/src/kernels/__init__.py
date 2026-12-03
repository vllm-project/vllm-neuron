# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the Kimi-Linear contrib model."""

from .kda_recurrent import (
    kimi_linear_kda_recurrent,
    kimi_linear_kda_recurrent_torch_ref,
)

__all__ = ["kimi_linear_kda_recurrent", "kimi_linear_kda_recurrent_torch_ref"]
