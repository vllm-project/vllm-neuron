# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the ERNIE 4.5 MoE model."""

from .ernie45_router_topk import (
    ernie45_router_topk,
    ernie45_router_topk_torch_ref,
)

__all__ = ["ernie45_router_topk", "ernie45_router_topk_torch_ref"]
