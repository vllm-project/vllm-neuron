# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the MiniMax-M2 contrib model.

``sigmoid_bias_topk_router``: the float32 router projection, sigmoid, biased
top-8 selection and renormalization (see :mod:`..router`).
"""

from .sigmoid_bias_topk_router import sigmoid_bias_topk_router

__all__ = ["sigmoid_bias_topk_router"]
