# SPDX-License-Identifier: Apache-2.0
"""Falcon (new decoder architecture) for vLLM Neuron, as a contrib model."""

from .config import FalconConfig
from .factory import FalconForCausalLM

__all__ = ["FalconForCausalLM", "FalconConfig"]
