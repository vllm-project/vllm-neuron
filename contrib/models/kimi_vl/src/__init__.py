# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Kimi-VL text decoder for vLLM Neuron, as a contrib model."""

from .config import KimiVLTextConfig
from .factory import KimiVLForConditionalGeneration

__all__ = ["KimiVLForConditionalGeneration", "KimiVLTextConfig"]
