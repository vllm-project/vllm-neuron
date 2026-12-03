# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Qianfan-OCR (``QianfanOCRForConditionalGeneration``) text decoder for vLLM on Neuron."""

from .config import QianfanOCRTextConfig
from .factory import QianfanOCRForConditionalGeneration

__all__ = ["QianfanOCRForConditionalGeneration", "QianfanOCRTextConfig"]
