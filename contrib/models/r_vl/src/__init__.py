# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""R-4B (``RForConditionalGeneration``) for vLLM on Neuron."""

from .config import RConfig, RTextConfig, RVisionConfig
from .factory import RForConditionalGeneration

__all__ = [
    "RConfig",
    "RForConditionalGeneration",
    "RTextConfig",
    "RVisionConfig",
]
