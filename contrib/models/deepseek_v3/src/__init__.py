# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 (``DeepseekV3ForCausalLM``) for vLLM Neuron, as a contrib model."""

from .config import DeepseekV3Config
from .factory import DeepseekV3ForCausalLM

__all__ = ["DeepseekV3Config", "DeepseekV3ForCausalLM"]
