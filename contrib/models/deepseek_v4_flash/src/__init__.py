# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V4-Flash (``DeepseekV4ForCausalLM``) for vLLM on Neuron."""

from .config import DeepseekV4FlashConfig
from .factory import DeepseekV4ForCausalLM

__all__ = ["DeepseekV4ForCausalLM", "DeepseekV4FlashConfig"]
