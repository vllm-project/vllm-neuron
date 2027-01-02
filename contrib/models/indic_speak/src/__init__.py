# SPDX-License-Identifier: Apache-2.0
"""Text to speech with a Llama that writes SNAC audio tokens.

vLLM serves the language model with the built-in ``LlamaForCausalLM``. This package
has the other parts: the prompt, the token rules, the streaming windows and the
SNAC decoder. It registers no architecture.
"""

from .config import SnacConfig
from .factory import load_snac_decoder
from .guard import LoopDetector, max_speech_tokens
from .model import SnacDecoder
from .prompt import build_prompt
from .tokens import AudioTokens, split_levels
from .windower import StreamingWindower, Window

__all__ = [
    "AudioTokens",
    "LoopDetector",
    "SnacConfig",
    "SnacDecoder",
    "StreamingWindower",
    "Window",
    "build_prompt",
    "load_snac_decoder",
    "max_speech_tokens",
    "split_levels",
]
