# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The ``hunyuan_v1_dense`` tokenizer mode: the checkpoint tokenizer plus its BOS.

Hunyuan-7B-Instruct starts a sequence with ``<|startoftext|>``, the BOS token
of its tokenizer: the chat template opens every user turn with it. The
checkpoint's ``tokenizer.json`` never adds that token, so a plain-text prompt
(``/v1/completions``, or ``LLM.generate`` on a string) reaches the model
without it. On such a prompt the checkpoint tends to repeat one token or a
short string; this is a property of the checkpoint, not of the Neuron code.

This mode loads the same tokenizer with ``add_bos_token=True``, so every prompt
that vLLM tokenizes with special tokens starts with ``<|startoftext|>``. Chat
requests are unchanged: vLLM tokenizes the rendered chat template without
special tokens, and the template adds the marker itself.

Select it with ``--tokenizer-mode hunyuan_v1_dense`` (``tokenizer_mode=`` in
``LLM(...)``). ``plugin.register`` registers it when the folder is installed;
without the install, call :func:`register_tokenizer_mode` before building the
engine.
"""

from vllm.tokenizers.hf import CachedHfTokenizer

TOKENIZER_MODE = "hunyuan_v1_dense"


class HunYuanDenseV1Tokenizer(CachedHfTokenizer):
    """vLLM's HuggingFace tokenizer, loaded with ``add_bos_token=True``."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault("add_bos_token", True)
        return super().from_pretrained(*args, **kwargs)


def register_tokenizer_mode() -> None:
    """Register ``TOKENIZER_MODE`` with vLLM.

    vLLM picks the tokenizer class and the prompt renderer by the tokenizer
    mode, so the mode goes into both registries. The renderer is vLLM's own
    HuggingFace renderer, the one the default ``hf`` mode uses.
    """
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != (
        __name__,
        HunYuanDenseV1Tokenizer.__name__,
    ):
        TokenizerRegistry.register(
            TOKENIZER_MODE, __name__, HunYuanDenseV1Tokenizer.__name__
        )
    if TOKENIZER_MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(TOKENIZER_MODE, "vllm.renderers.hf", "HfRenderer")
