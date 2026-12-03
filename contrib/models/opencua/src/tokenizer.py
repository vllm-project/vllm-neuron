# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tokenizer mode ``opencua`` for the checkpoint's remote ``TikTokenV3`` tokenizer.

The checkpoint's ``tokenizer_config.json`` lists the special tokens in
``additional_special_tokens`` and also has an empty ``extra_special_tokens``.
transformers 5 (5.17 in the vLLM Neuron 0.32.0.1.3.0 image) folds the first
key into the second one and keeps the empty value, so ``TikTokenV3.__init__``
gets no list. It then builds the special tokens itself, but first rejects the
``unk_token`` and ``pad_token`` of the config, and the load fails::

    ValueError: unk_token should not be set in dumping mode when
    additional_special_tokens is None

Passing ``unk_token=None`` and ``pad_token=None`` lets the tokenizer build its
special tokens. It gives them the checkpoint's ids (``[BOS]`` 151643,
``[EOS]`` 151644, ``<|im_end|>`` 151645, ``<|media_placeholder|>`` 151664,
``[UNK]`` 152062, ``[PAD]`` 152063) and sets ``[UNK]`` and ``[PAD]`` again;
``test/unit/test_tokenizer.py`` checks every id of ``added_tokens_decoder``.

``register()`` in ``plugin.py`` registers this class with vLLM's
``TokenizerRegistry`` as the tokenizer mode ``opencua`` (with vLLM's HF
renderer), so ``--tokenizer-mode opencua`` selects it.
"""

from pathlib import Path

from vllm.tokenizers.hf import CachedHfTokenizer

#: The vLLM tokenizer mode of this tokenizer.
TOKENIZER_MODE = "opencua"

#: The arguments that let the checkpoint's tokenizer load on transformers 5.
TOKENIZER_KWARGS = {"unk_token": None, "pad_token": None}


def load_hf_tokenizer(path_or_repo_id: str | Path, **kwargs):
    """Load the checkpoint's tokenizer with transformers ``AutoTokenizer``.

    Example:
        >>> tok = load_hf_tokenizer("xlangai/OpenCUA-7B")  # doctest: +SKIP
        >>> tok.eos_token, tok.eos_token_id  # doctest: +SKIP
        ('[EOS]', 151644)
    """
    from transformers import AutoTokenizer

    kwargs.setdefault("trust_remote_code", True)
    return AutoTokenizer.from_pretrained(
        path_or_repo_id, **dict(TOKENIZER_KWARGS, **kwargs)
    )


class OpenCUATokenizer(CachedHfTokenizer):
    """vLLM's cached HF tokenizer, loaded with ``TOKENIZER_KWARGS``."""

    @classmethod
    def from_pretrained(cls, path_or_repo_id: str | Path, *args, **kwargs):
        for key, value in TOKENIZER_KWARGS.items():
            kwargs.setdefault(key, value)
        return super().from_pretrained(path_or_repo_id, *args, **kwargs)
